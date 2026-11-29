mod data;
mod error;
mod network;
mod reader;
mod training;

use std::{collections::HashMap, env, fmt, fs, path::Path, process, time::Instant};

use data::{Dataset, Image};
use error::Error;
use network::Network;
use reader::Reader;
use training::Trainer;

const MODEL: &str = "model.bin";
const TRAINING: &str = "data/training.tsv";
const VALIDATION: &str = "data/validation.tsv";
const EPOCHS: usize = 8;
const USAGE: &str = "Usage:
  captcha-solver train [epochs]
  captcha-solver solve <directory or .png files> [--labels file]";

enum Command {
    Train {
        epochs: usize,
    },
    Solve {
        paths: Vec<String>,
        labels: Option<String>,
    },
    Help,
}

impl TryFrom<Vec<String>> for Command {
    type Error = Error;

    fn try_from(args: Vec<String>) -> Result<Self, Error> {
        let mut args = args.into_iter();
        match args.next().as_deref() {
            Some("train") => Ok(Command::Train {
                epochs: args.next().and_then(|e| e.parse().ok()).unwrap_or(EPOCHS),
            }),
            Some("solve") => {
                let mut paths = Vec::new();
                let mut labels = None;
                while let Some(arg) = args.next() {
                    if arg == "--labels" {
                        let file = args
                            .next()
                            .ok_or(Error::Argument("--labels needs a file"))?;
                        labels = Some(file);
                    } else {
                        paths.push(arg);
                    }
                }
                if paths.is_empty() {
                    return Ok(Command::Help);
                }
                Ok(Command::Solve { paths, labels })
            }
            _ => Ok(Command::Help),
        }
    }
}

impl Command {
    fn run(self) -> Result<(), Error> {
        match self {
            Command::Train { epochs } => train(epochs),
            Command::Solve { paths, labels } => solve(&paths, labels.as_deref()),
            Command::Help => {
                println!("{USAGE}");
                Ok(())
            }
        }
    }
}

#[derive(Default)]
struct Labels(HashMap<String, String>);

impl Labels {
    fn load(path: &str) -> Result<Self, Error> {
        let text = fs::read_to_string(path).map_err(|e| Error::file(path, e))?;
        let pairs = text.lines().filter_map(|line| {
            let mut parts = line.split_whitespace();
            Some((parts.next()?.to_string(), parts.next()?.to_string()))
        });
        Ok(Labels(pairs.collect()))
    }

    fn find(&self, name: &str) -> Option<&str> {
        self.0
            .iter()
            .find(|(prefix, _)| name.starts_with(prefix.as_str()))
            .map(|(_, answer)| answer.as_str())
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Verdict {
    Exact,
    CaseOnly,
    Wrong,
}

impl Verdict {
    fn new(predicted: &str, expected: &str) -> Self {
        if predicted == expected {
            Verdict::Exact
        } else if predicted.eq_ignore_ascii_case(expected) {
            Verdict::CaseOnly
        } else {
            Verdict::Wrong
        }
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Verdict::Exact => "match",
            Verdict::CaseOnly => "differs only in case",
            Verdict::Wrong => "WRONG",
        })
    }
}

#[derive(Default)]
struct Score {
    total: usize,
    exact: usize,
    case_insensitive: usize,
}

impl Score {
    fn record(&mut self, verdict: Verdict) {
        self.total += 1;
        self.exact += (verdict == Verdict::Exact) as usize;
        self.case_insensitive += (verdict != Verdict::Wrong) as usize;
    }
}

impl fmt::Display for Score {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Matching the label: {}/{}  (case-insensitive: {}/{})",
            self.exact, self.total, self.case_insensitive, self.total
        )
    }
}

fn train(epochs: usize) -> Result<(), Error> {
    println!("Loading and rendering the training captchas...");
    let start = Instant::now();
    let training = Dataset::load(TRAINING)?;
    let validation = Dataset::load(VALIDATION)?;
    println!(
        "  {} training captchas, {} validation ({:.1}s)",
        training.len(),
        validation.len(),
        start.elapsed().as_secs_f32()
    );
    let mut trainer = Trainer::new(training, validation);
    println!("  network with {} weights", trainer.parameter_count());
    trainer.train(epochs, MODEL)?;
    println!("Model saved to {MODEL}");
    Ok(())
}

fn expand(path: &str) -> Result<Vec<String>, Error> {
    let directory = Path::new(path);
    if !directory.is_dir() {
        return Ok(vec![path.to_string()]);
    }
    let mut files: Vec<String> = fs::read_dir(directory)
        .map_err(|e| Error::file(path, e))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("png")))
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    files.sort();
    Ok(files)
}

fn solve(paths: &[String], labels: Option<&str>) -> Result<(), Error> {
    let labels = labels.map(Labels::load).transpose()?.unwrap_or_default();
    let network = Network::load(MODEL)?;
    let mut reader = Reader::new(&network);
    let mut score = Score::default();

    for path in paths {
        for file in expand(path)? {
            let name = Path::new(&file)
                .file_name()
                .unwrap_or_default()
                .to_string_lossy();
            let image = match Image::from_png(&file) {
                Ok(image) => image,
                Err(e) => {
                    println!("{name}  ERROR: {e}");
                    continue;
                }
            };
            let prediction = reader.read(&image);
            let text = prediction.label.to_string();
            let confidence = 100.0 * prediction.confidence;
            match labels.find(&name) {
                Some(expected) => {
                    let verdict = Verdict::new(&text, expected);
                    score.record(verdict);
                    println!(
                        "{name}  {text}  confidence {confidence:3.0}%  expected {expected}  {verdict}"
                    );
                }
                None => println!("{name}  {text}  confidence {confidence:3.0}%"),
            }
        }
    }
    if score.total > 0 {
        println!("{score}");
    }
    Ok(())
}

fn main() {
    let command = Command::try_from(env::args().skip(1).collect::<Vec<_>>());
    if let Err(e) = command.and_then(Command::run) {
        eprintln!("Error: {e}");
        process::exit(1);
    }
}
