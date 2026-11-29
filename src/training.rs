use std::{fmt, ops::Add, time::Instant};

use rayon::prelude::*;

use crate::{
    data::{CHARACTERS, Dataset},
    error::Error,
    network::{Activations, Adam, INPUT, Network, Rng},
    reader::Reader,
};

const BATCH: usize = 64;
const RATE: f32 = 1e-3;
const SEED: u64 = 2026;
const SHIFT: i32 = 2;
const FINE_TUNING_EPOCHS: i32 = 3;
const BATCHES_PER_REPORT: usize = 200;

#[derive(Copy, Clone)]
struct Sample {
    image: u32,
    position: u8,
}

#[derive(Copy, Clone, Default)]
struct Tally {
    characters: usize,
    captchas: usize,
    case_insensitive: usize,
}

impl Add for Tally {
    type Output = Tally;

    fn add(self, other: Tally) -> Tally {
        Tally {
            characters: self.characters + other.characters,
            captchas: self.captchas + other.captchas,
            case_insensitive: self.case_insensitive + other.case_insensitive,
        }
    }
}

pub struct Accuracy {
    characters: f32,
    captchas: f32,
    case_insensitive: f32,
}

impl fmt::Display for Accuracy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "characters {:.2}%  whole captcha {:.1}%  (case-insensitive {:.1}%)",
            100.0 * self.characters,
            100.0 * self.captchas,
            100.0 * self.case_insensitive
        )
    }
}

#[derive(Default)]
struct Progress {
    loss: f32,
    correct: usize,
    seen: usize,
}

impl fmt::Display for Progress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "loss {:.4}  characters correct {:5.1}%",
            self.loss / self.seen as f32,
            100.0 * self.correct as f32 / self.seen as f32
        )
    }
}

struct Partial {
    grad: Network,
    activations: Activations,
    input: Vec<f32>,
    loss: f32,
    correct: usize,
}

impl Default for Partial {
    fn default() -> Self {
        Partial {
            grad: Network::default(),
            activations: Activations::new(),
            input: vec![0.0; INPUT],
            loss: 0.0,
            correct: 0,
        }
    }
}

struct Gradient {
    grad: Network,
    loss: f32,
    correct: usize,
}

impl Default for Gradient {
    fn default() -> Self {
        Gradient {
            grad: Network::default(),
            loss: 0.0,
            correct: 0,
        }
    }
}

impl From<Partial> for Gradient {
    fn from(partial: Partial) -> Self {
        Gradient {
            grad: partial.grad,
            loss: partial.loss,
            correct: partial.correct,
        }
    }
}

impl Add for Gradient {
    type Output = Gradient;

    fn add(mut self, other: Gradient) -> Gradient {
        self.grad += &other.grad;
        self.loss += other.loss;
        self.correct += other.correct;
        self
    }
}

pub struct Trainer {
    network: Network,
    adam: Adam,
    rng: Rng,
    training: Dataset,
    validation: Dataset,
    samples: Vec<Sample>,
}

impl Trainer {
    pub fn new(training: Dataset, validation: Dataset) -> Self {
        let mut rng = Rng::new(SEED);
        let samples = (0..training.len() as u32)
            .flat_map(|image| (0..CHARACTERS as u8).map(move |position| Sample { image, position }))
            .collect();
        Trainer {
            network: Network::new(&mut rng),
            adam: Adam::new(),
            rng,
            training,
            validation,
            samples,
        }
    }

    pub fn parameter_count(&self) -> usize {
        self.network.parameter_count()
    }

    pub fn train(&mut self, epochs: usize, model: &str) -> Result<(), Error> {
        for epoch in 1..=epochs {
            let cuts = (epoch as i32 - (epochs as i32 - FINE_TUNING_EPOCHS)).max(0);
            let start = Instant::now();
            self.epoch(RATE * 0.5f32.powi(cuts), &format!("epoch {epoch}/{epochs}"));
            println!(
                ">> epoch {epoch} ({:.0}s)  validation: {}",
                start.elapsed().as_secs_f32(),
                self.evaluate()
            );
            self.network.save(model)?;
        }
        Ok(())
    }

    fn epoch(&mut self, rate: f32, title: &str) {
        self.rng.shuffle(&mut self.samples);
        let total = self.samples.len().div_ceil(BATCH);
        let mut progress = Progress::default();
        for (n, batch) in self.samples.chunks(BATCH).enumerate() {
            let seed = self.rng.next_u64();
            let gradient = Self::gradient(&self.network, &self.training, batch, seed);
            let scale = 1.0 / batch.len() as f32;
            self.adam
                .apply(&mut self.network, &gradient.grad, scale, rate);
            progress.loss += gradient.loss;
            progress.correct += gradient.correct;
            progress.seen += batch.len();
            if (n + 1) % BATCHES_PER_REPORT == 0 || n + 1 == total {
                println!("{title}  batch {:>4}/{total}  {progress}", n + 1);
                progress = Progress::default();
            }
        }
    }

    fn gradient(network: &Network, training: &Dataset, batch: &[Sample], seed: u64) -> Gradient {
        batch
            .par_iter()
            .enumerate()
            .with_min_len(4)
            .fold(Partial::default, |mut p, (k, sample)| {
                let image = sample.image as usize;
                let position = sample.position as usize;
                let target = training.labels[image].0[position] as usize;
                let range = 2 * SHIFT as usize + 1;
                let shift = Rng::new(seed ^ k as u64).below(range) as i32 - SHIFT;
                training.images[image].crop(position, shift, &mut p.input);
                network.forward(&p.input, &mut p.activations);
                if p.activations.best().0 == target {
                    p.correct += 1;
                }
                p.loss += network.backward(&p.input, target, &mut p.activations, &mut p.grad);
                p
            })
            .map(Gradient::from)
            .reduce(Gradient::default, Add::add)
    }

    fn evaluate(&self) -> Accuracy {
        let tally = self
            .validation
            .images
            .par_iter()
            .zip(&self.validation.labels)
            .map_init(
                || Reader::new(&self.network),
                |reader, (image, label)| {
                    let predicted = reader.read(image).label;
                    Tally {
                        characters: predicted.matches(label),
                        captchas: (predicted == *label) as usize,
                        case_insensitive: predicted.eq_ignore_case(&label.to_string()) as usize,
                    }
                },
            )
            .reduce(Tally::default, Add::add);
        let n = self.validation.len() as f32;
        Accuracy {
            characters: tally.characters as f32 / (n * CHARACTERS as f32),
            captchas: tally.captchas as f32 / n,
            case_insensitive: tally.case_insensitive as f32 / n,
        }
    }
}
