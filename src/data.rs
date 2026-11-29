use std::{fmt, fs, str::FromStr};

use rayon::prelude::*;
use resvg::{
    tiny_skia::{Pixmap, Transform},
    usvg::{Options, Tree},
};

use crate::{
    error::Error,
    network::{ALPHABET, CHANNELS, HEIGHT, WIDTH},
};

pub const IMAGE_WIDTH: usize = 150;
pub const IMAGE_HEIGHT: usize = 50;
pub const CHARACTERS: usize = 5;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Label(pub [u8; CHARACTERS]);

impl fmt::Display for Label {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for &i in &self.0 {
            write!(f, "{}", ALPHABET[i as usize] as char)?;
        }
        Ok(())
    }
}

impl FromStr for Label {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let invalid = || Error::Label(text.to_string());
        let bytes: [u8; CHARACTERS] = text.as_bytes().try_into().map_err(|_| invalid())?;
        let mut label = Label::default();
        for (index, c) in label.0.iter_mut().zip(bytes) {
            *index = ALPHABET.iter().position(|&a| a == c).ok_or_else(invalid)? as u8;
        }
        Ok(label)
    }
}

impl Label {
    pub fn matches(&self, other: &Label) -> usize {
        self.0.iter().zip(&other.0).filter(|(a, b)| a == b).count()
    }

    pub fn eq_ignore_case(&self, other: &str) -> bool {
        self.to_string().eq_ignore_ascii_case(other)
    }
}

pub struct Image(Vec<u8>);

impl From<&Pixmap> for Image {
    fn from(pixmap: &Pixmap) -> Self {
        let rgb = pixmap
            .data()
            .chunks_exact(4)
            .flat_map(|p| {
                let rest = 255 - p[3];
                [
                    p[0].saturating_add(rest),
                    p[1].saturating_add(rest),
                    p[2].saturating_add(rest),
                ]
            })
            .collect();
        Image(rgb)
    }
}

impl Image {
    pub fn from_svg(svg: &str) -> Result<Self, Error> {
        let tree =
            Tree::from_str(svg, &Options::default()).map_err(|e| Error::Svg(e.to_string()))?;
        let mut pixmap = Pixmap::new(IMAGE_WIDTH as u32, IMAGE_HEIGHT as u32)
            .ok_or_else(|| Error::Svg("invalid dimensions".to_string()))?;
        resvg::render(&tree, Transform::default(), &mut pixmap.as_mut());
        Ok(Image::from(&pixmap))
    }

    pub fn from_png(path: &str) -> Result<Self, Error> {
        let pixmap = Pixmap::load_png(path).map_err(|e| Error::Png {
            path: path.to_string(),
            reason: e.to_string(),
        })?;
        if pixmap.width() as usize != IMAGE_WIDTH || pixmap.height() as usize != IMAGE_HEIGHT {
            return Err(Error::Dimensions {
                path: path.to_string(),
                width: pixmap.width(),
                height: pixmap.height(),
            });
        }
        Ok(Image::from(&pixmap))
    }

    pub fn crop(&self, position: usize, shift: i32, output: &mut [f32]) {
        let step = (IMAGE_WIDTH as f32 - 2.0) / (CHARACTERS as f32 + 1.0);
        let center = (step * (position as f32 + 1.0)).round() as i32;
        let x0 =
            (center - WIDTH as i32 / 2 + shift).clamp(0, (IMAGE_WIDTH - WIDTH) as i32) as usize;
        for c in 0..CHANNELS {
            for y in 0..HEIGHT {
                let start = (c * HEIGHT + y) * WIDTH;
                for (x, v) in output[start..start + WIDTH].iter_mut().enumerate() {
                    *v = 1.0 - self.0[(y * IMAGE_WIDTH + x0 + x) * 3 + c] as f32 / 255.0;
                }
            }
        }
    }
}

#[derive(Default)]
pub struct Dataset {
    pub images: Vec<Image>,
    pub labels: Vec<Label>,
}

impl Dataset {
    pub fn load(path: &str) -> Result<Self, Error> {
        let text = fs::read_to_string(path).map_err(|e| Error::file(path, e))?;
        let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
        let pairs = lines
            .par_iter()
            .map(|line| {
                let (answer, svg) = line.split_once('\t').ok_or(Error::Line)?;
                Ok((Image::from_svg(svg)?, answer.parse()?))
            })
            .collect::<Result<Vec<(Image, Label)>, Error>>()?;
        let (images, labels) = pairs.into_iter().unzip();
        Ok(Dataset { images, labels })
    }

    pub fn len(&self) -> usize {
        self.images.len()
    }
}
