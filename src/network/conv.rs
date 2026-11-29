use std::ops::Range;

use super::Rng;

const KERNEL: usize = 3;

pub struct Conv {
    pub inputs: usize,
    pub outputs: usize,
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
}

#[derive(Copy, Clone)]
struct Tap {
    ky: usize,
    kx: usize,
    h: usize,
    w: usize,
}

impl Tap {
    fn all(h: usize, w: usize) -> impl Iterator<Item = Tap> {
        (0..KERNEL).flat_map(move |ky| (0..KERNEL).map(move |kx| Tap { ky, kx, h, w }))
    }

    fn span(k: usize, n: usize) -> Range<usize> {
        let start = if k == 0 { 1 } else { 0 };
        let end = if k == KERNEL - 1 { n - 1 } else { n };
        start..end
    }

    fn rows(self) -> Range<usize> {
        Self::span(self.ky, self.h)
    }

    fn output(self, y: usize) -> Range<usize> {
        let x = Self::span(self.kx, self.w);
        y * self.w + x.start..y * self.w + x.end
    }

    fn input(self, y: usize) -> Range<usize> {
        let x = Self::span(self.kx, self.w);
        let row = y + self.ky - 1;
        row * self.w + x.start + self.kx - 1..row * self.w + x.end + self.kx - 1
    }
}

impl Conv {
    pub fn new(inputs: usize, outputs: usize) -> Self {
        Conv {
            inputs,
            outputs,
            weights: vec![0.0; outputs * inputs * KERNEL * KERNEL],
            bias: vec![0.0; outputs],
        }
    }

    pub fn random(inputs: usize, outputs: usize, rng: &mut Rng) -> Self {
        let mut conv = Conv::new(inputs, outputs);
        let deviation = (2.0 / (inputs * KERNEL * KERNEL) as f32).sqrt();
        for weight in &mut conv.weights {
            *weight = rng.normal() * deviation;
        }
        conv
    }

    fn index(&self, o: usize, c: usize, tap: Tap) -> usize {
        ((o * self.inputs + c) * KERNEL + tap.ky) * KERNEL + tap.kx
    }

    pub fn forward(&self, input: &[f32], h: usize, w: usize, output: &mut [f32]) {
        let area = h * w;
        for o in 0..self.outputs {
            let out = &mut output[o * area..(o + 1) * area];
            out.fill(self.bias[o]);
            for c in 0..self.inputs {
                let channel = &input[c * area..(c + 1) * area];
                for tap in Tap::all(h, w) {
                    let weight = self.weights[self.index(o, c, tap)];
                    for y in tap.rows() {
                        let dst = &mut out[tap.output(y)];
                        let src = &channel[tap.input(y)];
                        for (a, b) in dst.iter_mut().zip(src) {
                            *a += weight * b;
                        }
                    }
                }
            }
        }
    }

    pub fn backward(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        d_output: &[f32],
        grad: &mut Conv,
        mut d_input: Option<&mut [f32]>,
    ) {
        let area = h * w;
        if let Some(d) = d_input.as_deref_mut() {
            d.fill(0.0);
        }
        for o in 0..self.outputs {
            let d_out = &d_output[o * area..(o + 1) * area];
            grad.bias[o] += d_out.iter().sum::<f32>();
            for c in 0..self.inputs {
                let channel = &input[c * area..(c + 1) * area];
                for tap in Tap::all(h, w) {
                    let i = self.index(o, c, tap);
                    let weight = self.weights[i];
                    grad.weights[i] += tap
                        .rows()
                        .map(|y| {
                            let d = &d_out[tap.output(y)];
                            let src = &channel[tap.input(y)];
                            d.iter().zip(src).map(|(a, b)| a * b).sum::<f32>()
                        })
                        .sum::<f32>();
                    let Some(d_input) = d_input.as_deref_mut() else {
                        continue;
                    };
                    let d_channel = &mut d_input[c * area..(c + 1) * area];
                    for y in tap.rows() {
                        let d = &d_out[tap.output(y)];
                        let dst = &mut d_channel[tap.input(y)];
                        for (a, b) in dst.iter_mut().zip(d) {
                            *a += weight * b;
                        }
                    }
                }
            }
        }
    }
}
