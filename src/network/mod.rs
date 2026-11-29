mod activation;
mod adam;
mod conv;
mod dense;
mod rng;

use std::{fs, ops::AddAssign};

use crate::error::Error;

pub use adam::Adam;
pub use conv::Conv;
pub use dense::Dense;
pub use rng::Rng;

use activation::{max_pool, max_unpool, relu, relu_backward, softmax};

pub const CHANNELS: usize = 3;
pub const HEIGHT: usize = 50;
pub const WIDTH: usize = 48;
pub const INPUT: usize = CHANNELS * HEIGHT * WIDTH;
pub const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
pub const CLASSES: usize = ALPHABET.len();

const F1: usize = 8;
const F2: usize = 16;
const F3: usize = 32;
const HIDDEN: usize = 96;

const H1: usize = HEIGHT;
const W1: usize = WIDTH;
const H2: usize = H1 / 2;
const W2: usize = W1 / 2;
const H3: usize = H2 / 2;
const W3: usize = W2 / 2;
const H4: usize = H3 / 2;
const W4: usize = W3 / 2;
const FLATTENED: usize = F3 * H4 * W4;

const MAGIC: &[u8; 8] = b"CAPTCHA1";

pub struct Activations {
    a1: Vec<f32>,
    p1: Vec<f32>,
    i1: Vec<u32>,
    a2: Vec<f32>,
    p2: Vec<f32>,
    i2: Vec<u32>,
    a3: Vec<f32>,
    p3: Vec<f32>,
    i3: Vec<u32>,
    hidden: Vec<f32>,
    pub output: Vec<f32>,
    d_a1: Vec<f32>,
    d_p1: Vec<f32>,
    d_a2: Vec<f32>,
    d_p2: Vec<f32>,
    d_a3: Vec<f32>,
    d_p3: Vec<f32>,
    d_hidden: Vec<f32>,
}

impl Default for Activations {
    fn default() -> Self {
        Activations {
            a1: vec![0.0; F1 * H1 * W1],
            p1: vec![0.0; F1 * H2 * W2],
            i1: vec![0; F1 * H2 * W2],
            a2: vec![0.0; F2 * H2 * W2],
            p2: vec![0.0; F2 * H3 * W3],
            i2: vec![0; F2 * H3 * W3],
            a3: vec![0.0; F3 * H3 * W3],
            p3: vec![0.0; FLATTENED],
            i3: vec![0; FLATTENED],
            hidden: vec![0.0; HIDDEN],
            output: vec![0.0; CLASSES],
            d_a1: vec![0.0; F1 * H1 * W1],
            d_p1: vec![0.0; F1 * H2 * W2],
            d_a2: vec![0.0; F2 * H2 * W2],
            d_p2: vec![0.0; F2 * H3 * W3],
            d_a3: vec![0.0; F3 * H3 * W3],
            d_p3: vec![0.0; FLATTENED],
            d_hidden: vec![0.0; HIDDEN],
        }
    }
}

impl Activations {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn best(&self) -> (usize, f32) {
        self.output
            .iter()
            .copied()
            .enumerate()
            .fold((0, f32::MIN), |m, x| if x.1 > m.1 { x } else { m })
    }
}

pub struct Network {
    pub conv1: Conv,
    pub conv2: Conv,
    pub conv3: Conv,
    pub dense1: Dense,
    pub dense2: Dense,
}

impl Default for Network {
    fn default() -> Self {
        Network {
            conv1: Conv::new(CHANNELS, F1),
            conv2: Conv::new(F1, F2),
            conv3: Conv::new(F2, F3),
            dense1: Dense::new(FLATTENED, HIDDEN),
            dense2: Dense::new(HIDDEN, CLASSES),
        }
    }
}

impl AddAssign<&Network> for Network {
    fn add_assign(&mut self, other: &Network) {
        for (a, b) in self.tensors_mut().into_iter().zip(other.tensors()) {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
    }
}

impl Network {
    pub fn new(rng: &mut Rng) -> Self {
        Network {
            conv1: Conv::random(CHANNELS, F1, rng),
            conv2: Conv::random(F1, F2, rng),
            conv3: Conv::random(F2, F3, rng),
            dense1: Dense::random(FLATTENED, HIDDEN, rng),
            dense2: Dense::random(HIDDEN, CLASSES, rng),
        }
    }

    pub fn tensors(&self) -> [&Vec<f32>; 10] {
        [
            &self.conv1.weights,
            &self.conv1.bias,
            &self.conv2.weights,
            &self.conv2.bias,
            &self.conv3.weights,
            &self.conv3.bias,
            &self.dense1.weights,
            &self.dense1.bias,
            &self.dense2.weights,
            &self.dense2.bias,
        ]
    }

    pub fn tensors_mut(&mut self) -> [&mut Vec<f32>; 10] {
        [
            &mut self.conv1.weights,
            &mut self.conv1.bias,
            &mut self.conv2.weights,
            &mut self.conv2.bias,
            &mut self.conv3.weights,
            &mut self.conv3.bias,
            &mut self.dense1.weights,
            &mut self.dense1.bias,
            &mut self.dense2.weights,
            &mut self.dense2.bias,
        ]
    }

    pub fn parameter_count(&self) -> usize {
        self.tensors().iter().map(|t| t.len()).sum()
    }

    pub fn forward(&self, input: &[f32], a: &mut Activations) {
        self.conv1.forward(input, H1, W1, &mut a.a1);
        relu(&mut a.a1);
        max_pool(&a.a1, F1, H1, W1, &mut a.p1, &mut a.i1);

        self.conv2.forward(&a.p1, H2, W2, &mut a.a2);
        relu(&mut a.a2);
        max_pool(&a.a2, F2, H2, W2, &mut a.p2, &mut a.i2);

        self.conv3.forward(&a.p2, H3, W3, &mut a.a3);
        relu(&mut a.a3);
        max_pool(&a.a3, F3, H3, W3, &mut a.p3, &mut a.i3);

        self.dense1.forward(&a.p3, &mut a.hidden);
        relu(&mut a.hidden);

        self.dense2.forward(&a.hidden, &mut a.output);
        softmax(&mut a.output);
    }

    pub fn backward(
        &self,
        input: &[f32],
        target: usize,
        a: &mut Activations,
        grad: &mut Network,
    ) -> f32 {
        let loss = -a.output[target].max(1e-12).ln();

        let mut d_output = [0.0f32; CLASSES];
        d_output.copy_from_slice(&a.output);
        d_output[target] -= 1.0;

        self.dense2
            .backward(&a.hidden, &d_output, &mut grad.dense2, &mut a.d_hidden);
        relu_backward(&a.hidden, &mut a.d_hidden);
        self.dense1
            .backward(&a.p3, &a.d_hidden, &mut grad.dense1, &mut a.d_p3);

        max_unpool(&a.d_p3, &a.i3, &mut a.d_a3);
        relu_backward(&a.a3, &mut a.d_a3);
        self.conv3
            .backward(&a.p2, H3, W3, &a.d_a3, &mut grad.conv3, Some(&mut a.d_p2));

        max_unpool(&a.d_p2, &a.i2, &mut a.d_a2);
        relu_backward(&a.a2, &mut a.d_a2);
        self.conv2
            .backward(&a.p1, H2, W2, &a.d_a2, &mut grad.conv2, Some(&mut a.d_p1));

        max_unpool(&a.d_p1, &a.i1, &mut a.d_a1);
        relu_backward(&a.a1, &mut a.d_a1);
        self.conv1
            .backward(input, H1, W1, &a.d_a1, &mut grad.conv1, None);

        loss
    }

    pub fn save(&self, path: &str) -> Result<(), Error> {
        let mut bytes = Vec::with_capacity(MAGIC.len() + self.parameter_count() * 4);
        bytes.extend_from_slice(MAGIC);
        for tensor in self.tensors() {
            for x in tensor {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
        fs::write(path, bytes).map_err(|e| Error::file(path, e))
    }

    pub fn load(path: &str) -> Result<Network, Error> {
        let bytes = fs::read(path).map_err(|e| Error::file(path, e))?;
        let mut network = Network::default();
        let expected = MAGIC.len() + network.parameter_count() * 4;
        if bytes.len() != expected || !bytes.starts_with(MAGIC) {
            return Err(Error::InvalidModel(path.to_string()));
        }
        let mut values = bytes[MAGIC.len()..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        for tensor in network.tensors_mut() {
            for x in tensor.iter_mut() {
                *x = values.next().unwrap_or_default();
            }
        }
        Ok(network)
    }
}
