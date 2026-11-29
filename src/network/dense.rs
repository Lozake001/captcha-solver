use super::Rng;

pub struct Dense {
    pub inputs: usize,
    pub outputs: usize,
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Dense {
    pub fn new(inputs: usize, outputs: usize) -> Self {
        Dense {
            inputs,
            outputs,
            weights: vec![0.0; inputs * outputs],
            bias: vec![0.0; outputs],
        }
    }

    pub fn random(inputs: usize, outputs: usize, rng: &mut Rng) -> Self {
        let mut dense = Dense::new(inputs, outputs);
        let deviation = (2.0 / inputs as f32).sqrt();
        for weight in &mut dense.weights {
            *weight = rng.normal() * deviation;
        }
        dense
    }

    pub fn forward(&self, input: &[f32], output: &mut [f32]) {
        for (o, out) in output.iter_mut().enumerate().take(self.outputs) {
            let weights = &self.weights[o * self.inputs..(o + 1) * self.inputs];
            *out = self.bias[o] + weights.iter().zip(input).map(|(a, b)| a * b).sum::<f32>();
        }
    }

    pub fn backward(&self, input: &[f32], d_output: &[f32], grad: &mut Dense, d_input: &mut [f32]) {
        d_input.fill(0.0);
        for o in 0..self.outputs {
            let d = d_output[o];
            if d == 0.0 {
                continue;
            }
            grad.bias[o] += d;
            let g = &mut grad.weights[o * self.inputs..(o + 1) * self.inputs];
            for (a, b) in g.iter_mut().zip(input) {
                *a += d * b;
            }
            let weights = &self.weights[o * self.inputs..(o + 1) * self.inputs];
            for (a, b) in d_input.iter_mut().zip(weights) {
                *a += d * b;
            }
        }
    }
}
