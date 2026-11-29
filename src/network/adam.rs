use super::Network;

const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const EPSILON: f32 = 1e-8;

#[derive(Default)]
pub struct Adam {
    m: Network,
    v: Network,
    step: i32,
}

impl Adam {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn apply(&mut self, network: &mut Network, grad: &Network, scale: f32, rate: f32) {
        self.step += 1;
        let c1 = 1.0 - BETA1.powi(self.step);
        let c2 = 1.0 - BETA2.powi(self.step);
        let ms = self.m.tensors_mut();
        let vs = self.v.tensors_mut();
        let gs = grad.tensors();
        for (((p, g), m), v) in network.tensors_mut().into_iter().zip(gs).zip(ms).zip(vs) {
            for i in 0..p.len() {
                let gi = g[i] * scale;
                m[i] = BETA1 * m[i] + (1.0 - BETA1) * gi;
                v[i] = BETA2 * v[i] + (1.0 - BETA2) * gi * gi;
                p[i] -= rate * (m[i] / c1) / ((v[i] / c2).sqrt() + EPSILON);
            }
        }
    }
}
