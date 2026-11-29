use crate::{
    data::{CHARACTERS, Image, Label},
    network::{Activations, INPUT, Network},
};

pub struct Prediction {
    pub label: Label,
    pub confidence: f32,
}

pub struct Reader<'a> {
    network: &'a Network,
    activations: Activations,
    input: Vec<f32>,
}

impl<'a> Reader<'a> {
    pub fn new(network: &'a Network) -> Self {
        Reader {
            network,
            activations: Activations::new(),
            input: vec![0.0; INPUT],
        }
    }

    pub fn read(&mut self, image: &Image) -> Prediction {
        let mut prediction = Prediction {
            label: Label::default(),
            confidence: 1.0,
        };
        for position in 0..CHARACTERS {
            image.crop(position, 0, &mut self.input);
            self.network.forward(&self.input, &mut self.activations);
            let (class, probability) = self.activations.best();
            prediction.label.0[position] = class as u8;
            prediction.confidence = prediction.confidence.min(probability);
        }
        prediction
    }
}
