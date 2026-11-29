pub fn relu(values: &mut [f32]) {
    for x in values {
        *x = x.max(0.0);
    }
}

pub fn relu_backward(activation: &[f32], d: &mut [f32]) {
    for (x, a) in d.iter_mut().zip(activation) {
        if *a <= 0.0 {
            *x = 0.0;
        }
    }
}

pub fn max_pool(
    input: &[f32],
    c: usize,
    h: usize,
    w: usize,
    output: &mut [f32],
    indices: &mut [u32],
) {
    let (oh, ow) = (h / 2, w / 2);
    for k in 0..c {
        for y in 0..oh {
            for x in 0..ow {
                let base = k * h * w + 2 * y * w + 2 * x;
                let best = [base + 1, base + w, base + w + 1]
                    .into_iter()
                    .fold(base, |m, i| if input[i] > input[m] { i } else { m });
                let o = k * oh * ow + y * ow + x;
                output[o] = input[best];
                indices[o] = best as u32;
            }
        }
    }
}

pub fn max_unpool(d_output: &[f32], indices: &[u32], d_input: &mut [f32]) {
    d_input.fill(0.0);
    for (d, &i) in d_output.iter().zip(indices) {
        d_input[i as usize] += d;
    }
}

pub fn softmax(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::MIN, f32::max);
    let mut sum = 0.0;
    for x in values.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    for x in values {
        *x /= sum;
    }
}
