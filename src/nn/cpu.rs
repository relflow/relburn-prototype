//! Loops of our own for what Burn computes slowly on the CPU. They give no gradient, so only predictions use them.
//!
//! Burn calls the C library for each value of a GELU, which took over half of a prediction's time, and of a softmax, and
//! goes over a tensor six times for an RMS norm, and four times to turn heads. Here each is a pass or two over the values,
//! in a form that compilers vectorize.

use burn::tensor::{Device, Tensor};
use multiversion::multiversion;

use crate::nn::ops::EPSILON;

/// Whether `x` is on the CPU and records no gradient, as the functions here need it.
pub fn predicts<const D: usize>(x: &Tensor<D>) -> bool {
    let device = x.device();
    device == Device::flex() && !device.is_autodiff()
}

/// GELU in its tanh form, which is `x * sigmoid(2u)` for `u = √(2/π) (x + 0.044715 x³)`.
pub fn gelu<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    #[multiversion(targets("x86_64+avx512f+avx512vl+fma", "x86_64+avx2+fma"))]
    fn bend(values: &mut [f32]) {
        for x in values {
            let u = 0.797_884_6 * *x * (1.0 + 0.044_715 * *x * *x);
            *x /= 1.0 + exp(-2.0 * u);
        }
    }
    change(x, bend)
}

/// What [`ops::rms_norm`](crate::nn::ops::rms_norm) computes.
pub fn rms_norm<const D: usize>(x: Tensor<D>, gain: Tensor<D>) -> Tensor<D> {
    #[multiversion(targets("x86_64+avx512f+avx512vl+fma", "x86_64+avx2+fma"))]
    fn norm(x: &mut [f32], gain: &[f32], width: usize) {
        // Heads with gains of their own take turns.
        for (x, gain) in x.chunks_exact_mut(width).zip(gain.chunks_exact(width).cycle()) {
            let squares = x.iter().fold(0.0f32, |sum, x| sum.algebraic_add(x * x));
            let scale = 1.0 / (squares / width as f32 + EPSILON).sqrt();
            x.iter_mut().zip(gain).for_each(|(x, gain)| *x *= scale * gain);
        }
    }
    let (width, gain) = (x.dims()[D - 1], gain.into_data());
    change(x, |x| norm(x, gain.as_slice().expect("32-bit floats"), width))
}

/// What [`Turns::turn`](crate::nn::ops::Turns::turn) computes, given its cosines and sines.
pub fn turn(x: Tensor<3>, cos: Tensor<4>, sin: Tensor<4>) -> Tensor<3> {
    #[multiversion(targets("x86_64+avx512f+avx512vl+fma", "x86_64+avx2+fma"))]
    fn turn(x: &mut [f32], heads: usize, cos: &[f32], sin: &[f32], dim: usize) {
        for ((x, cos), sin) in x.chunks_exact_mut(heads * dim).zip(cos.chunks_exact(dim)).zip(sin.chunks_exact(dim)) {
            for head in x.chunks_exact_mut(dim) {
                let (first, second) = head.split_at_mut(dim / 2);
                for ((a, b), (cos, sin)) in first.iter_mut().zip(second).zip(cos.iter().zip(&sin[dim / 2..])) {
                    (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
                }
            }
        }
    }
    let ([_, heads, dim], cos, sin) = (x.dims(), cos.into_data(), sin.into_data());
    let [cos, sin] = [&cos, &sin].map(|table| table.as_slice().expect("32-bit floats"));
    change(x, |x| turn(x, heads, cos, sin, dim))
}

/// Softmax over the last dimension.
pub fn softmax<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    #[multiversion(targets("x86_64+avx512f+avx512vl+fma", "x86_64+avx2+fma"))]
    fn weigh(scores: &mut [f32], width: usize) {
        for scores in scores.chunks_exact_mut(width.max(1)) {
            let top = scores.iter().fold(f32::NEG_INFINITY, |top, &score| top.max(score));
            let mut total = 0.0f32;
            for score in scores.iter_mut() {
                *score = exp(*score - top);
                total = total.algebraic_add(*score);
            }
            scores.iter_mut().for_each(|score| *score /= total);
        }
    }
    let width = x.dims()[D - 1];
    change(x, |x| weigh(x, width))
}

/// Change the values of `x`, in place unless another tensor shares them.
fn change<const D: usize>(x: Tensor<D>, change: impl FnOnce(&mut [f32])) -> Tensor<D> {
    let (device, mut values) = (x.device(), x.into_data());
    change(values.as_mut_slice().expect("32-bit floats"));
    Tensor::from_data(values, &device)
}

/// `e^x` to about one part in ten million, in a form that compilers vectorize.
#[inline(always)]
fn exp(x: f32) -> f32 {
    const SHIFT: f32 = 12_582_912.0;
    let x = x.clamp(-87.0, 88.0);
    // Adding and removing the shift rounds to an integer, whose bits then become the exponent.
    let shifted = x * std::f32::consts::LOG2_E + SHIFT;
    let n = shifted - SHIFT;
    let r = (x - n * 0.693_359_4) - n * -2.121_944_4e-4;
    let terms = [1.398_2e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5];
    let p = terms.iter().fold(1.987_569_1e-4f32, |p, term| p * r + term);
    (p * r * r + r + 1.0) * f32::from_bits((shifted.to_bits() << 23).wrapping_add(0x3f80_0000))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::ops;
    use burn::tensor::Distribution;

    #[test]
    fn the_loops_compute_what_burn_does() {
        let random = |shape: [usize; 3]| Tensor::<3>::random(shape, Distribution::Uniform(-6.0, 6.0), &Device::flex());
        let data = [random([50, 4, 16]), random([1, 4, 16]), random([1, 1, 16])].map(Tensor::into_data);
        // Recording gradients, a tensor goes through operations.
        let run = |device: Device| {
            let [x, own, shared] = data.clone().map(|data| Tensor::<3>::from_data(data, &device));
            let normed = |gain| ops::rms_norm(x.clone(), gain);
            let positions: Vec<f32> = (0..50).map(|row| row as f32 / 2.0).collect();
            let turned = ops::Turns::new(&positions, 16, &device).turn(x.clone());
            let found = [ops::gelu(x.clone()), ops::softmax(x.clone()), normed(own), normed(shared), turned];
            found.map(|tensor| tensor.into_data().try_into_vec::<f32>().unwrap())
        };
        for (ours, burns) in run(Device::flex()).iter().zip(&run(Device::flex().autodiff())) {
            assert!(ours.iter().zip(burns).all(|(ours, burns)| (ours - burns).abs() < 1e-5), "{ours:?} {burns:?}");
        }
    }
}
