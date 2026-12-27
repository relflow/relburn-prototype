//! How well two windows of the same lists tell their records apart: the loss of `rf.contrast`, which is TS2Vec's.
//!
//! What the mixer makes of a record in one window should be nearest to what it makes of the same record in the other:
//! nearer than that of other lists at the same position, and than that of other records of its list. Nearness is the
//! plain product of the two. The comparison is made again with every two neighbours pooled to their maximum, and so on
//! until one position is left, so that long stretches are told apart too.

use burn::tensor::{Bool, Device, Int, Tensor, TensorData, activation};

use crate::nn::ops;
use crate::tensors::Crops;

/// The loss of what the mixer made of the windows' tokens, `mixed`.
pub fn loss(mixed: Tensor<2>, crops: &Crops) -> Tensor<1> {
    let [_, width] = mixed.dims();
    let held = Tensor::cat(vec![mixed.clone(), ops::zeros(1, width, &mixed.device())], 0);
    let view = |at| ops::take(held.clone(), at).reshape([crops.lists, crops.shared, width]);
    hierarchical(view(&crops.first), view(&crops.second), crops.both.clone(), crops.scales)
}

/// The mean over `scales` of time of how far two views `[lists, positions, width]` are from telling their records apart,
/// at the positions that `both` hold.
fn hierarchical(mut first: Tensor<3>, mut second: Tensor<3>, mut both: Vec<bool>, scales: usize) -> Tensor<1> {
    let mut total = Tensor::zeros([1], &first.device());
    let mut left = scales;
    loop {
        let [lists, positions, _] = first.dims();
        // Once a single position is left, the scales that are left would say the same again.
        let times = if positions == 1 { left } else { 1 };
        let pairs = both.iter().filter(|&&both| both).count().max(1);
        let turned: Vec<bool> = (0..positions)
            .flat_map(|position| (0..lists).map(move |list| (list, position)))
            .map(|(list, position)| both[list * positions + position])
            .collect();
        let across = |view: &Tensor<3>| view.clone().swap_dims(0, 1);
        let instance = candidates(Tensor::cat(vec![across(&first), across(&second)], 1), &twice(&turned, lists));
        let temporal = candidates(Tensor::cat(vec![first.clone(), second.clone()], 1), &twice(&both, positions));
        total = total + (instance + temporal) * (times as f32 / (2 * pairs * scales) as f32);
        left -= times;
        if left == 0 {
            return total;
        }
        (first, second) = (coarsen(first, &both), coarsen(second, &both));
        both = both.chunks(positions).flat_map(|list| list.chunks(2).map(|pair| pair.contains(&true))).collect();
    }
}

/// Flags on a device.
fn flags<const D: usize>(flags: Vec<bool>, shape: [usize; D], device: &Device) -> Tensor<D, Bool> {
    Tensor::from_data(TensorData::new(flags, shape), device)
}

/// Flags of `size` to a group, each group's twice in a row, for the two views of it.
fn twice(flags: &[bool], size: usize) -> Vec<bool> {
    flags.chunks(size).flat_map(|group| [group, group].concat()).collect()
}

/// The cross-entropy of the other view of each vector among all the others of its group, summed over the vectors that
/// are there. Vectors are `[groups, 2 n, width]`, the first view's before the second's.
fn candidates(vectors: Tensor<3>, there: &[bool]) -> Tensor<1> {
    let ([groups, size, _], device) = (vectors.dims(), vectors.device());
    // A vector is no candidate for itself, and one that is not there for none.
    let itself = flags((0..size * size).map(|at| at % (size + 1) == 0).collect(), [1, size, size], &device);
    let absent = flags(there.iter().map(|there| !there).collect(), [groups, 1, size], &device);
    let every = [groups, size, size];
    let scores = vectors.clone().matmul(vectors.swap_dims(1, 2));
    let scores = scores.mask_fill(itself.expand(every), f32::MIN).mask_fill(absent.expand(every), f32::MIN);
    let logs: Tensor<1> = activation::log_softmax(scores, 2).reshape([groups * size * size]);
    // Only those that are there count, each with its other view.
    let other = |at: usize| (at * size + (at % size + size / 2) % size) as i64;
    let picked: Vec<i64> = (0..groups * size).filter(|&at| there[at]).map(other).collect();
    let picked: Tensor<1, Int> = ops::index(picked, &device);
    -logs.select(0, picked).sum()
}

/// Every two neighbouring positions of each list pooled to their maximum, leaving out what is not there.
fn coarsen(view: Tensor<3>, both: &[bool]) -> Tensor<3> {
    let ([lists, positions, width], device) = (view.dims(), view.device());
    let absent = flags(both.iter().map(|both| !both).collect(), [lists, positions, 1], &device);
    let mut view = view.mask_fill(absent.expand([lists, positions, width]), f32::MIN);
    if positions % 2 == 1 {
        view = Tensor::cat(vec![view, Tensor::full([lists, 1, width], f32::MIN, &device)], 1);
    }
    let half = positions.div_ceil(2);
    let gone = both.chunks(positions).flat_map(|list| list.chunks(2).map(|pair| !pair.contains(&true)));
    let gone = flags(gone.collect(), [lists, half, 1], &device);
    let pooled: Tensor<3> = view.reshape([lists, half, 2, width]).max_dim(2).reshape([lists, half, width]);
    pooled.mask_fill(gone.expand([lists, half, width]), 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// relflow's `hierarchical` and its gradients on fixed views, which `tests/python/test_series.py` wrote.
    #[test]
    fn views_are_compared_as_relflow_compares_them() {
        let fixture: Value = serde_json::from_str(include_str!("../../tests/fixtures/contrast.json")).unwrap();
        let floats = |value: &Value| -> Vec<f32> {
            value.as_array().unwrap().iter().map(|value| value.as_f64().unwrap() as f32).collect()
        };
        for case in fixture["losses"].as_array().unwrap() {
            let size = |name: &str| case[name].as_u64().unwrap() as usize;
            let (lists, positions, width) = (size("lists"), size("places"), size("width"));
            let device = Device::flex().autodiff();
            let view = |name: &str| {
                let data = TensorData::new(floats(&case[name]), [lists, positions, width]);
                Tensor::<3>::from_data(data, &device).require_grad()
            };
            let (first, second) = (view("first"), view("second"));
            let both: Vec<bool> = case["both"].as_array().unwrap().iter().map(|it| it == true).collect();
            let found = hierarchical(first.clone(), second.clone(), both, size("scales"));
            let grads = found.backward();
            let (found, want) = (f64::from(found.into_scalar::<f32>()), case["loss"].as_f64().unwrap());
            assert!((found - want).abs() < 2e-5 * want.abs(), "{found}, relflow {want}");
            for (name, view) in [("first_grad", first), ("second_grad", second)] {
                let got = view.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap();
                let gap = got.iter().zip(floats(&case[name])).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                assert!(gap < 1e-5, "{name}: off by {gap}");
            }
        }
    }
}
