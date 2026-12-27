//! Attention over lists of uneven length, the one operation that Burn does not have.
//!
//! Burn's own attention takes lists of one length. Uneven ones would have to be padded. Here the rows of all lists lie
//! end to end, and [`AttentionPattern`] says which rows read which. The CPU goes from list to list with Burn's products,
//! while cards have kernels of their own ([`card`]), whose gradient holds no score in memory.

#[cfg(feature = "gpu")]
mod card;
#[cfg(feature = "gpu")]
mod kernels;

#[cfg(feature = "gpu")]
use burn::tensor::Device;
use burn::tensor::{Bool, Tensor};
use std::ops::Range;

use crate::nn::ops::{self, Turns};
use crate::tensors::Bounds;

/// Queries that the CPU scores at once.
const BLOCK: usize = 64;

/// Which rows read which: the queries of each list read the rows of memory of the same list.
#[derive(Clone, Debug)]
pub struct AttentionPattern {
    pub queries: Bounds,
    pub memory: Bounds,
    /// How the heads of the queries and of the memory are turned, where attention is rotary.
    pub turns: Option<(Turns, Turns)>,
    /// Whether each row reads only itself and those before it, in lists that read themselves.
    pub causal: bool,
}

/// `softmax(q kᵀ / √dim) v` for every head of every list: queries `[queries, heads, dim]`, keys and values
/// `[memory, heads, dim]`. A query of a list without memory reads zeros.
pub fn ragged_attention(q: Tensor<3>, k: Tensor<3>, v: Tensor<3>, pattern: &AttentionPattern) -> Tensor<3> {
    #[cfg(feature = "gpu")]
    if q.device() != Device::flex() {
        return card::ragged_attention(q, k, v, pattern);
    }
    let scale = (q.dims()[2] as f32).sqrt();
    let cut = |x: Tensor<3>, bounds: &Bounds| lists(x, &bounds.runs().collect::<Vec<_>>());
    let memory = cut(k, &pattern.memory).into_iter().zip(cut(v, &pattern.memory));
    let read = cut(q / scale, &pattern.queries).into_iter().zip(memory);
    Tensor::cat(read.flat_map(|(q, (k, v))| of_a_list(q, k, v, pattern.causal)).collect(), 0)
}

/// The rows of each list, which lie end to end in `x`. It is halved over and over, because the gradient of a slice is as
/// large as what it was cut from: cut from `x` one by one, lists would take time by the square of their number.
fn lists(x: Tensor<3>, bounds: &[Range<usize>]) -> Vec<Tensor<3>> {
    if bounds.len() < 2 {
        return vec![x; bounds.len()];
    }
    let (before, after) = bounds.split_at(bounds.len() / 2);
    let (middle, end) = (after[0].start - before[0].start, x.dims()[0]);
    let halves = [(0..middle, before), (middle..end, after)];
    halves.into_iter().flat_map(|(rows, half)| lists(x.clone().slice(rows), half)).collect()
}

/// [`ragged_attention`] of a single list, a block of queries after another. The queries are scaled already.
fn of_a_list(q: Tensor<3>, k: Tensor<3>, v: Tensor<3>, causal: bool) -> Vec<Tensor<3>> {
    let ([queries, heads, dim], memory, device) = (q.dims(), k.dims()[0], q.device());
    if memory == 0 && queries > 0 {
        return vec![Tensor::zeros([queries, heads, dim], &device)];
    }
    let [q, k, v] = [q, k, v].map(|x| x.swap_dims(0, 1));
    let block = |start: usize| {
        let end = queries.min(start + BLOCK);
        let read = if causal { end } else { memory };
        let of = |x: &Tensor<3>, rows: Range<usize>| x.clone().slice([0..heads, rows]);
        let scores = of(&q, start..end).matmul(of(&k, 0..read).swap_dims(1, 2));
        let scores = if causal {
            let shape = [heads, end - start, read];
            let later = Tensor::<3, Bool>::tril_mask(shape, start as i64, &device);
            scores.mask_fill(later.expand(shape), f32::NEG_INFINITY)
        } else {
            scores
        };
        ops::softmax(scores).matmul(of(&v, 0..read)).swap_dims(0, 1)
    };
    (0..queries).step_by(BLOCK).map(block).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::module::attention;
    use burn::tensor::ops::AttentionModuleOptions;
    use burn::tensor::{Device, Distribution, TensorData};

    /// The same made of Burn's own attention, one list at a time.
    fn list_by_list(q: Tensor<3>, k: Tensor<3>, v: Tensor<3>, pattern: &AttentionPattern) -> Tensor<3> {
        let [_, heads, dim] = q.dims();
        let lists = pattern.queries.runs().zip(pattern.memory.runs()).filter(|(queries, _)| !queries.is_empty());
        let outs = lists.map(|(queries, memory)| {
            if memory.is_empty() {
                return Tensor::zeros([queries.len(), heads, dim], &q.device());
            }
            let list = |x: &Tensor<3>, rows| x.clone().slice([rows]).swap_dims(0, 1).unsqueeze::<4>();
            let options = AttentionModuleOptions { is_causal: pattern.causal, ..Default::default() };
            let out = attention(list(&q, queries), list(&k, memory.clone()), list(&v, memory), None, None, options);
            out.squeeze_dim::<3>(0).swap_dims(0, 1)
        });
        Tensor::cat(outs.collect(), 0)
    }

    /// Values and gradients of a head's worth of cases on `device`, against Burn's own attention on the CPU, which differ
    /// by at most `rough` of the largest value.
    fn agrees_with_burn(device: &Device, rough: f32) {
        let cases = [
            // Lists that read themselves, one of them empty.
            (vec![0, 3, 3, 4, 30], vec![0, 3, 3, 4, 30]),
            // Two queries a list, over uneven memory, one of it missing.
            (vec![0, 2, 4, 6], vec![0, 70, 70, 75]),
            // Longer than the blocks of rows and of keys that are taken at once, which do not divide them.
            (vec![0, 300, 301, 430], vec![0, 300, 301, 430]),
            (vec![0, 65, 130], vec![0, 200, 233]),
        ];
        for (heads, dim) in [(4, 32), (2, 8), (1, 64)] {
            for (queries, memory) in &cases {
                let (queries, memory) = (Bounds::from(queries.clone()), Bounds::from(memory.clone()));
                let data = [queries.total(), memory.total(), memory.total(), queries.total()].map(|rows| {
                    let shape = [rows, heads, dim];
                    Tensor::<3>::random(shape, Distribution::Uniform(-1.5, 1.5), &Device::flex()).into_data()
                });
                // What reads itself may read only backwards.
                for causal in [false, true].into_iter().take(1 + usize::from(queries == memory)) {
                    let pattern =
                        AttentionPattern { queries: queries.clone(), memory: memory.clone(), turns: None, causal };
                    let run = |device: &Device, ours: bool| -> [TensorData; 4] {
                        let [q, k, v, pull] =
                            data.clone().map(|data| Tensor::<3>::from_data(data, device).require_grad());
                        let attend = if ours {
                            |q, k, v, pattern: &AttentionPattern| ragged_attention(q, k, v, pattern)
                        } else {
                            list_by_list
                        };
                        let out = attend(q.clone(), k.clone(), v.clone(), &pattern);
                        let grads = (out.clone() * pull).sum().backward();
                        [out.inner(), q.grad(&grads).unwrap(), k.grad(&grads).unwrap(), v.grad(&grads).unwrap()]
                            .map(Tensor::into_data)
                    };
                    let (ours, burns) = (run(device, true), run(&Device::flex().autodiff(), false));
                    for ((ours, burns), what) in ours.iter().zip(&burns).zip(["values", "queries", "keys", "values'"]) {
                        let (ours, burns) = (ours.try_to_vec::<f32>().unwrap(), burns.try_to_vec::<f32>().unwrap());
                        let scale = burns.iter().fold(1.0f32, |most, value| most.max(value.abs()));
                        let far = ours.iter().zip(&burns).fold(0.0f32, |most, (a, b)| most.max((a - b).abs()));
                        assert!(
                            ours.len() == burns.len() && far <= rough * scale,
                            "{what}, {heads} heads of {dim}, {pattern:?}: {far} apart, at scale {scale}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_cpu_attends_as_burn_does_list_by_list() {
        agrees_with_burn(&Device::flex().autodiff(), 2e-5);
    }

    /// Roughly right is enough on a card, and a bug is off by far more.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_card_attends_as_burn_does_list_by_list() {
        agrees_with_burn(&Device::cuda(0).autodiff(), 1e-3);
    }

    #[test]
    fn a_causal_row_reads_nothing_after_it() {
        let device = Device::flex();
        let random = |rows| Tensor::<3>::random([rows, 4, 8], Distribution::Uniform(-1.5, 1.5), &device);
        let (rows, bounds) = (620, Bounds::from(vec![0, 600, 620]));
        let pattern = AttentionPattern { queries: bounds.clone(), memory: bounds, turns: None, causal: true };
        let (q, k, v) = (random(rows), random(rows), random(rows));
        let run = |k: Tensor<3>, v: Tensor<3>| -> Vec<f32> {
            ragged_attention(q.clone(), k, v, &pattern).into_data().try_into_vec().unwrap()
        };
        let before = run(k.clone(), v.clone());
        for cut in [0, 47, 555, 599] {
            // Other rows of the first list from `cut` on.
            let changed = |x: &Tensor<3>| {
                Tensor::cat(vec![x.clone().slice(0..cut), random(600 - cut), x.clone().slice(600..rows)], 0)
            };
            let after = run(changed(&k), changed(&v));
            let differs = |row: usize| before[row * 32..][..32] != after[row * 32..][..32];
            assert!((0..rows).all(|row| differs(row) == (cut..600).contains(&row)), "from row {cut}");
        }
    }
}
