//! A mixer that convolves over the records of a list, one token each: `mixer="convolution"`.
//!
//! A layer is a residual block of two convolutions of three taps, `x + second(gelu(first(gelu(norm(x)))))`. Its taps
//! are `2^i` records apart in layer `i`, so `n` layers see `1 + 4 (2^n - 1)` records, and reading a list costs its
//! length and not its square. In a causal list the taps are a record and those before it, and otherwise one before and
//! one after. A record that is null, or beyond an end of the list, reads as zeros. It reads the records' order in the
//! list, whatever an index says of their positions.

use anyhow::{Context, Result};
use burn::tensor::Tensor;

use crate::nn::layer::{Linear, Norm};
use crate::nn::mixer::{Lists, Mix, Site};
use crate::nn::ops;
use crate::nn::weights::{Builder, Weights};
use crate::tensors::Bounds;

/// Records a convolution reads at once.
const TAPS: usize = 3;

/// Dilated convolutions over the records of a list.
pub struct ConvolutionStack {
    layers: Vec<ConvolutionLayer>,
    causal: bool,
}

struct ConvolutionLayer {
    norm: Norm,
    first: Linear,
    second: Linear,
}

impl ConvolutionStack {
    pub fn new(layers: usize, site: &Site, builder: &mut Builder) -> Self {
        let width = site.width;
        let layer = |at: usize| {
            builder.within(&at.to_string(), |builder| ConvolutionLayer {
                norm: Norm::new(builder, "norm", width),
                first: Linear::new(builder, "first", TAPS * width, width),
                second: Linear::new(builder, "second", TAPS * width, width),
            })
        };
        Self { layers: (0..layers).map(layer).collect(), causal: site.causal }
    }
}

impl Mix for ConvolutionStack {
    fn run(&self, weights: &Weights, tokens: Tensor<2>, lists: &Lists) -> Result<Tensor<2>> {
        let steps = lists.steps.as_ref().context("a convolution reads one token for each record of a list")?;
        let grid = ListGrid::new(&lists.bounds, steps);
        let [count, width] = tokens.dims();
        let mut x = tokens;
        for (at, layer) in self.layers.iter().enumerate() {
            let (taps, there) = grid.taps(1 << at, self.causal);
            let there = ops::floats(there, 1, &weights.device);
            let gathered =
                |hidden: Tensor<2>| (ops::take(hidden, &taps) * there.clone()).reshape([count, TAPS * width]);
            let hidden = ops::gelu(layer.norm.run(weights, x.clone()));
            let hidden = ops::gelu(layer.first.run(weights, gathered(hidden)));
            x = x + layer.second.run(weights, gathered(hidden));
        }
        Ok(x)
    }
}

/// The token of each record, by its position in its list.
struct ListGrid {
    /// The token at each position of each list, list after list, from its first token to its last.
    tokens: Vec<Option<i64>>,
    /// For each token, its own cell among them, and those of its list.
    cells: Vec<(usize, std::ops::Range<usize>)>,
}

impl ListGrid {
    fn new(bounds: &Bounds, steps: &[u32]) -> Self {
        let (mut tokens, mut cells) = (Vec::with_capacity(steps.len()), Vec::with_capacity(steps.len()));
        for own in bounds.runs() {
            let (Some(&first), Some(&last)) = (steps[own.clone()].first(), steps[own.clone()].last()) else { continue };
            let start = tokens.len();
            tokens.resize(start + (last - first) as usize + 1, None);
            for token in own {
                let cell = start + (steps[token] - first) as usize;
                tokens[cell] = Some(token as i64);
                cells.push((cell, start..tokens.len()));
            }
        }
        Self { tokens, cells }
    }

    /// The token at each tap of each token, `dilation` positions apart, and 1, or where there is none the token itself
    /// and 0.
    fn taps(&self, dilation: usize, causal: bool) -> (Vec<i64>, Vec<f32>) {
        let back = if causal { TAPS - 1 } else { TAPS / 2 };
        let taps = self.cells.iter().enumerate().flat_map(|(token, (cell, list))| {
            (0..TAPS).map(move |tap| {
                let tapped = (cell + tap * dilation).checked_sub(back * dilation).filter(|cell| list.contains(cell));
                tapped.and_then(|cell| self.tokens[cell]).map_or((token as i64, 0.0), |found| (found, 1.0))
            })
        });
        taps.unzip()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::weights::start;
    use crate::schema::covering;
    use burn::tensor::Device;
    use std::sync::Arc;

    #[test]
    fn enough_layers_see_the_whole_list() {
        // relflow's `Conv.covering`, whose tests hold these.
        let cases = [(1, 1), (4, 1), (5, 1), (6, 2), (12, 2), (13, 2), (253, 6), (254, 7), (256, 7), (336, 7)];
        for (records, layers) in cases {
            assert_eq!(covering(Some(records)), layers, "{records} records");
        }
        assert_eq!(covering(None), 6);
    }

    fn lists(bounds: &Bounds, steps: &[u32]) -> Lists {
        let (bounds, steps) = (bounds.clone(), Arc::new(steps.to_vec()));
        let fill = Arc::new(vec![1.0; bounds.len()]);
        Lists { bounds, positions: Arc::new(steps.iter().map(|&step| step as f32).collect()), fill, steps: Some(steps) }
    }

    fn mixer(width: usize, layers: usize, causal: bool) -> (ConvolutionStack, Builder) {
        let site = Site { width, heads: 1, expand: 1, capacity: 8, dropout: 0.0, causal };
        let mut builder = Builder::default();
        (ConvolutionStack::new(layers, &site, &mut builder), builder)
    }

    #[test]
    fn a_record_is_seen_as_far_as_the_layers_reach_and_no_further() {
        let count = 40;
        for (layers, causal) in [(1, true), (1, false), (2, true), (2, false), (3, true)] {
            let (mix, builder) = mixer(4, layers, causal);
            let weights = Weights::new(&start(&builder.specs, 3), &Device::flex());
            let steps: Vec<u32> = (0..count).collect();
            let run = |raised: Option<usize>| {
                let mut x: Vec<f32> = (0..count as usize * 4).map(|at| (at as f32 * 0.7).sin()).collect();
                raised.into_iter().for_each(|row| x[row * 4..row * 4 + 4].iter_mut().for_each(|value| *value += 1.0));
                let x = ops::floats(x, 4, &weights.device);
                let out = mix.run(&weights, x, &lists(&Bounds::one(steps.len()), &steps)).unwrap();
                out.into_data().try_to_vec::<f32>().unwrap()
            };
            let (before, after) = (run(None), run(Some(20)));
            let moved: Vec<usize> =
                (0..count as usize).filter(|&row| before[row * 4..][..4] != after[row * 4..][..4]).collect();
            let reach = 2 * ((1 << layers) - 1);
            let (from, to) = if causal { (20, 20 + 2 * reach) } else { (20 - reach, 20 + reach) };
            assert_eq!(
                moved,
                (from..=to.min(count as usize - 1)).collect::<Vec<_>>(),
                "{layers} layers, causal {causal}"
            );
        }
    }

    #[test]
    fn lists_read_alike_apart_and_together_and_a_null_record_is_a_step_of_zeros() {
        for causal in [true, false] {
            let (mix, builder) = mixer(4, 2, causal);
            let values = start(&builder.specs, 5);
            // A list of four whose second record is null, one of one, and one of three.
            let (bounds, steps) = (Bounds::from(vec![0, 3, 4, 7]), [0u32, 2, 3, 0, 0, 1, 2]);
            let x: Vec<f32> = (0..28).map(|at| (at as f32 * 1.3).cos()).collect();
            let run = |bounds: &Bounds, steps: &[u32], x: &[f32]| {
                let weights = Weights::new(&values, &Device::flex());
                let out =
                    mix.run(&weights, ops::floats(x.to_vec(), 4, &weights.device), &lists(bounds, steps)).unwrap();
                out.into_data().try_to_vec::<f32>().unwrap()
            };
            let whole = run(&bounds, &steps, &x);
            for own in bounds.runs() {
                let one = Bounds::one(own.len());
                let alone = run(&one, &steps[own.clone()], &x[own.start * 4..own.end * 4]);
                assert_eq!(alone, whole[own.start * 4..own.end * 4]);
            }
            // Without the gap the records after it read others.
            assert_ne!(run(&Bounds::one(3), &[0, 1, 2], &x[..12])[4..], whole[4..12]);
        }
    }
}
