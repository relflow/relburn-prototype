//! The layers every stack is made of: pre-norm attention and feed-forward over flat tokens.

use burn::tensor::Tensor;

use crate::nn::attention::{AttentionPattern, ragged_attention};
use crate::nn::ops;
use crate::nn::weights::{Builder, Id, WeightPart, Weights};
use crate::tensors::{Crossing, Init};

#[derive(Debug)]
pub struct Linear {
    weight: Id<2>,
    bias: Option<Id<2>>,
}

impl Linear {
    pub fn new(builder: &mut Builder, name: &str, inputs: usize, outputs: usize) -> Self {
        let bias = Some(Init::fan(inputs));
        Self::with(builder, name, inputs, outputs, Init::fan(inputs), bias)
    }

    /// A linear layer with chosen starting values. Without any for the bias, it has none.
    pub fn with(
        builder: &mut Builder,
        name: &str,
        inputs: usize,
        outputs: usize,
        weight: Init,
        bias: Option<Init>,
    ) -> Self {
        builder.within(name, |builder| Self {
            weight: builder.add("weight", [inputs, outputs], weight, true),
            bias: bias.map(|bias| builder.broadcast("bias", [outputs], bias)),
        })
    }

    pub fn run(&self, weights: &Weights, x: Tensor<2>) -> Tensor<2> {
        ops::linear(x, weights.get(self.weight), self.bias.map(|bias| weights.get(bias)))
    }
}

/// RMS norm with a learned gain per channel.
#[derive(Debug)]
pub struct Norm(Id<2>);

impl Norm {
    pub fn new(builder: &mut Builder, name: &str, width: usize) -> Self {
        Self(builder.broadcast(name, [width], Init::Constant(1.0)))
    }

    pub fn run(&self, weights: &Weights, x: Tensor<2>) -> Tensor<2> {
        ops::rms_norm(x, weights.get(self.0))
    }
}

/// Widen, bend, narrow.
#[derive(Debug)]
pub struct FeedForward {
    up: Linear,
    down: Linear,
}

impl FeedForward {
    pub fn new(builder: &mut Builder, name: &str, width: usize, expand: usize) -> Self {
        builder.within(name, |builder| Self {
            up: Linear::new(builder, "up", width, width * expand),
            down: Linear::new(builder, "down", width * expand, width),
        })
    }

    pub fn run(&self, weights: &Weights, x: Tensor<2>) -> Tensor<2> {
        self.down.run(weights, ops::gelu(self.up.run(weights, x)))
    }
}

/// Multi-head attention whose queries and keys are normed per head.
#[derive(Debug)]
pub struct Attention {
    query: Linear,
    /// Keys, then values.
    memory: Linear,
    out: Linear,
    gains: (Id<3>, Id<3>),
}

impl Attention {
    pub fn new(builder: &mut Builder, name: &str, width: usize, heads: usize) -> Self {
        builder.within(name, |builder| {
            let one = Init::Constant(1.0);
            let gains = (
                builder.broadcast("query_gain", [heads, width / heads], one.clone()),
                builder.broadcast("key_gain", [width / heads], one),
            );
            Self {
                query: Linear::new(builder, "query", width, width),
                memory: Linear::new(builder, "memory", width, 2 * width),
                out: Linear::new(builder, "out", width, width),
                gains,
            }
        })
    }

    /// What each row of `queries` reads of its list's rows of `memory`, both `[rows, width]`.
    pub fn run(
        &self,
        weights: &Weights,
        queries: Tensor<2>,
        memory: Tensor<2>,
        pattern: &AttentionPattern,
    ) -> Tensor<2> {
        let (query_gain, key_gain) = (weights.get(self.gains.0), weights.get(self.gains.1));
        let ([rows, width], [_, heads, dim]) = (queries.dims(), query_gain.dims());
        if pattern.memory.total() == 0 {
            // Queries without anything to read read zeros.
            return self.out.run(weights, ops::zeros(rows, width, &weights.device));
        }
        let split = |x: Tensor<2>| x.reshape([-1, heads as i32, dim as i32]);
        let memory = self.memory.run(weights, memory);
        let q = ops::rms_norm(split(self.query.run(weights, queries)), query_gain);
        let k = ops::rms_norm(split(memory.clone().narrow(1, 0, width)), key_gain);
        let v = split(memory.narrow(1, width, width));
        let (q, k) = match &pattern.turns {
            Some((queries, memory)) => (queries.turn(q), memory.turn(k)),
            None => (q, k),
        };
        self.out.run(weights, ragged_attention(q, k, v, pattern).reshape([rows, width]))
    }
}

/// The slots of a record, read as one row `x` with an empty slot as zeros, become `x + x * up(down(x))`, through
/// [`Cross::RANK`] numbers. So each field's token is scaled by what the others say.
///
/// Each weight is made of a part for each slot, named for what fills it. So a slot keeps what it learned when others
/// come before it or go.
#[derive(Debug)]
pub struct Cross {
    /// What each slot adds to the few numbers, and what they make of it: both `[slots * width, RANK]`.
    down: Id<2>,
    up: Id<2>,
    bias: Id<2>,
    /// Share of what it adds that is zeroed while training.
    dropout: f32,
}

impl Cross {
    /// How many numbers `down` makes of a record.
    pub const RANK: usize = 8;

    /// Relate `slots`, by the name of what fills each.
    pub fn new(builder: &mut Builder, name: &str, width: usize, slots: &[String], dropout: f32) -> Self {
        builder.within(name, |builder| {
            let row = width * slots.len();
            let parts = |weight: &str, shape: &[usize], inputs: usize| -> Vec<WeightPart> {
                let name = |slot: &String| builder.name(&format!("{slot}.{weight}"));
                let part = |slot| WeightPart { name: name(slot), shape: shape.to_vec(), init: Init::fan(inputs) };
                slots.iter().map(part).collect()
            };
            let down = parts("down.weight", &[width, Self::RANK], row);
            let up = parts("up.weight", &[width, Self::RANK], Self::RANK);
            let bias = parts("up.bias", &[width], Self::RANK);
            Self {
                down: builder.stack(down, [row, Self::RANK], true),
                up: builder.stack(up, [row, Self::RANK], true),
                bias: builder.stack(bias, [1, row], false),
                dropout,
            }
        })
    }

    pub fn run(&self, weights: &Weights, tokens: Tensor<2>, grid: &Crossing) -> Tensor<2> {
        let (cells, width) = (grid.records * grid.slots, tokens.dims()[1]);
        let rows = ops::scatter(tokens, &grid.tokens, cells).reshape([grid.records, grid.slots * width]);
        let few = ops::linear(rows.clone(), weights.get(self.down), None);
        let scales = ops::linear(few, weights.get(self.up).transpose(), Some(weights.get(self.bias)));
        let crossed = rows.clone() + ops::dropout(rows * scales, self.dropout);
        ops::take(crossed.reshape([cells, width]), &grid.tokens)
    }
}

/// One residual layer: attention, then a feed-forward, each behind a norm.
#[derive(Debug)]
pub struct AttentionBlock {
    before: Norm,
    attention: Attention,
    between: Norm,
    feed: FeedForward,
    /// Share of what attention and the feed-forward add that is zeroed while training.
    dropout: f32,
}

impl AttentionBlock {
    pub fn new(builder: &mut Builder, name: &str, width: usize, heads: usize, expand: usize, dropout: f32) -> Self {
        builder.within(name, |builder| Self {
            before: Norm::new(builder, "attention_norm", width),
            attention: Attention::new(builder, "attention", width, heads),
            between: Norm::new(builder, "feed_norm", width),
            feed: FeedForward::new(builder, "feed", width, expand),
            dropout,
        })
    }

    /// Let the tokens of each list read one another.
    pub fn mix(&self, weights: &Weights, x: Tensor<2>, pattern: &AttentionPattern) -> Tensor<2> {
        let normed = self.before.run(weights, x.clone());
        self.finish(weights, x, normed.clone(), normed, pattern)
    }

    /// Let the queries of each list read its rows of memory.
    pub fn read(
        &self,
        weights: &Weights,
        queries: Tensor<2>,
        memory: Tensor<2>,
        pattern: &AttentionPattern,
    ) -> Tensor<2> {
        let normed = self.before.run(weights, queries.clone());
        self.finish(weights, queries, normed, memory, pattern)
    }

    fn finish(
        &self,
        w: &Weights,
        x: Tensor<2>,
        queries: Tensor<2>,
        memory: Tensor<2>,
        pattern: &AttentionPattern,
    ) -> Tensor<2> {
        let x = x + ops::dropout(self.attention.run(w, queries, memory, pattern), self.dropout);
        let fed = self.feed.run(w, self.between.run(w, x.clone()));
        x + ops::dropout(fed, self.dropout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::weights::start;
    use burn::tensor::{Device, TensorData};
    use std::sync::Arc;

    #[test]
    fn cross_adds_each_record_times_what_eight_numbers_make_of_it() {
        // Two records of three slots, two wide. The first has no token in its middle slot.
        let (width, slots) = (2, 3);
        let mut builder = Builder::default();
        let cross = Cross::new(&mut builder, "cross", width, &["/a#0", "/b#0", "/b#1"].map(String::from), 0.0);
        let names: Vec<_> = builder.specs.iter().map(|spec| spec.parts[1].name.as_str()).collect();
        assert_eq!(names, ["cross./b#0.down.weight", "cross./b#0.up.weight", "cross./b#0.up.bias"]);
        let values = start(&builder.specs, 5);
        let tokens: Vec<f32> = (1..=10).map(|value| value as f32 / 10.0).collect();
        let grid = Crossing { slots, records: 2, tokens: Arc::new(vec![0, 2, 3, 4, 5]) };
        // By hand: each record's row, zeros in its empty slot, plus itself times up(down(row)).
        let (down, up, bias) = (&values[0], &values[1], &values[2]);
        let mut rows = Vec::new();
        for x in [[&tokens[..2], &[0.0; 2], &tokens[2..4]].concat(), tokens[4..].to_vec()] {
            let small: Vec<f32> = (0..8).map(|k| (0..6).map(|i| x[i] * down[i * 8 + k]).sum()).collect();
            let echo = |j: usize| (0..8).map(|k| small[k] * up[j * 8 + k]).sum::<f32>() + bias[j];
            rows.extend((0..6).map(|j| x[j] + x[j] * echo(j)));
        }
        let expected: Vec<f32> = grid.tokens.iter().flat_map(|&cell| rows[cell as usize * 2..][..2].to_vec()).collect();
        let weights = Weights::new(&values, &Device::flex());
        let x = Tensor::from_data(TensorData::new(tokens, [5, 2]), &Device::flex());
        let got = cross.run(&weights, x, &grid).into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(got.len(), expected.len());
        for (got, expected) in got.iter().zip(&expected) {
            assert!((got - expected).abs() < 1e-5, "{got} against {expected}");
        }
    }
}
