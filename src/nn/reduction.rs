//! Reductions: how a list becomes the summary tokens its parent reads.

use anyhow::Result;
use burn::tensor::Tensor;

use crate::nn::attention::AttentionPattern;
use crate::nn::layer::{AttentionBlock, Linear, Norm};
use crate::nn::mixer::{Lists, Site};
use crate::nn::ops::{self, Turns};
use crate::nn::weights::{Builder, Id, Weights};
use crate::schema::{BranchShape, Reducer};
use crate::tensors::{Bounds, Init};

/// What a reduction reads of each list.
pub struct Reading {
    /// Tokens after mixing, `[tokens, width]`.
    pub mixed: Tensor<2>,
    /// The same tokens before mixing.
    pub plain: Tensor<2>,
    /// What the parent record says about each list, `[lists, width]`.
    pub context: Option<Tensor<2>>,
}

/// A reduction in place.
pub trait Reduce: Send + Sync {
    /// Summarize every list as `[lists * outputs, width]`, list after list.
    fn run(&self, weights: &Weights, reading: Reading, lists: &Lists) -> Result<Tensor<2>>;
}

/// Learned queries attending to the list, plus how much evidence it held.
///
/// Attention alone cannot tell one token from many equal ones. Each summary therefore adds a
/// projection of the summed tokens and a direction scaled by how full the list is. Both start at
/// zero.
struct ListPool {
    outputs: usize,
    /// Width of a head.
    dim: usize,
    queries: Id<2>,
    block: AttentionBlock,
    norm: Norm,
    mass: Linear,
    direction: Id<2>,
    /// What the summed tokens are scaled by: one over the root of the branch's capacity.
    scale: f32,
}

impl ListPool {
    fn new(outputs: usize, site: &Site, builder: &mut Builder) -> Self {
        let (width, heads) = (site.width, site.heads);
        let queries = builder.add("queries", [outputs, width], Init::Normal(0.01), false);
        let block = AttentionBlock::new(builder, "0", width, heads, site.expand, site.dropout);
        let norm = Norm::new(builder, "norm", width);
        let mass = Linear::with(builder, "mass", width, outputs * width, Init::Constant(0.0), None);
        let direction = builder.add("direction", [outputs, width], Init::Constant(0.0), false);
        let scale = 1.0 / (site.capacity.max(1) as f32).sqrt();
        Self { outputs, dim: width / heads, queries, block, norm, mass, direction, scale }
    }
}

impl Reduce for ListPool {
    fn run(&self, weights: &Weights, reading: Reading, lists: &Lists) -> Result<Tensor<2>> {
        let (count, outputs, width) = (lists.len(), self.outputs, reading.mixed.dims()[1]);
        // Every list asks the same queries, which what its parent says of it is added to.
        let mut queries = weights.get(self.queries).unsqueeze_dim::<3>(0).expand([count, outputs, width]);
        if let Some(context) = reading.context {
            queries = queries + context.unsqueeze_dim(1);
        }
        let queries = queries.reshape([count * outputs, width]);
        // The queries of a list sit side by side from its start. An index moves only the list's tokens.
        let asked: Vec<f32> = (0..count).flat_map(|_| (0..outputs).map(|query| query as f32)).collect();
        let turns = |positions: &[f32]| Turns::new(positions, self.dim, &weights.device);
        let pattern = AttentionPattern {
            queries: Bounds::even(count, outputs),
            memory: lists.bounds.clone(),
            turns: Some((turns(&asked), turns(&lists.positions))),
            causal: false,
        };
        let queries = self.block.read(weights, queries, reading.mixed.clone(), &pattern);
        let pooled = self.norm.run(weights, queries);
        let total = ops::sum_lists(reading.plain, &lists.bounds) * self.scale;
        let total = self.mass.run(weights, total).reshape([count * outputs, width]);
        let fill = ops::floats(lists.fill.to_vec(), 1, &weights.device);
        let fill = fill.matmul(weights.get(self.direction).reshape([1, outputs * width]));
        Ok(pooled + total + fill.reshape([count * outputs, width]))
    }
}

/// The mean of the list, plus a direction scaled by how full it is.
struct Average(Id<2>);

impl Reduce for Average {
    fn run(&self, weights: &Weights, reading: Reading, lists: &Lists) -> Result<Tensor<2>> {
        let fill = ops::floats(lists.fill.to_vec(), 1, &weights.device);
        Ok(ops::mean_lists(reading.mixed, &lists.bounds) + fill.matmul(weights.get(self.0)))
    }
}

/// Allocate the weights of a branch's reducer.
pub fn build(shape: &BranchShape, site: &Site, builder: &mut Builder) -> Box<dyn Reduce> {
    match shape.reducer {
        Reducer::Attention => Box::new(ListPool::new(shape.outputs, site, builder)),
        Reducer::Mean => Box::new(Average(builder.add("direction", [1, site.width], Init::Constant(0.0), false))),
    }
}
