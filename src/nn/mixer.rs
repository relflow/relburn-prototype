//! Mixers: how the tokens of one list exchange information.

use anyhow::Result;
use burn::tensor::Tensor;
use std::sync::Arc;

use crate::nn::attention::AttentionPattern;
use crate::nn::convolution::ConvolutionStack;
use crate::nn::layer::AttentionBlock;
use crate::nn::ops::Turns;
use crate::nn::weights::{Builder, Weights};
use crate::schema::{BranchShape, Mixer};
use crate::tensors::{Bounds, Positions};

/// Where a mixer or a reduction goes.
#[derive(Clone, Debug)]
pub struct Site {
    /// Width of every token.
    pub width: usize,
    /// The branch's attention heads and feed-forward multiple.
    pub heads: usize,
    pub expand: usize,
    /// Most tokens a list can hold, or held in the data if the branch has no length.
    pub capacity: usize,
    /// Share of values that dropout zeroes while training.
    pub dropout: f32,
    /// Whether a mixer must keep each token from reading those after it in its list. A reduction reads them all.
    pub causal: bool,
}

impl Site {
    /// Where the parts of a branch go in a model of this width.
    pub fn new(width: usize, shape: &BranchShape, capacity: usize) -> Self {
        let &BranchShape { heads, expand, dropout, causal, .. } = shape;
        Self { width, heads, expand, capacity, dropout: dropout as f32, causal }
    }
}

/// The lists of a branch: whose tokens are whose, and the position of each.
#[derive(Clone, Debug)]
pub struct Lists {
    /// Tokens of list `l`: `bounds[l]..bounds[l + 1]`. No list is empty.
    pub bounds: Bounds,
    /// The position of each token in its list, for rotary attention: counted, with a gap for each null record, or what
    /// its branch's index gives its record.
    pub positions: Positions,
    /// Share of the branch's capacity each list fills.
    pub fill: Arc<Vec<f32>>,
    /// In a branch with one token for each record: the position of its record in the list, whatever an index says.
    pub steps: Option<Arc<Vec<u32>>>,
}

impl Lists {
    pub fn len(&self) -> usize {
        self.bounds.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A mixer in place.
pub trait Mix: Send + Sync {
    /// Update every token from the others in its list. `tokens` is `[tokens, width]`.
    fn run(&self, weights: &Weights, tokens: Tensor<2>, lists: &Lists) -> Result<Tensor<2>>;
}

/// Self-attention layers over the whole list.
struct TransformerStack {
    blocks: Vec<AttentionBlock>,
    /// Width of a head.
    dim: usize,
    causal: bool,
}

impl TransformerStack {
    fn new(layers: usize, site: &Site, builder: &mut Builder) -> Self {
        let block = |at: usize| {
            AttentionBlock::new(builder, &at.to_string(), site.width, site.heads, site.expand, site.dropout)
        };
        Self { blocks: (0..layers).map(block).collect(), dim: site.width / site.heads, causal: site.causal }
    }
}

impl Mix for TransformerStack {
    fn run(&self, weights: &Weights, tokens: Tensor<2>, lists: &Lists) -> Result<Tensor<2>> {
        let turns = Turns::new(&lists.positions, self.dim, &weights.device);
        let pattern = AttentionPattern {
            queries: lists.bounds.clone(),
            memory: lists.bounds.clone(),
            turns: Some((turns.clone(), turns)),
            causal: self.causal,
        };
        Ok(self.blocks.iter().fold(tokens, |tokens, block| block.mix(weights, tokens, &pattern)))
    }
}

/// Allocate the weights of a branch's mixer, if it has one.
pub fn build(shape: &BranchShape, site: &Site, builder: &mut Builder) -> Option<Box<dyn Mix>> {
    let layers = shape.layers.unwrap_or(1);
    shape.mixes().map(|mixer| match mixer {
        Mixer::Transformer => Box::new(TransformerStack::new(layers, site, builder)) as _,
        Mixer::Convolution => Box::new(ConvolutionStack::new(layers, site, builder)) as _,
    })
}
