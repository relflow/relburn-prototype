//! Ragged attention on a card, in kernels of our own.
//!
//! This is flash attention, forward and backward. The forward gives each block of up to [`ROWS`] queries of one list and
//! one head a cube, a thread a row. Keys and values pass through shared memory [`TILE`] rows at a time, and each query
//! keeps a running maximum and sum (online softmax). The backward is FlashAttention-2's without atomics: one kernel
//! for the queries' gradient, a thread a query over tiles of keys, and one for that of the keys and values, a thread a
//! key over tiles of the queries that read it. Every key belongs to one list, so each row of a gradient is written once,
//! and the result does not depend on the order kernels run in.
//!
//! In a causal list, which reads itself, a row reads the rows up to its own. The blocks leave out what none of their
//! rows reads, and in each tile a row stops at its own position, or as a key starts there. That is a kernel of its own, by
//! a compile-time flag, so that other attention runs what it ran.

use burn::backend::autodiff::checkpoint::{base::Checkpointer, strategy::CheckpointStrategy};
use burn::backend::autodiff::grads::Gradients;
use burn::backend::autodiff::ops::{Backward, Ops, OpsKind};
use burn::backend::fusion::custom::TensorSpec;
use burn::backend::ops::{FloatTensorOps, IntTensorOps};
use burn::backend::tensor::FloatTensor;
use burn::backend::{Autodiff, Backend, Dispatch, ExtensionType, TensorMetadata, backend_extension};
use burn::tensor::{Tensor, TensorData};
use burn_cubecl::CubeBackend;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::ops::numeric::empty_device_contiguous_dtype;
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::{CubeCount, CubeDim, TensorArg};

use super::AttentionPattern;
use super::kernels::{forward_kernel, key_grad_kernel, query_grad_kernel};

/// Rows of a block, a thread each.
const ROWS: usize = 64;
/// Rows staged through shared memory at a time: keys and values, or queries and their gradients.
const TILE: usize = 32;

/// [`ragged_attention`](super::ragged_attention) on a card.
pub fn ragged_attention(q: Tensor<3>, k: Tensor<3>, v: Tensor<3>, pattern: &AttentionPattern) -> Tensor<3> {
    let [q, k, v] = [q, k, v].map(Tensor::into_dispatch);
    // The heads are turned already. The card runs the operation later, and would hold the tensors until then.
    let pattern = AttentionPattern { turns: None, ..pattern.clone() };
    Tensor::from_dispatch(Dispatch::ragged_attention(q, k, v, pattern).0)
}

#[backend_extension(Cube, Fusion, Autodiff)]
pub trait RaggedAttention: Backend {
    /// What each query reads, and the logarithm of the sum of its scores' exponentials, `[queries, heads, 1]`, which the
    /// gradient needs.
    #[fusion(meta = |q, _, _, _| (q.clone(), TensorSpec::new([q.shape[0], q.shape[1], 1].into(), q.dtype)))]
    fn ragged_attention(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        pattern: AttentionPattern,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    /// The gradients of the queries, the keys and the values, given that of the output.
    #[fusion(meta = |kept, _, _| (kept.q.clone(), kept.k.clone(), kept.v.clone()))]
    fn ragged_attention_backward(
        #[extension_type] kept: Attended<Self>,
        grad: FloatTensor<Self>,
        pattern: AttentionPattern,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}

/// What the gradient needs: the inputs and both outputs.
#[derive(Clone, Debug, ExtensionType)]
#[extension_type(fusion)]
pub struct Attended<B: Backend> {
    q: FloatTensor<B>,
    k: FloatTensor<B>,
    v: FloatTensor<B>,
    out: FloatTensor<B>,
    log_sums: FloatTensor<B>,
}

impl RaggedAttention for CubeBackend {
    fn ragged_attention(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        pattern: AttentionPattern,
    ) -> (CubeTensor, CubeTensor) {
        let [q, k, v] = [q, k, v].map(into_contiguous);
        let [rows, heads, dim] = q.shape().dims();
        let (out, log_sums) = (empty(&q, [rows, heads, dim]), empty(&q, [rows, heads, 1]));
        if let Some((blocks, cubes)) = uploaded(query_blocks(&pattern), &q) {
            let (client, threads, scale) = (q.client.clone(), CubeDim::new_1d(ROWS as u32), scale(dim));
            let [q, k, v, blocks, out, log_sums] = [&q, &k, &v, &blocks, &out, &log_sums].map(arg);
            forward_kernel::launch(
                &client,
                cubes,
                threads,
                q,
                k,
                v,
                blocks,
                out,
                log_sums,
                scale,
                dim,
                TILE,
                pattern.causal,
            );
        }
        (out, log_sums)
    }

    fn ragged_attention_backward(
        kept: Attended<Self>,
        grad: CubeTensor,
        pattern: AttentionPattern,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let [q, k, v, out, log_sums, grad] =
            [kept.q, kept.k, kept.v, kept.out, kept.log_sums, grad].map(into_contiguous);
        // The sum of each output times its gradient, `[queries, heads, 1]`.
        let delta = into_contiguous(Self::float_sum_dim(Self::float_mul(grad.clone(), out), 2));
        let [dq, dk, dv] = [&q, &k, &v].map(|x| empty(x, x.shape().dims::<3>()));
        let dim = q.shape()[2];
        let (client, threads, scale) = (q.client.clone(), CubeDim::new_1d(ROWS as u32), scale(dim));
        let inputs = || [&q, &k, &v, &grad, &log_sums, &delta].map(arg);
        if let Some((blocks, cubes)) = uploaded(query_blocks(&pattern), &q) {
            let ([q, k, v, grad, log_sums, delta], [blocks, dq]) = (inputs(), [&blocks, &dq].map(arg));
            query_grad_kernel::launch(
                &client,
                cubes,
                threads,
                q,
                k,
                v,
                grad,
                log_sums,
                delta,
                blocks,
                dq,
                scale,
                dim,
                TILE,
                pattern.causal,
            );
        }
        if let Some((blocks, cubes)) = uploaded(key_blocks(&pattern), &q) {
            let ([q, k, v, grad, log_sums, delta], [blocks, dk, dv]) = (inputs(), [&blocks, &dk, &dv].map(arg));
            key_grad_kernel::launch(
                &client,
                cubes,
                threads,
                q,
                k,
                v,
                grad,
                log_sums,
                delta,
                blocks,
                dk,
                dv,
                scale,
                dim,
                TILE,
                pattern.causal,
            );
        }
        (dq, dk, dv)
    }
}

impl<B: RaggedAttention, C: CheckpointStrategy> RaggedAttention for Autodiff<B, C> {
    fn ragged_attention(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        pattern: AttentionPattern,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let nodes = [q.node(), k.node(), v.node()];
        let [q, k, v] = [q, k, v].map(|tensor| tensor.into_primitive());
        let (out, log_sums) = B::ragged_attention(q.clone(), k.clone(), v.clone(), pattern.clone());
        let kept = Attended { q, k, v, out: out.clone(), log_sums: log_sums.clone() };
        let out = match AttentionBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish((kept, pattern), out),
            OpsKind::UnTracked(prep) => prep.finish(out),
        };
        (out, FloatTensor::<Self>::new(log_sums))
    }

    fn ragged_attention_backward(
        _: Attended<Self>,
        _: FloatTensor<Self>,
        _: AttentionPattern,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        panic!("the gradient of attention has no gradient of its own")
    }
}

#[derive(Debug)]
struct AttentionBackward;

impl<B: RaggedAttention> Backward<B, 3> for AttentionBackward {
    type State = (Attended<B>, AttentionPattern);

    fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _: &mut Checkpointer) {
        let (kept, pattern) = ops.state;
        let (q, k, v) = B::ragged_attention_backward(kept, grads.consume::<B>(&ops.node), pattern);
        for (parent, grad) in ops.parents.into_iter().zip([q, k, v]) {
            if let Some(parent) = parent {
                grads.register::<B>(parent.id, grad);
            }
        }
    }
}

/// What scores are multiplied by.
fn scale(dim: usize) -> f32 {
    1.0 / (dim as f32).sqrt()
}

/// A tensor of this shape beside `x`, its values to be written.
fn empty(x: &CubeTensor, shape: [usize; 3]) -> CubeTensor {
    empty_device_contiguous_dtype(x.client.clone(), x.device.clone(), shape.into(), x.dtype)
}

/// A tensor as a kernel takes it.
fn arg(tensor: &CubeTensor) -> TensorArg {
    tensor.clone().into_tensor_arg()
}

/// A table of blocks on the card, and a cube for each block and head of `x`. None where there are no blocks.
fn uploaded(blocks: Vec<[u32; 4]>, x: &CubeTensor) -> Option<(CubeTensor, CubeCount)> {
    let (count, heads) = (blocks.len(), x.shape()[1]);
    let table = TensorData::new(blocks.into_flattened(), [count, 4]);
    let cubes = CubeCount::Static(count as u32, heads as u32, 1);
    (count > 0).then(|| (CubeBackend::int_from_data(table, &x.device), cubes))
}

/// The queries of each block, and the rows of memory they read: `[first, end, memory, memory end]`.
fn query_blocks(pattern: &AttentionPattern) -> Vec<[u32; 4]> {
    let blocks = pattern.queries.blocks(ROWS).into_iter().map(|(list, first, rows)| {
        let (end, memory) = (first + rows, pattern.memory.run(list));
        [first, end, memory.start, if pattern.causal { end } else { memory.end }].map(|row| row as u32)
    });
    blocks.collect()
}

/// The rows of memory of each block, and the queries that read them: `[first, end, queries, queries end]`.
fn key_blocks(pattern: &AttentionPattern) -> Vec<[u32; 4]> {
    let blocks = pattern.memory.blocks(ROWS).into_iter().map(|(list, first, rows)| {
        let queries = pattern.queries.run(list);
        [first, first + rows, if pattern.causal { first } else { queries.start }, queries.end].map(|row| row as u32)
    });
    blocks.collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_cover_every_row_once() {
        let pattern = |queries: Vec<u32>, memory: Vec<u32>, causal| AttentionPattern {
            queries: queries.into(),
            memory: memory.into(),
            turns: None,
            causal,
        };
        let uneven = pattern(vec![0, 3, 3, 200], vec![0, 0, 70, 75], false);
        let by_query = [[0, 3, 0, 0], [3, 67, 70, 75], [67, 131, 70, 75], [131, 195, 70, 75], [195, 200, 70, 75]];
        assert_eq!(query_blocks(&uneven), by_query);
        assert_eq!(key_blocks(&uneven), [[0, 64, 3, 3], [64, 70, 3, 3], [70, 75, 3, 200]]);
        // Rows that see only themselves and those before them need no memory past the last of their block, and are
        // memory to no query before the first.
        let causal = pattern(vec![0, 3, 130], vec![0, 3, 130], true);
        assert_eq!(query_blocks(&causal), [[0, 3, 0, 3], [3, 67, 3, 67], [67, 130, 3, 130]]);
        assert_eq!(key_blocks(&causal), [[0, 3, 0, 3], [3, 67, 3, 130], [67, 130, 67, 130]]);
    }
}
