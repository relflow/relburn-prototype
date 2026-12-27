//! Functions with a gradient of their own.
//!
//! Autodiff takes each of Burn's operations back by itself, and keeps what that needs. Where one formula takes several of
//! them back together, it can keep fewer tensors, and a card runs fewer kernels.

use burn::backend::autodiff::checkpoint::{base::Checkpointer, strategy::NoCheckpointing};
use burn::backend::autodiff::grads::Gradients;
use burn::backend::autodiff::ops::{Backward, Ops, OpsKind};
use burn::backend::{Autodiff, Backend, DispatchKindConversion, Flex};
use burn::tensor::{DispatchTensor, Tensor};
use parking_lot::Mutex;
use std::fmt::{Debug, Formatter, Result};
use std::sync::Arc;

/// `y`, which was computed from the [`plain`] values of `of`, as a function of them: `back` makes the gradient of each from
/// that of `y`, all of them plain too. Where no gradients are recorded, it is `y` as it is.
pub fn own_gradient<const D: usize, const N: usize>(
    of: [Tensor<D>; N],
    y: Tensor<D>,
    back: impl FnOnce(Tensor<D>) -> [Tensor<D>; N] + Send + 'static,
) -> Tensor<D> {
    if !of[0].device().is_autodiff() {
        return y;
    }
    let back = Back(Arc::new(Mutex::new(Some(Box::new(back)))));
    #[cfg(feature = "gpu")]
    if y.device() != burn::tensor::Device::flex() {
        return recorded::<burn::backend::Cube, D, N>(of, y, back);
    }
    recorded::<Flex, D, N>(of, y, back)
}

/// The values of `x` apart from the graph of a gradient.
pub fn plain<const D: usize>(x: &Tensor<D>) -> Tensor<D> {
    if x.device().is_autodiff() { x.clone().inner() } else { x.clone() }
}

fn recorded<B: Backend, const D: usize, const N: usize>(of: [Tensor<D>; N], y: Tensor<D>, back: Back<D, N>) -> Tensor<D>
where
    DispatchTensor: DispatchKindConversion<B> + DispatchKindConversion<Autodiff<B>>,
{
    let nodes = of.map(|x| x.try_into_primitive::<Autodiff<B>>().expect("a tensor with a gradient").node());
    let y = y.try_into_primitive::<B>().expect("a tensor without a gradient");
    Tensor::from_primitive::<Autodiff<B>>(
        match OwnBackward.prepare::<NoCheckpointing>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish(back, y),
            OpsKind::UnTracked(prep) => prep.finish(y),
        },
    )
}

/// The gradient of each of `N` tensors from that of what was made of them. It is called once at most.
type Formula<const D: usize, const N: usize> = Box<dyn FnOnce(Tensor<D>) -> [Tensor<D>; N] + Send>;

#[derive(Clone)]
struct Back<const D: usize, const N: usize>(Arc<Mutex<Option<Formula<D, N>>>>);

impl<const D: usize, const N: usize> Debug for Back<D, N> {
    fn fmt(&self, f: &mut Formatter) -> Result {
        f.write_str("Back")
    }
}

#[derive(Debug)]
struct OwnBackward<const D: usize>;

impl<B: Backend, const D: usize, const N: usize> Backward<B, N> for OwnBackward<D>
where
    DispatchTensor: DispatchKindConversion<B>,
{
    type State = Back<D, N>;

    fn backward(self, ops: Ops<Self::State, N>, grads: &mut Gradients, _: &mut Checkpointer) {
        let back = ops.state.0.lock().take().expect("a backward pass comes by once");
        let of = back(Tensor::from_primitive::<B>(grads.consume::<B>(&ops.node)));
        for (node, grad) in ops.parents.into_iter().zip(of) {
            if let Some(node) = node {
                grads
                    .register::<B>(node.id, grad.try_into_primitive::<B>().expect("a gradient without one of its own"));
            }
        }
    }
}
