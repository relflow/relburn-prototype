//! Rows of a tensor on a card, taken by index.
//!
//! On a card Burn merges operations into one kernel where their shapes are alike, a single row counting as any number
//! of them. Merged so, both of its ways to take rows go wrong (burn-cubecl-fusion 0.22.1): `gather` looks for its index
//! as if it had as many rows as its neighbours, and reads what is not its own, and either fails where a neighbour sums
//! what it reads from. An operation of a backend extension is never merged, so this one is.
//!
//! It is Burn's `select`, with the gradient of `gather`. That of `select` gives each column one thread, which walks every
//! row in turn, and took half of a training step. That of `gather` has a thread for each value.

use burn::backend::ops::FloatTensorOps;
use burn::backend::tensor::{FloatTensor, IntTensor};
use burn::backend::{Backend, Dispatch, backend_extension};
use burn::tensor::{IndexingUpdateOp, Int, Shape, Tensor};
use burn_cubecl::CubeBackend;

use crate::nn::gradient::{own_gradient, plain};

/// The rows of `x` that `rows` names, in its order.
pub fn take(x: Tensor<2>, rows: Tensor<1, Int>) -> Tensor<2> {
    let (held, rows) = (x.dims()[0], if x.device().is_autodiff() { rows.inner() } else { rows });
    let y = Dispatch::take_rows(plain(&x).into_dispatch(), rows.clone().into_dispatch());
    own_gradient([x], Tensor::from_dispatch(y), move |grad| {
        // Each row gets the sum of what those taken from it get. On a card these sums are atomic, so their order, and
        // the last bits of a sum, can change from run to run.
        let ([taken, width], zeros) = (grad.dims(), Tensor::zeros([held, grad.dims()[1]], &grad.device()));
        [zeros.scatter(0, rows.unsqueeze_dim::<2>(1).expand([taken, width]), grad, IndexingUpdateOp::Add)]
    })
}

#[backend_extension(Cube, Fusion)]
pub trait TakeRows: Backend {
    #[fusion(dtype = x, shape = Shape::new([rows[0], x[1]]))]
    fn take_rows(x: FloatTensor<Self>, rows: IntTensor<Self>) -> FloatTensor<Self>;
}

impl TakeRows for CubeBackend {
    fn take_rows(x: FloatTensor<Self>, rows: IntTensor<Self>) -> FloatTensor<Self> {
        Self::float_select(x, 0, rows)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::take;
    use crate::nn::ops::index;
    use burn::tensor::{Device, Distribution, Tensor, activation};

    /// Against `select` on the CPU, and its gradient.
    #[test]
    fn a_card_takes_the_rows_the_cpu_does() {
        let (cpu, card) = (Device::flex().autodiff(), Device::cuda(0).autodiff());
        for (held, width, rows) in [(5, 7, vec![4, 0, 4, 2, 4]), (3, 16, vec![1]), (1, 1, vec![0]), (4, 1, vec![3, 3])]
        {
            let random = |shape: [usize; 2]| {
                Tensor::<2>::random(shape, Distribution::Uniform(-1.0, 1.0), &Device::flex()).into_data()
            };
            let (x, pull) = (random([held, width]), random([rows.len(), width]));
            let run = |device: &Device| {
                let x = Tensor::<2>::from_data(x.clone(), device).require_grad();
                let rows = index(rows.clone(), device);
                let y = if device == &cpu { x.clone().select(0, rows) } else { take(x.clone(), rows) };
                let grads = (y.clone() * Tensor::from_data(pull.clone(), device)).sum().backward();
                [y.inner(), x.grad(&grads).unwrap()].map(|tensor| tensor.into_data().try_into_vec::<f32>().unwrap())
            };
            for (want, got) in run(&cpu).iter().zip(run(&card)) {
                assert!(want.iter().zip(&got).all(|(a, b)| (a - b).abs() < 1e-6), "{rows:?}: {want:?}, {got:?}");
            }
        }
    }

    /// One row of a table beside operations on many rows, and the same table summed: what goes wrong where Burn merges
    /// them, now and then.
    #[test]
    fn a_single_row_is_the_right_one_whatever_is_computed_around_it() {
        let device = Device::cuda(0);
        let random = |shape: [usize; 2]| Tensor::<2>::random(shape, Distribution::Uniform(-1.0, 1.0), &device);
        let (table, beside) = (random([6, 16]), random([9, 16]));
        let host = |tensor: Tensor<2>| tensor.into_data().try_into_vec::<f32>().unwrap();
        let rows = host(table.clone());
        for turn in 0..60 {
            let at = turn % 6;
            let one = take(table.clone(), index(vec![at as i64], &device)) + 0.25;
            let many = beside.clone() * one.clone() + activation::softmax(table.clone(), 1).mean_dim(0);
            let (one, _) = (host(one), host(many));
            let right = one.iter().zip(&rows[at * 16..]).all(|(got, want)| (got - want - 0.25).abs() < 1e-6);
            assert!(right, "turn {turn}");
        }
    }
}
