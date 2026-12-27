//! The product of many rows by a weight, whose gradient adds up blocks of rows.
//!
//! The gradient of the weight, `xᵀ·dy`, is a small matrix of sums over every row of a batch, and the kernels that Burn
//! chooses from on a card share a product out by the cells of its result. For 150,000 rows of 128 by 384 that took
//! 3.7 ms on an RTX 3090, and 0.74 ms as the sum of a batch of products of 4,096 rows each.

use burn::tensor::Tensor;

use crate::nn::gradient::{own_gradient, plain};

/// Rows of a block.
const BLOCK: usize = 4096;

/// `x @ weight`: `[rows, inputs]` by `[inputs, outputs]`.
pub fn rows_by_weight(x: Tensor<2>, weight: Tensor<2>) -> Tensor<2> {
    let (rows, by) = (plain(&x), plain(&weight));
    let y = rows.clone().matmul(by.clone());
    own_gradient([x, weight], y, |grad| [grad.clone().matmul(by.transpose()), by_blocks(rows, grad)])
}

/// `xᵀ·grad`, as the sum of its blocks' and that of the rows left over.
fn by_blocks(x: Tensor<2>, grad: Tensor<2>) -> Tensor<2> {
    let rows = x.dims()[0];
    let (count, whole) = (rows / BLOCK, rows / BLOCK * BLOCK);
    if count < 2 {
        return x.transpose().matmul(grad);
    }
    let blocks = |x: &Tensor<2>| x.clone().slice(0..whole).reshape([count, BLOCK, x.dims()[1]]);
    let sum = blocks(&x).swap_dims(1, 2).matmul(blocks(&grad)).sum_dim(0).squeeze_dim::<2>(0);
    if rows == whole { sum } else { sum + x.slice(whole..rows).transpose().matmul(grad.slice(whole..rows)) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, Distribution};

    #[test]
    fn a_gradient_by_blocks_is_the_whole_one() {
        let device = Device::flex().autodiff();
        for rows in [100, 2 * BLOCK, 2 * BLOCK + 77] {
            let random = |shape: [usize; 2]| Tensor::<2>::random(shape, Distribution::Uniform(-1.0, 1.0), &device);
            let (x, weight, pull) = (random([rows, 3]), random([3, 2]), random([rows, 2]));
            let run = |multiply: fn(Tensor<2>, Tensor<2>) -> Tensor<2>| {
                let [x, weight] = [&x, &weight].map(|tensor| tensor.clone().detach().require_grad());
                let y = multiply(x.clone(), weight.clone());
                let grads = (y.clone() * pull.clone().detach()).sum().backward();
                let found = [y.inner(), x.grad(&grads).unwrap(), weight.grad(&grads).unwrap()];
                found.map(|tensor| tensor.into_data().try_into_vec::<f32>().unwrap()).concat()
            };
            let (ours, burns) = (run(rows_by_weight), run(Tensor::matmul));
            assert!(ours.iter().zip(&burns).all(|(ours, burns)| (ours - burns).abs() < 1e-3), "{rows} rows");
        }
    }
}
