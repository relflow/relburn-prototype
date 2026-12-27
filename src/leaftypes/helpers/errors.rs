//! How far predicted numbers are off, over a pass: the mean absolute error and the root of the mean squared one.
//! Number, Duration, Ordinal, Vector and Coordinates are measured by them.

use burn::tensor::{DType, Tensor};

use crate::leaftypes::Sums;

/// The sum of the errors' sizes, and of their squares: a head's [`tally`](crate::leaftypes::Head::tally). Errors in a
/// unit near their own size, such as the values' standard deviation, stay within what float32 holds.
pub fn tally(errors: Tensor<2>) -> Tensor<1> {
    let squares = errors.clone() * errors.clone();
    Tensor::cat(vec![errors.abs().sum(), squares.sum()], 0).cast(DType::F32)
}

/// `mae.content` and `rmse.content` of `count` errors, whose [`tally`] counted them in this `unit`.
pub fn metrics(sums: &Sums, count: f64, unit: f64) -> Vec<(String, f64)> {
    let (mean, squared) = (sums.at(0) / count, sums.at(1) / count);
    vec![("mae.content".into(), unit * mean), ("rmse.content".into(), unit * squared.sqrt())]
}
