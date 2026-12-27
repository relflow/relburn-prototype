//! What a prediction of one label from many writes, the likeliest label, its probability and the `top`
//! likeliest, and what it is measured by. Category and Enum use it.

use anyhow::Result;
use arrow::array::{Array, ArrayRef, Float32Array, ListArray, StructArray, UInt32Array};
use arrow::buffer::OffsetBuffer;
use arrow::compute::take;
use arrow::datatypes::{DataType as Arrow, Field, Fields};
use burn::tensor::{Int, Tensor, activation};
use itertools::Itertools;
use std::sync::Arc;

use crate::leaftypes::Sums;

/// What a prediction of labels writes: the likeliest, its probability, and the `top` likeliest.
///
/// That is `value`, of the type of the labels, and `probability` (float32), and when `top` is above zero, `top`: a
/// list of `{value, probability}` pairs. Make it the [`output`](crate::leaftypes::Outline::output) of a head's
/// [`Outline`](crate::leaftypes::Outline), and return [`likeliest`] from
/// [`Head::write`](crate::leaftypes::Head::write).
pub fn fields(label: &Arrow, top: usize) -> Fields {
    let top = (top > 0).then(|| Arc::new(Field::new_list("top", item(label), false)));
    pair(label).iter().cloned().chain(top).collect()
}

/// An element of a list of labels, each with its probability.
pub(crate) fn item(label: &Arrow) -> Field {
    Field::new_list_field(Arrow::Struct(pair(label)), false)
}

/// A label and its probability.
pub(crate) fn pair(label: &Arrow) -> Fields {
    vec![Field::new("value", label.clone(), true), Field::new("probability", Arrow::Float32, false)].into()
}

/// The likeliest of `labels` for each cell's logits, with its probability, and the `top` likeliest
/// with theirs. The first label wins a tie. Each cell has `width` logits, the first for `labels`.
///
/// The arrays are those [`fields`] names, one entry per cell, and the probabilities are a
/// softmax over the first `labels.len()` logits of a cell, so logits beyond them, such as room a
/// vocabulary keeps for labels to come, count for nothing. Without any label the values are null.
///
/// # Panics
///
/// When `width` is less than the number of labels.
pub fn likeliest(labels: &ArrayRef, logits: &[f32], width: usize, cells: usize, top: usize) -> Result<Vec<ArrayRef>> {
    let keep = top.max(1).min(labels.len());
    let (mut chosen, mut chances) = (Vec::new(), Vec::new());
    for row in logits.chunks_exact(width) {
        let row = softmax(&row[..labels.len()]);
        for label in best(&row, keep) {
            chosen.push(label as u32);
            chances.push(row[label]);
        }
    }
    let first: UInt32Array = (0..cells).map(|cell| chosen.get(cell * keep).copied()).collect();
    let chance = (0..cells).map(|cell| chances.get(cell * keep).copied().unwrap_or(0.0));
    let mut columns: Vec<ArrayRef> =
        vec![take(labels, &first, None)?, Arc::new(Float32Array::from_iter_values(chance))];
    if top > 0 {
        columns.push(listed(labels, chosen, chances, std::iter::repeat_n(keep, cells))?);
    }
    Ok(columns)
}

/// A list for each cell of as many labels as `lengths` says, by their places among `labels`, each with its probability.
pub(crate) fn listed(
    labels: &ArrayRef,
    chosen: Vec<u32>,
    chances: Vec<f32>,
    lengths: impl IntoIterator<Item = usize>,
) -> Result<ArrayRef> {
    let named = take(labels, &UInt32Array::from(chosen), None)?;
    let pairs = StructArray::new(pair(labels.data_type()), vec![named, Arc::new(Float32Array::from(chances))], None);
    let (item, offsets) = (Arc::new(item(labels.data_type())), OffsetBuffer::from_lengths(lengths));
    Ok(Arc::new(ListArray::new(item, offsets, Arc::new(pairs), None)))
}

/// The chance of each of a cell's classes, from their logits.
pub(crate) fn softmax(logits: &[f32]) -> Vec<f32> {
    let most = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let odds: Vec<f32> = logits.iter().map(|logit| (logit - most).exp()).collect();
    let total: f32 = odds.iter().sum();
    odds.into_iter().map(|odd| odd / total).collect()
}

/// The places of the `count` largest chances, the largest first, and of two alike the earlier.
pub(crate) fn best(chances: &[f32], count: usize) -> impl Iterator<Item = usize> {
    (0..chances.len())
        .k_smallest_by(count, |&one, &other| chances[other].total_cmp(&chances[one]).then(one.cmp(&other)))
}

/// How far logits are from naming the class each cell is of: the mean cross-entropy.
pub fn cross_entropy(logits: Tensor<2>, truth: Tensor<1, Int>) -> Tensor<1> {
    -activation::log_softmax(logits, 1).gather(1, truth.unsqueeze_dim(1)).mean()
}

/// How many cells' true label is the likeliest.
pub fn right(logits: Tensor<2>, truth: Tensor<1, Int>) -> Tensor<1> {
    let named = logits.argmax(1);
    let truth: Tensor<2, Int> = truth.unsqueeze_dim(1);
    named.clone().equal(truth.cast(named.dtype())).float().sum()
}

/// How many cells' true label is the likeliest, and how many have it among the `top` likeliest, as [`likeliest`]
/// orders labels: a head's [`tally`](crate::leaftypes::Head::tally). Each cell has a logit for every label, and `truth`
/// is its label's place.
pub fn tally(logits: Tensor<2>, truth: Tensor<1, Int>, top: usize) -> Tensor<1> {
    let [_, size] = logits.dims();
    let truth: Tensor<2, Int> = truth.unsqueeze_dim(1);
    let own = logits.clone().gather(1, truth.clone());
    // Labels that come before the true one: likelier, or as likely and earlier.
    let places = Tensor::<1, Int>::arange(0..size as i64, &logits.device()).cast(truth.dtype());
    let earlier = places.unsqueeze_dim::<2>(0).lower(truth);
    let before = logits.clone().greater(own.clone()).bool_or(logits.equal(own).bool_and(earlier));
    let rank = before.int().sum_dim(1);
    let within = |most: usize| rank.clone().lower_elem(most as i64).float().sum();
    Tensor::cat(vec![within(1), within(top)], 0)
}

/// How many true labels the model knows, how many of those it names, and with `top`, how many are among that many of
/// the likeliest. The loss is of the known labels.
pub fn metrics(sums: &Sums, top: usize) -> Vec<(String, f64)> {
    let loss = sums.loss / sums.cells;
    let mut found: Vec<(String, f64)> = vec![
        ("targets.known".into(), sums.cells),
        ("targets.unavailable".into(), sums.valued - sums.cells),
        ("coverage.content".into(), sums.cells / sums.valued),
        ("accuracy.content".into(), sums.at(0) / sums.cells),
        ("accuracy.all".into(), sums.at(0) / sums.valued),
        ("loss.content".into(), loss),
        ("nll.content".into(), loss),
    ];
    if top > 0 {
        found.push((format!("accuracy.top{top}"), sums.at(1) / sums.cells));
    }
    found
}
