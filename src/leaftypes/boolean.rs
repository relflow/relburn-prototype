//! Booleans: a direction, and which way to go along it.

use anyhow::{Result, bail, ensure};
use arrow::array::{ArrayRef, BooleanArray, Float32Array};
use arrow::datatypes::{DataType as Arrow, Field as ArrowField};
use burn::tensor::{IndexingUpdateOp, Tensor, activation};
use itertools::Itertools;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use super::contract::{self, FieldBuilder, Fingerprint, Head, Kind};
use super::helpers::drift::{self, Drift};
use super::{Cell, Cells, Column, Encoded, Floats, Init, LinearLayer, OnHost, Skipped, Sums, VectorLayer, Written};
use crate::settings::{JsonSchema, OneOrMany, Validate};
use crate::tensors::state::balance;

/// True and false, or 1 and 0.
pub struct Boolean;

/// True or false, also given as 1 and 0. Predicts a ``value`` and the ``probability`` of true.
///
/// ``threshold`` affects the decision metrics alone: accuracy, precision, recall and
/// specificity count a probability of true above it as true. The prediction stays the probability.
#[derive(Clone, Deserialize, JsonSchema, Validate)]
#[serde(default, deny_unknown_fields)]
#[garde(allow_unvalidated)]
pub struct Settings {
    /// Where a probability of true counts as true for the decision metrics: one value in [0, 1], or a list of
    /// them, each measured, repeats left out.
    threshold: OneOrMany<f64>,
}

impl Default for Settings {
    fn default() -> Self {
        Self { threshold: OneOrMany(vec![0.5]) }
    }
}

impl Kind for Boolean {
    type Settings = Settings;
    type Learned = Learned;
    type Field = Field;

    const WANTS: &'static str = "a boolean column, or one of zeros and ones";

    fn accepts(column: &Arrow) -> bool {
        matches!(column, Arrow::Boolean | Arrow::Null) || column.is_integer() || column.is_floating()
    }

    fn arrow(_: &Settings) -> Arrow {
        Arrow::Boolean
    }

    fn check(settings: &Settings) -> Result<()> {
        let all = &settings.threshold;
        ensure!(!all.is_empty(), "threshold must be a number, or a list of them, got an empty list");
        if let Some(wrong) = all.iter().find(|threshold| !(0.0..=1.0).contains(*threshold)) {
            bail!("threshold must be from 0 to 1, got {wrong}");
        }
        Ok(())
    }

    fn learn(_: &Settings, learned: &mut Learned, column: &Column) -> Result<Skipped> {
        let read = mark(column, 0.0, 1.0)?;
        read.content.values.iter().for_each(|&flag| learned.counts[flag as usize] += 1);
        Ok(Skipped::from(&read))
    }

    fn bind(settings: Settings, learned: Learned, builder: &mut FieldBuilder) -> Result<Field> {
        let value = ArrowField::new("value", Arrow::Boolean, false);
        builder.head.output = vec![value, ArrowField::new("probability", Arrow::Float32, false)].into();
        let thresholds = settings.threshold.iter().copied().unique_by(|threshold| threshold.to_bits());
        Ok(Field {
            learned,
            thresholds: thresholds.collect(),
            direction: builder.layers.vector("direction", builder.width, Init::Constant(1.0)),
            value: builder.head.layers.linear("value", builder.width, 1),
        })
    }
}

/// How many values are false, then true.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Learned {
    counts: [u64; 2],
}

impl Fingerprint for Learned {
    fn merge(&mut self, other: Self) {
        self.counts.iter_mut().zip(other.counts).for_each(|(own, theirs)| *own += theirs);
    }

    fn drift(&self, current: &Self) -> Option<Drift> {
        drift::counts(&self.counts, &current.counts)
    }
}

crate::tensors! {
    /// Which way a cell goes along the direction: 1 for true and -1 for false.
    pub struct Input { sign: Floats }

    /// 1 for true and 0 for false.
    pub struct Truth { flag: Floats }
}

/// Each flag as one of two values. Flags often arrive as 0 and 1, and any other number is a mistake.
fn mark(column: &Column, no: f32, yes: f32) -> Result<Encoded<Floats>> {
    let mark = |&number: &f64| match number {
        0.0 => Cell::Known(no),
        1.0 => Cell::Known(yes),
        _ => Cell::Mistake("holds a number other than 0 and 1. Use true, false, 0 or 1".into()),
    };
    Ok(Encoded::sort(column.numbers(0)?.values().iter().map(mark)).map(Floats::one))
}

/// Steps of the logit that AUROC counts cells in, 1/2048 wide. It is then within 0.0001 of exact, unless all logits lie
/// within a few of those steps.
const BINS: usize = 1 << 16;
/// The largest logit told apart. Past it, float32 has little room between a probability and 1.
const REACH: f32 = 16.0;

pub struct Field {
    learned: Learned,
    /// Where a probability of true counts as true, each once, in the order given.
    thresholds: Vec<f64>,
    /// The direction true goes along, and false against.
    direction: VectorLayer,
    /// The logit of true.
    value: LinearLayer,
}

impl Field {
    /// How much the loss weighs a cell that is false, and one that is true.
    fn weights(&self) -> [f64; 2] {
        balance(&self.learned.counts).try_into().expect("a weight for each of two answers")
    }

    /// How far these weights move the logit of true from where the chance of true has it.
    fn lean(&self) -> f64 {
        let [no, yes] = self.weights();
        (yes / no).ln()
    }
}

impl contract::Field for Field {
    type Input = Input;

    fn encode(&self, column: &Column, _: Option<&mut dyn RngCore>) -> Result<Encoded<Input<OnHost>>> {
        Ok(mark(column, -1.0, 1.0)?.map(|sign| Input { sign }))
    }

    fn embed(&self, cells: &Cells, Input { sign }: Input) -> Result<Tensor<2>> {
        Ok(cells.vector(&self.direction)? * sign)
    }
}

impl Head for Field {
    type Truth = Truth;

    fn truth(&self, column: &Column) -> Result<Encoded<Truth<OnHost>>> {
        Ok(mark(column, 0.0, 1.0)?.map(|flag| Truth { flag }))
    }

    fn decode(&self, cells: &Cells, pooled: Tensor<2>) -> Result<Tensor<2>> {
        Ok(cells.linear(&self.value, pooled)? - self.lean())
    }

    /// Binary cross-entropy, with the rarer answer weighing more.
    fn loss(&self, Truth { flag }: Truth, logit: Tensor<2>) -> Tensor<1> {
        let ([no, yes], logit) = (self.weights(), logit + self.lean());
        let weight = flag.clone() * (yes - no) + no;
        let loss = activation::softplus(logit.clone(), 1.0) - logit * flag;
        (loss * weight).mean()
    }

    /// How many cells of each answer fall in each of 65,536 equal steps of the logit, false first, then how many of
    /// the true and of all cells pass each threshold.
    fn tally(&self, Truth { flag }: Truth, logit: Tensor<2>) -> Option<Tensor<1>> {
        let [count, _] = logit.dims();
        let step = ((logit.clone() / REACH).clamp(-1.0, 1.0) + 1.0) * (BINS as f32 / 2.0);
        let step = step.floor().clamp_max((BINS - 1) as f32) + flag.clone() * BINS as f32;
        let (none, one) = (Tensor::zeros([2 * BINS], &logit.device()), Tensor::ones([count], &logit.device()));
        let steps = none.select_assign(0, step.int().reshape([count]), one, IndexingUpdateOp::Add);
        let chance = activation::sigmoid(logit);
        let passed = self.thresholds.iter().flat_map(|&threshold| {
            let said = chance.clone().greater_elem(threshold as f32).float();
            [(said.clone() * flag.clone()).sum(), said.sum()]
        });
        Some(Tensor::cat(std::iter::once(steps).chain(passed).collect(), 0))
    }

    /// The area under the ROC curve, and at each threshold, accuracy, precision, recall and specificity. A ratio of
    /// nothing is 0 here, as in torchmetrics.
    fn metrics(&self, sums: &Sums) -> Vec<(String, f64)> {
        let share = |part: f64, whole: f64| if whole > 0.0 { part / whole } else { 0.0 };
        // Each true cell wins over the false ones of lower steps, and half over those of its own.
        let (mut no, mut yes, mut won) = (0.0, 0.0, 0.0);
        for step in 0..BINS {
            let (falses, trues) = (sums.at(step), sums.at(BINS + step));
            won += trues * (no + falses / 2.0);
            (no, yes) = (no + falses, yes + trues);
        }
        let mut found = vec![("auc.content".into(), share(won, no * yes))];
        for (at, &threshold) in self.thresholds.iter().enumerate() {
            let (hit, said) = (sums.at(2 * BINS + 2 * at), sums.at(2 * BINS + 2 * at + 1));
            let rejected = no - (said - hit);
            for (name, part, whole) in [
                ("accuracy", hit + rejected, no + yes),
                ("precision", hit, said),
                ("recall", hit, yes),
                ("specificity", rejected, no),
            ] {
                found.push((format!("{name}@{threshold:?}.content"), share(part, whole)));
            }
        }
        found
    }

    fn write(&self, logit: Floats, _: &Written) -> Result<Vec<ArrayRef>> {
        let chances = logit.values.iter().map(|logit| 1.0 / (1.0 + (-logit).exp()));
        let values = logit.values.iter().map(|&logit| Some(logit >= 0.0));
        Ok(vec![Arc::new(BooleanArray::from_iter(values)), Arc::new(Float32Array::from_iter_values(chances))])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The weights of the loss move no chance: a model that knows only how often true is right learns to say that share.
    #[test]
    fn the_loss_is_least_where_the_logit_is_that_of_the_share_of_true() {
        use crate::nn::ops::floats;
        use crate::tensors::Layers;
        use burn::tensor::Device;
        let device = Device::flex().autodiff();
        for (no, yes) in [(90, 10), (50, 50), (3, 97)] {
            let mut layers = Layers::default();
            let field = Field {
                learned: Learned { counts: [no, yes] },
                thresholds: vec![0.5],
                direction: layers.vector("direction", 1, Init::Constant(1.0)),
                value: layers.linear("value", 1, 1),
            };
            let flag = floats([vec![0.0; no as usize], vec![1.0; yes as usize]].concat(), 1, &device);
            let share = floats(vec![(yes as f32 / no as f32).ln()], 1, &device).require_grad();
            let logit = share.clone().expand([100, 1]);
            let grads = Head::loss(&field, Truth { flag }, logit).backward();
            let slope = share.grad(&grads).unwrap().into_scalar::<f32>();
            assert!(slope.abs() < 1e-6, "{yes} of 100 are true, and the loss still falls by {slope}");
        }
    }

    #[test]
    fn zeros_and_ones_are_flags_and_other_numbers_are_faults() {
        let array: ArrayRef = Arc::new(arrow::array::Int64Array::from(vec![0, 1, 2]));
        let encoded = mark(&Column::new("/b", &[array]), -1.0, 1.0).unwrap();
        assert_eq!((encoded.cells, encoded.others), (Some(vec![0, 1]), vec![2]));
        assert!(encoded.faults[0].1.contains("0 or 1"));
    }
}
