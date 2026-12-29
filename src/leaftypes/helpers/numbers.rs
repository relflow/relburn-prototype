//! A number read at many scales at once, and predicted on a logarithmic scale or the original one: everything of
//! Number, Duration and Ordinal but how each reads its cells as numbers and writes numbers as its values, which it says
//! as a [`Numeric`].

use anyhow::Result;
use arrow::array::{ArrayRef, Float32Array, Float64Array};
use arrow::datatypes::{DataType as Arrow, Field as ArrowField};
use burn::tensor::Tensor;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::sync::Arc;

use super::classes;
use super::digest::Digest;
use super::drift::{self, Drift};
use super::errors;
use super::hurdle::{Hurdle, Side};
use super::moments::Moments;
use super::objective::Objective;
use crate::leaftypes::{
    Cells, Classes, Column, Encoded, Field, FieldBuilder, Fingerprint, Floats, Head, LinearLayer, Maybe, OnHost,
    Skipped, Sums, Wides, Written,
};
use crate::nn::ops;

/// A float64 tells every integer below this from the next.
pub const EXACT: f64 = (1u64 << 53) as f64;

/// Frequencies a number is read at: `2^-8 pi` up to `2^4 pi`, doubling.
const OCTAVES: usize = 13;
/// Largest standardized value. Beyond it the fastest wave would lose its phase in float32.
const BOUND: f64 = 1e4 / (16.0 * PI);
/// Deviations from the mean a prediction may reach while it is scored.
const REACH: f64 = 6.0;
/// Largest logarithm written, safely within float64.
const LIMIT: f64 = 80.0;
/// Fewest values a side holds for a z of its mean. The spread of a handful of skewed values is often far too small, as
/// they miss the tail, and the z then far too large: a batch of 5 lognormal values that did not move passes 5 about 7
/// times in 100 against a large reference, and one of 10 about 3.4 times.
const FEWEST: u64 = 30;

/// `sign(x) ln(1 + |x|)`: near-linear around zero and logarithmic in the tails.
fn compress(value: f64) -> f64 {
    value.abs().ln_1p().copysign(value)
}

/// The inverse of [`compress`].
fn expand(value: f64) -> f64 {
    value.abs().exp_m1().copysign(value)
}

/// What sets one type of numbers apart from the others.
pub trait Numeric: Send + Sync + 'static {
    /// The number that every cell holds.
    fn read(&self, column: &Column) -> Result<Encoded<Vec<f64>>>;

    /// The type a prediction's `value` is written in.
    fn kind(&self) -> Arrow {
        Arrow::Float64
    }

    /// Predicted numbers as values of that type, given what a profile learned of the field.
    fn write(&self, answers: &PredictedNumbers, _stats: &NumberStats) -> Result<ArrayRef> {
        Ok(Arc::new(Float64Array::from(answers.numbers.clone())))
    }
}

/// What a profile learns of a field of numbers: how the values and their logarithms spread, as their moments, which
/// standardize them, and a digest of the values, their fingerprint.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct NumberStats {
    raw: Moments,
    log: Moments,
    digest: Digest,
}

impl NumberStats {
    /// Add the numbers of one more column, but for the values of a `hurdle`, which are a state of their own.
    pub fn learn(&mut self, numeric: &impl Numeric, hurdle: Option<&Hurdle>, column: &Column) -> Result<Skipped> {
        let read = numeric.read(column)?;
        let mut skipped = Skipped::from(&read);
        let mut values = read.content;
        if let Some(hurdle) = hurdle {
            let all = values.len();
            values.retain(|&value| !hurdle.holds(value));
            skipped.hurdled = (all - values.len()) as u64;
        }
        self.add(values);
        Ok(skipped)
    }

    /// Fold in some numbers.
    fn add(&mut self, mut values: Vec<f64>) {
        values.retain(|value| value.is_finite());
        self.digest.update(&values);
        self.raw.learn(&values);
        values.iter_mut().for_each(|value| *value = compress(*value));
        self.log.learn(&values);
    }

    /// The smallest and the largest value a profile has seen, if it saw any.
    pub fn range(&self) -> Option<(f64, f64)> {
        self.digest.range()
    }

    /// How a prediction's scale spreads: the logarithms' when it is trained on them, else the values'.
    fn target(&self, objective: Objective) -> &Moments {
        if objective.logarithmic() { &self.log } else { &self.raw }
    }
}

impl Fingerprint for NumberStats {
    fn merge(&mut self, other: Self) {
        self.raw.merge(&other.raw);
        self.log.merge(&other.log);
        self.digest.merge(&other.digest);
    }

    /// How far the values moved, and how far their `mean` did, in standard deviations. Beside them come how far beyond
    /// chance their moments moved ([`beyond_chance`]).
    fn drift(&self, current: &Self) -> Option<Drift> {
        let mean = self.raw.standardize(current.raw.mean);
        let found = drift::numbers(&self.digest, &current.digest).map(|found| found.with("mean", mean));
        found.map(|found| beyond_chance(found, self, current))
    }
}

/// `found`, the drift of a field's numbers, with how far beyond chance their moments moved:
/// - `mean_z` and `log_mean_z`, Welch's z of how far the mean of the values moved, and that of their logarithms
///   ([`compress`]), below 0 where it fell;
/// - `log_sd_ratio`, the natural logarithm of how many times as widely the values spread.
///
/// Each takes sample variances. A z is left out where a side holds fewer than [`FEWEST`] values, where neither side's
/// values spread and their means differ, and where its error is too large for a float64; the ratio where a side holds
/// fewer than two values, or its values do not spread. A z takes rows or records (inside a list, records) to be
/// independent of each other, so where they come in clumps, such as many orders of one customer, it reads further
/// beyond chance than it is; heavy tails can overstate it too.
fn beyond_chance(found: Drift, reference: &NumberStats, current: &NumberStats) -> Drift {
    let enough = reference.raw.count.min(current.raw.count) >= FEWEST;
    let z = |reference, current| if enough { welch(reference, current) } else { None };
    let measures = [
        ("mean_z", z(&reference.raw, &current.raw)),
        ("log_mean_z", z(&reference.log, &current.log)),
        ("log_sd_ratio", spread(&reference.raw, &current.raw)),
    ];
    measures.into_iter().fold(found, |found, (name, value)| match value {
        Some(value) => found.with(name, value),
        None => found,
    })
}

/// The sample variance of some moments, if they hold two values or more and it is a number.
fn sample(moments: &Moments) -> Option<f64> {
    let count = moments.count as f64;
    (moments.count >= 2 && moments.var.is_finite()).then(|| moments.var * count / (count - 1.0))
}

/// Welch's z of how far the mean of `current` moved from that of `reference`. Where neither spreads it is 0 if the means
/// are the same, and None if they are not. It is None too where its error is too large for a float64, as any move
/// would then read as none.
fn welch(reference: &Moments, current: &Moments) -> Option<f64> {
    let (own, theirs) = (sample(reference)?, sample(current)?);
    let gap = current.mean - reference.mean;
    let error = (own / reference.count as f64 + theirs / current.count as f64).sqrt();
    if !error.is_finite() {
        return None;
    }
    if error > 0.0 { finite(gap / error) } else { (gap == 0.0).then_some(0.0) }
}

/// The natural logarithm of how many times as widely `current` spreads as `reference`, or None if either does not.
fn spread(reference: &Moments, current: &Moments) -> Option<f64> {
    let (own, theirs) = (sample(reference)?, sample(current)?);
    (own > 0.0 && theirs > 0.0).then(|| (theirs.sqrt() / own.sqrt()).ln()).and_then(finite)
}

/// A measure if it is finite, with −0.0 made +0.0, as adding +0.0 does.
fn finite(value: f64) -> Option<f64> {
    value.is_finite().then_some(value + 0.0)
}

/// A field of numbers, ready to read and to predict.
pub struct NumberField<N> {
    numeric: N,
    stats: NumberStats,
    objective: Objective,
    /// Places a value at every scale.
    waves: LinearLayer,
    /// Carries the standardized value and its logarithm into the waves.
    lanes: LinearLayer,
    /// Reads the predicted value.
    value: LinearLayer,
    /// The values it piles up at, and what tells how likely each of them is.
    hurdle: Option<(Hurdle, LinearLayer)>,
}

/// Predicted numbers, before a type writes them.
pub struct PredictedNumbers {
    /// In the values' own units.
    pub numbers: Vec<f64>,
    /// The side of its hurdle that each is decided to be on, and its chance to clear it.
    pub sides: Option<Vec<(Side, f32)>>,
}

crate::tensors! {
    /// Each value standardized, and its logarithm.
    pub struct Input { lanes: Floats }

    pub struct Truth {
        /// The true value on the scale of the predictions.
        scaled: Floats,
        /// The true value itself.
        value: Wides,
        /// The side of the hurdle it is on.
        side: Maybe<Classes>,
    }
}

impl<N: Numeric> NumberField<N> {
    /// Bind a field to what was learned of it. Its predictions train on `objective`, and tell the values of a `hurdle`
    /// apart from the rest.
    pub fn new(
        numeric: N,
        stats: NumberStats,
        builder: &mut FieldBuilder,
        objective: Objective,
        hurdle: Option<Hurdle>,
    ) -> Self {
        let (width, layers, head) = (builder.width, &mut builder.layers, &mut builder.head);
        let cleared = hurdle.is_some().then(|| ArrowField::new("cleared", Arrow::Float32, false));
        head.output = std::iter::once(ArrowField::new("value", numeric.kind(), true)).chain(cleared).collect();
        Self {
            numeric,
            stats,
            objective,
            waves: layers.linear("waves", 4 * OCTAVES, width - 2),
            lanes: layers.project("lanes", 2, width - 2),
            value: head.layers.linear("value", width, 1),
            hurdle: hurdle.map(|hurdle| {
                let sides = head.layers.linear("hurdle", width, hurdle.width());
                (hurdle, sides)
            }),
        }
    }

    /// Whether an answer is a median, which is a value of the hurdle where that is likely enough. A mean is a blend of
    /// the hurdle and the rest.
    fn decides(&self) -> bool {
        self.objective == Objective::Mae
    }

    /// The true values that can be scored, which leaves out infinite ones.
    fn scored(&self, encoded: Encoded<Vec<f64>>) -> Encoded<Truth<OnHost>> {
        let Encoded { content: values, cells, others, nulls, faults, labels } = encoded;
        let cells = cells.unwrap_or_else(|| (0..values.len() as u32).collect());
        let (cells, values): (Vec<u32>, Vec<f64>) =
            cells.into_iter().zip(values).filter(|(_, value)| value.is_finite()).unzip();
        let target = self.stats.target(self.objective);
        let log = self.objective.logarithmic();
        let scaled = values.iter().map(|&value| target.standardize(if log { compress(value) } else { value }) as f32);
        let side = |(hurdle, _): &(Hurdle, LinearLayer)| values.iter().map(|&value| hurdle.side(value)).collect();
        let truth = Truth {
            scaled: Floats::one(scaled.collect()),
            side: self.hurdle.as_ref().map(side).map(Classes),
            value: Wides::one(values),
        };
        Encoded { content: truth, cells: Some(cells), others, nulls, faults, labels }
    }

    /// An answer's two parts: the predicted value on its scale, and with a hurdle a score for each of its values and one
    /// for none of them.
    fn parts(&self, answer: Tensor<2>) -> (Tensor<2>, Option<Tensor<2>>) {
        if self.hurdle.is_none() {
            return (answer, None);
        }
        let [cells, width] = answer.dims();
        (answer.clone().slice([0..cells, 0..1]), Some(answer.slice([0..cells, 1..width])))
    }

    /// The objective's error in standard deviations of the prediction's scale, of the cells with a number to learn:
    /// with a hurdle, those that clear it. `mae` adds the absolute error on the original scale, in its standard
    /// deviations, which sharpens the bulk without moving the median it aims at.
    fn error(&self, truth: Truth, value: Tensor<2>, sides: Option<Tensor<2>>) -> Tensor<1> {
        let gap = value.clone() - truth.scaled;
        let hurdle = self.hurdle.as_ref().map(|(hurdle, _)| hurdle);
        let shares = hurdle.zip(truth.side).map(|(hurdle, side)| hurdle.shares(side));
        let mean = |errors: Tensor<2>| match &shares {
            Some(shares) => (errors.cast(shares.dtype()) * shares.clone()).sum(),
            None => errors.mean(),
        };
        match self.objective {
            Objective::Mse => return mean(gap.clone() * gap),
            // Half the square within one, and less a half beyond, with the gradient of each.
            Objective::Huber => {
                let size = gap.abs();
                let near = size.clone().clamp_max(1.0);
                return mean(near.clone() * near * 0.5 + (size.clone() - size.clamp_max(1.0)));
            }
            Objective::Mae => {}
        }
        let target = self.stats.target(self.objective);
        let wide = value.cast(truth.value.dtype()).clamp(-REACH, REACH) * target.scale() + target.mean;
        let expanded = wide.clone().sign().detach() * (wide.abs().exp() - 1.0);
        // Learned at a level, a number costs more on one side of the truth than on the other: twice the share of the
        // numbers that lie there.
        let tilt = hurdle.zip(sides).map(|(hurdle, scores)| {
            let level = hurdle.level(expanded.clone().detach(), scores.detach());
            level.clone().mask_where(gap.clone().greater_elem(0.0), -level + 1.0) * 2.0
        });
        let tilted = |errors: Tensor<2>| match &tilt {
            Some(tilt) => errors.cast(tilt.dtype()) * tilt.clone(),
            None => errors,
        };
        let near = mean(tilted(gap.abs()));
        let far = mean(tilted(((expanded - truth.value) / self.stats.raw.scale()).abs()));
        near.clone() + far.cast(near.dtype())
    }

    /// The predictions, back in the original units. With a hurdle a median is the value that it is decided to be at, if
    /// any, and a mean the blend of the hurdle and the rest.
    fn answers(&self, Floats { width, values }: Floats) -> PredictedNumbers {
        let target = self.stats.target(self.objective);
        let scores: Vec<f32> = values.chunks_exact(width).flat_map(|cell| &cell[1..]).copied().collect();
        let values = values.iter().step_by(width).map(|&value| target.mean + target.scale() * f64::from(value));
        let mut numbers: Vec<f64> = match self.objective.logarithmic() {
            true => values.map(|value| expand(value.clamp(-LIMIT, LIMIT))).collect(),
            false => values.collect(),
        };
        let Some((hurdle, _)) = &self.hurdle else {
            return PredictedNumbers { numbers, sides: None };
        };
        let sides = hurdle.read(&scores);
        if !self.decides() {
            return PredictedNumbers { numbers: hurdle.blended(&numbers, &scores), sides: Some(sides) };
        }
        for (number, (side, _)) in numbers.iter_mut().zip(&sides) {
            if let Side::At(value) = side {
                *number = *value;
            }
        }
        PredictedNumbers { numbers, sides: Some(sides) }
    }
}

impl<N: Numeric> Field for NumberField<N> {
    type Input = Input;

    fn encode(&self, column: &Column, _: Option<&mut dyn RngCore>) -> Result<Encoded<Input<OnHost>>> {
        let NumberStats { raw, log, .. } = &self.stats;
        let lanes = |values: Vec<f64>| {
            let lanes = values.iter().flat_map(|&value| {
                [raw.standardize(value), log.standardize(compress(value))].map(|lane| lane.clamp(-BOUND, BOUND) as f32)
            });
            Input { lanes: Floats { width: 2, values: lanes.collect() } }
        };
        Ok(self.numeric.read(column)?.map(lanes))
    }

    /// Waves place a value at every scale. Its last two channels carry the standardized value itself.
    fn embed(&self, cells: &Cells, Input { lanes }: Input) -> Result<Tensor<2>> {
        let waves = cells.linear(&self.waves, ops::waves(lanes.clone(), OCTAVES))?;
        let bent = ops::gelu(waves) + cells.linear(&self.lanes, lanes.clone())?;
        Ok(Tensor::cat(vec![bent, lanes], 1))
    }
}

impl<N: Numeric> Head for NumberField<N> {
    type Truth = Truth;

    fn truth(&self, column: &Column) -> Result<Encoded<Truth<OnHost>>> {
        Ok(self.scored(self.numeric.read(column)?))
    }

    fn decode(&self, cells: &Cells, pooled: Tensor<2>) -> Result<Tensor<2>> {
        let value = cells.linear(&self.value, pooled.clone())?;
        match &self.hurdle {
            Some((_, sides)) => Ok(Tensor::cat(vec![value, cells.linear(sides, pooled)?], 1)),
            None => Ok(value),
        }
    }

    /// The number's error, and with a hurdle how far the prediction is from knowing which side of it the number is on.
    fn loss(&self, truth: Truth, answer: Tensor<2>) -> Tensor<1> {
        let (value, scores) = self.parts(answer);
        let sides = scores.clone().zip(truth.side.clone());
        let error = self.error(truth, value, scores);
        match sides {
            Some((scores, sides)) => error + classes::cross_entropy(scores, sides),
            None => error,
        }
    }

    /// The errors of the numbers it writes, before a type rounds them, in the values' standard deviations, and with a
    /// hurdle how many are named the right side of it.
    fn tally(&self, truth: Truth, answer: Tensor<2>) -> Option<Tensor<1>> {
        let (target, (value, sides)) = (self.stats.target(self.objective), self.parts(answer));
        let value = value.cast(truth.value.dtype()) * target.scale() + target.mean;
        let value = match self.objective.logarithmic() {
            true => value.clone().sign() * (value.abs().clamp_max(LIMIT).exp() - 1.0),
            false => value,
        };
        let value = match self.hurdle.as_ref().zip(sides.clone()) {
            Some(((hurdle, _), scores)) if self.decides() => hurdle.decide(value, scores),
            Some(((hurdle, _), scores)) => hurdle.blend(value, scores),
            None => value,
        };
        let errors = errors::tally((value - truth.value) / self.stats.raw.scale());
        Some(match sides.zip(truth.side) {
            Some((scores, sides)) => Tensor::cat(vec![errors, classes::right(scores, sides)], 0),
            None => errors,
        })
    }

    /// Errors in the values' own units, and with a hurdle how often its side is named right.
    fn metrics(&self, sums: &Sums) -> Vec<(String, f64)> {
        let mut found = errors::metrics(sums, sums.cells, self.stats.raw.scale());
        found.extend(self.hurdle.iter().map(|_| ("accuracy.hurdle".into(), sums.at(2) / sums.cells)));
        found
    }

    /// The prediction, and with a hurdle its chance to clear it.
    fn write(&self, answer: Floats, _: &Written) -> Result<Vec<ArrayRef>> {
        let answers = self.answers(answer);
        let cleared = |sides: &Vec<(Side, f32)>| -> ArrayRef {
            Arc::new(Float32Array::from_iter_values(sides.iter().map(|(_, chance)| *chance)))
        };
        let value = self.numeric.write(&answers, &self.stats)?;
        Ok(std::iter::once(value).chain(answers.sides.as_ref().map(cleared)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::leaftypes::members::moved;
    use crate::leaftypes::number::Plain;
    use burn::tensor::Device;
    use serde_json::json;

    /// Fixed inputs to a Number's loss and relflow's loss of each, from its own `number.loss`.
    /// `tests/python/test_number.py` wrote them, and checks that relflow still gives them.
    const OBJECTIVES: &str = include_str!("../../../tests/fixtures/objectives.json");

    #[derive(Deserialize)]
    struct Case {
        objective: Objective,
        raw: Moments,
        log: Moments,
        outputs: Vec<f32>,
        truths: Vec<f64>,
        loss: f64,
    }

    /// What a profile learns of a column of these numbers, and what it learns nothing from.
    fn learned(values: Vec<f64>, hurdle: Option<Vec<f64>>) -> (NumberStats, Skipped) {
        let values: ArrayRef = Arc::new(Float64Array::from(values));
        let hurdle = hurdle.map(|values| Hurdle::new(values).unwrap());
        let mut stats = NumberStats::default();
        let skipped = stats.learn(&Plain, hurdle.as_ref(), &Column::new("/x", &[values])).unwrap();
        (stats, skipped)
    }

    /// A field of numbers that pile up at zero.
    fn field(stats: &NumberStats, objective: Objective) -> NumberField<Plain> {
        let hurdle = Hurdle::new(vec![0.0]).unwrap();
        NumberField::new(Plain, stats.clone(), &mut FieldBuilder::new(8), objective, Some(hurdle))
    }

    /// What a field's loss holds an answer to these numbers against, on the CPU.
    fn truth(field: &NumberField<Plain>, values: &[f64]) -> Truth {
        moved(field.scored(Encoded::new(values.to_vec())).content)
    }

    /// An answer to each cell: a number on its scale, and a score for each side of the hurdle.
    fn answer(numbers: &[f32], sides: &[f32]) -> Tensor<2> {
        let Floats { width, values } = on_host(numbers, sides);
        ops::floats(values, width, &Device::flex())
    }

    fn on_host(numbers: &[f32], sides: &[f32]) -> Floats {
        let each = sides.len() / numbers.len();
        let cell = |(at, &number): (usize, &f32)| [&[number], &sides[at * each..(at + 1) * each]].concat();
        Floats { width: 1 + each, values: numbers.iter().enumerate().flat_map(cell).collect() }
    }

    /// The values of a hurdle are counted apart, and the others spread as if there were no such values.
    #[test]
    fn the_values_of_a_hurdle_are_no_part_of_what_is_learned() {
        let values = vec![0.0, 3.0, 0.0, 1.0, 0.0, 0.0, 12.0, f64::NAN];
        let (beyond, skipped) = learned(values, Some(vec![0.0, 1.0]));
        let (plain, none) = learned(vec![3.0, 12.0, f64::NAN], None);
        assert_eq!((skipped.hurdled, none.hurdled, skipped.others), (5, 0, 1));
        assert_eq!(json!(beyond), json!(plain));
    }

    #[test]
    fn objectives_score_as_relflow_does() {
        #[derive(Deserialize)]
        struct Fixture {
            cases: Vec<Case>,
        }
        let Fixture { cases } = serde_json::from_str(OBJECTIVES).unwrap();
        let mut differ = Vec::new();
        for Case { objective, raw, log, outputs, truths, loss } in &cases {
            let stats = NumberStats { raw: *raw, log: *log, ..NumberStats::default() };
            let field = NumberField::new(Plain, stats, &mut FieldBuilder::new(8), *objective, None);
            let ours = f64::from(field.loss(truth(&field, truths), answer(outputs, &[])).into_scalar::<f32>());
            if (ours - loss).abs() > 2e-6 * loss.abs() {
                differ.push(format!("{objective:?}: relflow {loss}, ours {ours}"));
            }
        }
        assert_eq!(cases.len(), 12);
        assert!(differ.is_empty(), "{} of {} losses differ: {differ:?}", differ.len(), cases.len());
    }

    /// Three cells of a field with a hurdle at zero: likelier than not a zero, as likely as not one, and beyond it.
    #[test]
    fn a_median_is_the_hurdle_where_that_is_as_likely_as_not_and_a_mean_never() {
        let (stats, _) = learned(vec![0.0, 0.0, 2.0, 8.0], None);
        let truths = [0.0, 3.0, 5.0];
        let (numbers, scores) = ([0.3f32, 0.6, 0.9], [1.0f32, 0.0, 0.5, 0.5, -1.0, 1.0]);
        for (objective, decides) in [(Objective::Mae, true), (Objective::Mse, false), (Objective::Huber, false)] {
            let field = field(&stats, objective);
            let PredictedNumbers { numbers: written, sides } = field.answers(on_host(&numbers, &scores));
            let sides: Vec<Side> = sides.unwrap().into_iter().map(|(side, _)| side).collect();
            assert_eq!(sides, [Side::At(0.0), Side::At(0.0), Side::Clear]);
            assert_eq!([written[0] == 0.0, written[1] == 0.0, written[2] == 0.0], [decides, decides, false]);
            // What a pass measures is the error of what is written, and how often the likelier side is right.
            let tally = field.tally(truth(&field, &truths), answer(&numbers, &scores)).unwrap();
            let tally = tally.into_data().try_to_vec::<f32>().unwrap().into_iter().map(f64::from).collect();
            let found = field.metrics(&Sums { valued: 3.0, cells: 3.0, loss: 0.0, tally });
            let mae = written.iter().zip(&truths).map(|(one, other)| (one - other).abs()).sum::<f64>() / 3.0;
            assert_eq!(found[0].0, "mae.content");
            assert!((found[0].1 - mae).abs() < 1e-5 * mae, "{objective:?}: {} {mae}", found[0].1);
            assert_eq!(found[2].0, "accuracy.hurdle");
            let known = field.loss(truth(&field, &truths), answer(&numbers, &scores)).into_scalar::<f32>();
            let (value, sides) = field.parts(answer(&numbers, &scores));
            let error = field.error(truth(&field, &truths), value, sides).into_scalar::<f32>();
            // Its own share is the cross-entropy of a zero, and of two that clear it.
            let share = ((1.0 + (-1.0f32).exp()).ln() + 2f32.ln() + (1.0 + (-2.0f32).exp()).ln()) / 3.0;
            assert!((known - error - share).abs() < 1e-5, "{known} {error} {share}");
        }
    }

    /// Amounts from 1 to 90 beside 30 zeros, all of which look alike to a network that knows how many are zeros. What
    /// it learns to answer is the median of all 120, though it learns from the amounts alone, or their mean.
    #[test]
    fn what_a_number_with_a_hurdle_learns_answers_for_the_whole() {
        let truths: Vec<f64> = (0..120).map(|cell| f64::from((cell - 29).max(0))).collect();
        let (middle, mean) = (30.5, truths.iter().sum::<f64>() / 120.0);
        let (stats, _) = learned(truths.clone(), Some(vec![0.0]));
        for (objective, best) in [(Objective::Mae, middle), (Objective::Mse, mean)] {
            let field = field(&stats, objective);
            let target = field.stats.target(objective);
            let scores = [0.25f32.ln(), 0.75f32.ln()];
            let tried = (4..=360).map(|quarter| {
                let number = f64::from(quarter) / 4.0;
                let number = if objective.logarithmic() { compress(number) } else { number };
                let number = target.standardize(number) as f32;
                let loss = field.loss(truth(&field, &truths), answer(&[number; 120], &scores.repeat(120)));
                (loss.into_scalar::<f32>(), field.answers(on_host(&[number], &scores)).numbers[0])
            });
            let (_, answer) = tried.min_by(|one, other| one.0.total_cmp(&other.0)).unwrap();
            assert!((answer - best).abs() <= 0.5, "{objective:?} answers {answer} for {best}");
        }
    }

    #[test]
    fn expand_inverts_compress() {
        for value in [-1e9, -3.5, 0.0, 1e-9, 12.0, 4e11] {
            assert!((expand(compress(value)) - value).abs() <= value.abs() * 1e-12);
        }
    }

    #[test]
    fn nan_is_set_aside_and_infinity_cannot_be_an_answer() {
        let array: ArrayRef = Arc::new(Float64Array::from(vec![1.0, f64::NAN, f64::INFINITY, 3.0]));
        let sources = [array];
        let column = Column::new("/x", &sources);
        let field =
            NumberField::new(Plain, NumberStats::default(), &mut FieldBuilder::new(8), Objective::default(), None);
        let encoded = field.encode(&column, None).unwrap();
        assert_eq!((encoded.others, encoded.cells), (vec![1], Some(vec![0, 2, 3])));
        assert_eq!(encoded.content.lanes.values.len(), 6);
        let truth = field.truth(&column).unwrap();
        assert_eq!((truth.others, truth.cells), (vec![1], Some(vec![0, 3])));
    }

    /// How far the numbers of `current` moved from those of `reference`, as a profile learns each.
    fn drifted(reference: &[f64], current: &[f64]) -> Drift {
        learned(reference.to_vec(), None).0.drift(&learned(current.to_vec(), None).0).unwrap()
    }

    /// The measures of how far beyond chance the moments moved.
    const BEYOND: [&str; 3] = ["mean_z", "log_mean_z", "log_sd_ratio"];

    /// Check some of a drift's measures, and its score by the name `score`, each to a millionth.
    fn measures(drift: &Drift, expected: &[(&str, f64)]) {
        for &(name, value) in expected {
            let found = if name == "score" { Some(drift.score) } else { drift.measures.get(name).copied() };
            assert!(found.is_some_and(|found| (found - value).abs() < 1e-6), "{name}: expected {value}, got {found:?}");
        }
    }

    /// Welch's z of the means of the numbers and of their logarithms, however few there are: `mean_z` and `log_mean_z`
    /// without the [`FEWEST`] they take.
    fn zs(reference: &[f64], current: &[f64]) -> [Option<f64>; 2] {
        let [reference, current] = [reference, current].map(|values| learned(values.to_vec(), None).0);
        [welch(&reference.raw, &current.raw), welch(&reference.log, &current.log)]
    }

    /// Check both of [`zs`], each to a millionth.
    fn both(found: [Option<f64>; 2], expected: [f64; 2]) {
        let near = |(found, value): (&Option<f64>, f64)| found.is_some_and(|found| (found - value).abs() < 1e-6);
        assert!(found.iter().zip(expected).all(near), "expected {expected:?}, got {found:?}");
    }

    /// Check that these measures are left out.
    fn absent(drift: &Drift, names: &[&str]) {
        for name in names {
            assert!(!drift.measures.contains_key(*name), "{name} is {:?}", drift.measures.get(*name));
        }
    }

    #[test]
    fn numbers_shifted_by_one_have_a_z_of_their_means_and_the_same_spread() {
        let (reference, current) = ([0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0]);
        both(zs(&reference, &current), [1.0954451150103321, 1.1182072600987112]);
        let found = drifted(&reference, &current);
        measures(&found, &[("ks", 0.375), ("mean", 0.894427), ("score", 0.0)]);
        let spread = found.measures.get("log_sd_ratio").copied();
        assert!(spread.is_some_and(|spread| spread == 0.0 && spread.is_sign_positive()), "log_sd_ratio is {spread:?}");
    }

    #[test]
    fn a_constant_reference_has_no_spread_to_compare_but_its_means_still_have_a_z() {
        let (reference, current) = ([5.0; 4], [5.0, 5.0, 5.0, 6.0]);
        both(zs(&reference, &current), [1.0, 1.0]);
        let found = drifted(&reference, &current);
        measures(&found, &[("ks", 0.375)]);
        absent(&found, &["log_sd_ratio"]);
        // A standard deviation of 0 is kept above it, so that the mean moves by billions of them.
        assert!((found.measures["mean"] / (0.25 / 6e-12) - 1.0).abs() < 1e-9, "{found:?}");
    }

    #[test]
    fn numbers_twice_as_far_apart_spread_twice_as_wide() {
        let (reference, current) = ([0.0, 1.0, 2.0, 3.0], [0.0, 2.0, 4.0, 6.0]);
        both(zs(&reference, &current), [1.0392304845413263, 0.7086563369015146]);
        measures(&drifted(&reference, &current), &[("log_sd_ratio", std::f64::consts::LN_2)]);
    }

    #[test]
    fn two_different_constants_have_neither_a_z_nor_a_spread() {
        assert_eq!(zs(&[5.0; 4], &[6.0; 4]), [None, None]);
        let found = drifted(&[5.0; 4], &[6.0; 4]);
        measures(&found, &[("ks", 1.0)]);
        absent(&found, &BEYOND);
    }

    #[test]
    fn numbers_that_do_not_move_measure_a_positive_zero() {
        let still = [0.0, 1.0, 2.0, 3.0];
        let [mean, log] = zs(&still, &still);
        let spread = drifted(&still, &still).measures.get("log_sd_ratio").copied();
        for (name, value) in BEYOND.into_iter().zip([mean, log, spread]) {
            assert!(value.is_some_and(|value| value == 0.0 && value.is_sign_positive()), "{name} is {value:?}");
        }
    }

    #[test]
    fn many_numbers_moved_by_a_hundredth_of_their_range_are_beyond_chance() {
        let reference: Vec<f64> = (0..10_000).map(f64::from).collect();
        let current: Vec<f64> = reference.iter().map(|value| value + 100.0).collect();
        let found = drifted(&reference, &current);
        measures(&found, &[("mean_z", 2.44936727748086), ("log_mean_z", 4.181577364890134)]);
        let spread = found.measures.get("log_sd_ratio").copied();
        assert!(spread.is_some_and(|spread| spread == 0.0 && spread.is_sign_positive()), "log_sd_ratio is {spread:?}");
    }

    #[test]
    fn one_number_a_side_has_no_spread_to_tell_chance_by() {
        assert_eq!(zs(&[3.0], &[4.0]), [None, None]);
        let found = drifted(&[3.0], &[4.0]);
        absent(&found, &BEYOND);
        assert!(found.measures.contains_key("ks") && found.measures.contains_key("mean"), "{found:?}");
    }

    #[test]
    fn a_z_takes_thirty_values_on_each_side_and_a_ratio_of_spreads_does_not() {
        let many: Vec<f64> = (0..1000).map(f64::from).collect();
        let (short, enough) = (&many[..29], &many[..30]);
        for (reference, current) in [(&many[..], short), (short, &many[..])] {
            let found = drifted(reference, current);
            absent(&found, &["mean_z", "log_mean_z"]);
            assert!(found.measures.contains_key("log_sd_ratio"), "{found:?}");
        }
        for (reference, current) in [(&many[..], enough), (enough, &many[..])] {
            let found = drifted(reference, current);
            assert!(BEYOND.iter().all(|name| found.measures.contains_key(*name)), "{found:?}");
        }
    }

    #[test]
    fn a_spread_too_wide_for_a_float64_leaves_the_z_of_the_means_out() {
        let current = learned(vec![1.0, 2.0, 3.0, 4.0], None).0;
        // Squares of numbers near 1e200 pass what a float64 holds, so their variance is no number.
        let near = learned(vec![9.0e199, 9.5e199, 9.9e199], None).0;
        // Halves merge into a variance that a float64 holds, but neither their sample variance nor its error does.
        let mut halves = learned(vec![-6.5e153; 50], None).0;
        halves.merge(learned(vec![6.5e153; 50], None).0);
        for reference in [near, halves] {
            assert_eq!(welch(&reference.raw, &current.raw), None);
            // Their logarithms spread as far as any.
            assert!(welch(&reference.log, &current.log).is_some());
            let found = reference.drift(&current).unwrap();
            assert!(found.measures.values().all(|value| value.is_finite()), "{found:?}");
        }
    }

    #[test]
    fn profiles_of_halves_merge_into_the_moment_measures_of_the_whole() {
        let values: Vec<f64> = (0..1000).map(|at| ((at * 7919) % 1013) as f64 / 7.0 + 50.0).collect();
        let reference: Vec<f64> = (0..800).map(|at| ((at * 104_729) % 997) as f64 / 9.0 + 40.0).collect();
        let reference = learned(reference, None).0;
        let beyond = |current: &NumberStats| {
            let found = reference.drift(current).unwrap();
            BEYOND.map(|name| found.measures.get(name).copied())
        };
        let whole = beyond(&learned(values.clone(), None).0);
        assert!(whole.iter().all(|value| value.is_some_and(|value| value.abs() > 0.01)), "{whole:?}");
        let (first, second) = values.split_at(400);
        for (one, other) in [(first, second), (second, first)] {
            let mut merged = learned(one.to_vec(), None).0;
            merged.merge(learned(other.to_vec(), None).0);
            for (merged, whole) in beyond(&merged).iter().zip(&whole) {
                let (merged, whole) = (merged.unwrap(), whole.unwrap());
                assert!((merged - whole).abs() <= 1e-9 * whole.abs(), "merged {merged}, whole {whole}");
            }
        }
    }
}
