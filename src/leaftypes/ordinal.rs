//! Ordinals: ranks, given as integers or as labels declared in order, read and predicted as numbers.
//!
//! An integer is its own rank, and a declared label's rank is its place. Ranks are numbers to the network, so the gap
//! between them counts. A predicted rank is rounded to the nearest, ties to even, and clamped: to the declared labels,
//! or to the ±2^53 a float64 counts exactly.

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{ArrayRef, Int64Array, UInt32Array};
use arrow::compute::take;
use arrow::datatypes::DataType as Arrow;
use serde::Deserialize;
use serde_json::Value;
use std::sync::Arc;

use super::contract::{FieldBuilder, Kind};
use super::helpers::hurdle::{Hurdle, Side};
use super::helpers::labels::{Declared, Label, labelled};
use super::helpers::numbers::{EXACT, NumberField, NumberStats, Numeric, PredictedNumbers};
use super::helpers::objective::Objective;
use super::{Cell, Column, Encoded, Skipped};
use crate::settings::{JsonSchema, OneOrMany, Validate};

/// Ranks, which are numbers whose gaps count.
pub struct Ordinal;

/// Ranks, whose gaps count: integers, or labels declared in order. Predicts a ``value``, the nearest
/// rank, ties to even, or its label, and with a ``hurdle`` the chance that it is ``cleared``.
///
/// Without ``values``, a column holds integer ranks within ±2**53. With
/// ``values=("low", "mid", "high")``, a label's rank is its place.
#[derive(Clone, Deserialize, JsonSchema, Validate)]
#[serde(deny_unknown_fields)]
#[garde(allow_unvalidated)]
pub struct Settings {
    /// Labels in rank order.
    #[serde(default)]
    values: Option<Declared>,
    /// The error a predicted rank is trained on, before it is rounded. ``mae`` is absolute error on a
    /// signed log scale, with the absolute error in ranks beside it. ``mse`` and ``huber`` are squared
    /// and Huber's error in ranks.
    #[serde(default)]
    objective: Objective,
    /// A rank that many cells hold, or its label, or several of them: ``hurdle=0`` for the events a user attends,
    /// which is mostly none. The prediction then also says how likely the rank is to be ``cleared`` of them all.
    /// Under ``mae`` its ``value`` is one of them where that is at least as likely as not, and another rank
    /// elsewhere; ``mse`` and ``huber`` predict means, which lie between. A profile counts such cells as a state of
    /// their own, ``hurdle``. The others alone scale the rank and teach it, and it answers for them all.
    #[serde(default)]
    #[schemars(with = "Option<OneOrMany<Label>>")]
    hurdle: Option<OneOrMany<Value>>,
}

impl Kind for Ordinal {
    type Settings = Settings;
    type Learned = NumberStats;
    type Field = NumberField<Ranks>;

    const WANTS: &'static str = "integer ranks, or labels declared in values";

    fn accepts(column: &Arrow) -> bool {
        labelled(column)
    }

    fn arrow(settings: &Settings) -> Arrow {
        Ranks::new(settings).map_or(Arrow::Int64, |ranks| ranks.kind())
    }

    fn check(settings: &Settings) -> Result<()> {
        Ranks::new(settings).map(drop)
    }

    fn learn(settings: &Settings, learned: &mut NumberStats, column: &Column) -> Result<Skipped> {
        let ranks = Ranks::new(settings)?;
        learned.learn(&ranks, ranks.hurdle.as_ref(), column)
    }

    fn bind(settings: Settings, learned: NumberStats, builder: &mut FieldBuilder) -> Result<NumberField<Ranks>> {
        let ranks = Ranks::new(&settings)?;
        let hurdle = ranks.hurdle.clone();
        Ok(NumberField::new(ranks, learned, builder, settings.objective, hurdle))
    }
}

/// What ranks are: integers, or the places of declared labels.
pub struct Ranks {
    labels: Option<Declared>,
    /// The ranks they pile up at.
    hurdle: Option<Hurdle>,
    objective: Objective,
}

impl Ranks {
    fn new(Settings { values, objective, hurdle }: &Settings) -> Result<Self> {
        let ranks = |hurdle: &OneOrMany<Value>| {
            let ranks = hurdle.iter().map(|value| Self::rank(values.as_ref(), value));
            Hurdle::new(ranks.collect::<Result<_>>()?)
        };
        let hurdle = hurdle.as_ref().map(ranks).transpose()?;
        Ok(Self { labels: values.clone(), hurdle, objective: *objective })
    }

    /// The rank a hurdle names: the place of a declared label, or an integer.
    fn rank(labels: Option<&Declared>, value: &Value) -> Result<f64> {
        if let Some(labels) = labels {
            return Ok(labels.place(value).context("hurdle must name declared values")? as f64);
        }
        let rank = value.as_i64().map(|rank| rank as f64).filter(|rank| rank.abs() < EXACT);
        rank.with_context(|| {
            format!("hurdle must name ranks, integers within 2**53, got {value}. Declare ordered values for labels")
        })
    }

    /// The rank nearest to a predicted number, ties to even. A number that is decided to be clear of the hurdle is no
    /// rank of it, but the nearest other that the profile has seen.
    fn nearest(&self, number: f64, clear: bool, seen: Option<(f64, f64)>) -> i64 {
        let (lowest, highest) = match &self.labels {
            Some(labels) => (0.0, labels.len() as f64 - 1.0),
            None => (-EXACT, EXACT),
        };
        let rank = number.clamp(lowest, highest).round_ties_even();
        // A mean decides nothing.
        let decides = clear && self.objective == Objective::Mae;
        let hurdle = self.hurdle.as_ref().map(Hurdle::values).filter(|ranks| decides && ranks.contains(&rank));
        let other = hurdle.and_then(|ranks| {
            let (lowest, highest) = seen?;
            let reach = ranks.len() as i32;
            let near = (-reach..=reach).map(|step| rank + f64::from(step));
            let others = near.filter(|rank| (lowest..=highest).contains(rank) && !ranks.contains(rank));
            others.min_by(|one, other| (one - number).abs().total_cmp(&(other - number).abs()))
        });
        other.unwrap_or(rank) as i64
    }
}

impl Numeric for Ranks {
    /// The rank of every cell. Integers beyond ±2^53, and labels that are not declared, are mistakes.
    fn read(&self, column: &Column) -> Result<Encoded<Vec<f64>>> {
        if let Some(labels) = &self.labels {
            return Ok(labels.places(column)?.map(|places| places.into_iter().map(|place| place as f64).collect()));
        }
        let kind = column.kind(0);
        ensure!(
            kind.is_integer() || kind.is_null(),
            "expects integer ranks, got {kind}. Declare ordered values for labels, or use Number for continuous values"
        );
        let rank = |&rank: &f64| match rank.abs() < EXACT {
            true => Cell::Known(rank),
            false => {
                Cell::Mistake("holds a rank outside [-2**53, 2**53]. Rescale ranks, or declare ordered values".into())
            }
        };
        Ok(Encoded::sort(column.numbers(0)?.values().iter().map(rank)))
    }

    fn kind(&self) -> Arrow {
        self.labels.as_ref().map_or(Arrow::Int64, |labels| labels.array().data_type().clone())
    }

    /// The rank of each predicted number, or its label.
    fn write(&self, PredictedNumbers { numbers, sides }: &PredictedNumbers, stats: &NumberStats) -> Result<ArrayRef> {
        if numbers.iter().any(|number| !number.is_finite()) {
            bail!("predicted a rank that is not finite. Inspect the weights and the stability of training");
        }
        let clear = |cell: usize| sides.as_ref().is_some_and(|sides| sides[cell].0 == Side::Clear);
        let seen = stats.range();
        let ranks = numbers.iter().enumerate().map(|(cell, &number)| self.nearest(number, clear(cell), seen));
        Ok(match &self.labels {
            Some(labels) => take(&labels.array(), &UInt32Array::from_iter_values(ranks.map(|rank| rank as u32)), None)?,
            None => Arc::new(Int64Array::from_iter_values(ranks)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ranks(options: Value) -> Result<Ranks> {
        Ranks::new(&crate::settings::parse(options.as_object().unwrap()).unwrap())
    }

    #[test]
    fn what_clears_a_hurdle_is_the_nearest_other_rank_that_a_profile_has_seen() {
        let clear = |options: Value, seen: Option<(f64, f64)>, numbers: &[f64]| -> Vec<i64> {
            let ranks = ranks(options).unwrap();
            numbers.iter().map(|&number| ranks.nearest(number, true, seen)).collect()
        };
        let seen = Some((1.0, 4.0));
        assert_eq!(clear(json!({"hurdle": 0}), seen, &[-0.4, 0.2, 0.6, 2.4, 4.6, 9.0]), [1, 1, 1, 2, 5, 9]);
        let counts = ranks(json!({"hurdle": 0})).unwrap();
        assert_eq!([counts.nearest(0.2, false, seen), counts.nearest(2.5, false, seen)], [0, 2]);
        assert_eq!(clear(json!({"hurdle": [0, 1]}), Some((-3.0, 4.0)), &[-0.4, 0.2, 0.9, 3.0]), [-1, -1, 2, 3]);
        let labels = json!({"values": ["none", "some", "many"], "hurdle": "none"});
        assert_eq!(clear(labels, Some((1.0, 2.0)), &[0.1, 1.7, 5.0]), [1, 2, 2]);
        // Where there is no other, it stays, and so does a mean, which decides nothing.
        assert_eq!(clear(json!({"hurdle": 0}), None, &[0.3]), [0]);
        assert_eq!(clear(json!({"hurdle": 0, "objective": "mse"}), seen, &[0.3]), [0]);
    }

    #[test]
    fn a_hurdle_names_ranks_or_their_labels() {
        let hurdle = |options: Value| {
            ranks(options).map(|ranks| ranks.hurdle.unwrap().values().to_vec()).map_err(|error| format!("{error:#}"))
        };
        assert_eq!(hurdle(json!({"hurdle": [3, -1]})).unwrap(), [3.0, -1.0]);
        assert_eq!(hurdle(json!({"values": ["low", "mid", "high"], "hurdle": ["high", "low"]})).unwrap(), [2.0, 0.0]);
        assert_eq!(hurdle(json!({"values": [30, 10, 20], "hurdle": 10})).unwrap(), [1.0]);
        for (options, said) in [
            (json!({"hurdle": 0.5}), "must name ranks"),
            (json!({"hurdle": "low"}), "must name ranks"),
            (json!({"hurdle": 1u64 << 60}), "must name ranks"),
            (json!({"hurdle": []}), "must name a value"),
            (json!({"hurdle": [1, 1]}), "each value once"),
            (json!({"values": ["low", "high"], "hurdle": "none"}), "none of the declared values: low, high"),
            (json!({"values": [1, 2], "hurdle": "1"}), "none of the declared values: 1, 2"),
        ] {
            let error = hurdle(options).unwrap_err();
            assert!(error.contains(said), "{error}");
        }
    }
}
