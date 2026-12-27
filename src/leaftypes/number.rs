//! Numbers: read at many scales at once, and predicted on a logarithmic scale or the original one.

use anyhow::Result;
use arrow::datatypes::DataType as Arrow;
use serde::Deserialize;

use super::contract::{FieldBuilder, Kind};
use super::helpers::hurdle::Hurdle;
use super::helpers::numbers::{EXACT, NumberField, NumberStats, Numeric};
use super::helpers::objective::Objective;
use super::{Cell, Column, Encoded, Skipped};
use crate::settings::{JsonSchema, OneOrMany, Validate};

/// Integers, floats and decimals.
pub struct Number;

/// Integers, floats and decimals. Predicts a ``value``, and with a ``hurdle`` the chance that it is ``cleared``.
#[derive(Clone, Debug, Deserialize, JsonSchema, Validate)]
#[serde(deny_unknown_fields)]
#[garde(allow_unvalidated)]
pub struct Settings {
    /// The error a predicted number is trained on. ``mae`` is absolute error on a signed log scale,
    /// with the absolute error in the original units beside it, and predicts a median. ``mse`` and
    /// ``huber`` are squared and Huber's error in the original units, and ``mse`` predicts a mean.
    #[serde(default)]
    objective: Objective,
    /// A value that many cells hold exactly, or several of them: ``hurdle=0`` for a refund, which most orders have
    /// none of, or ``hurdle=(0, 1)`` for a share of none or of all. The prediction then also says how likely the
    /// number is to be ``cleared`` of them all. Under ``mae`` its ``value`` is one of them where that is at least as
    /// likely as not; ``mse`` and ``huber`` predict means, which lie between. A profile counts such cells as a state of
    /// their own, ``hurdle``. The others alone scale the number and teach it, and it answers for them all.
    #[serde(default)]
    hurdle: Option<OneOrMany<f64>>,
}

impl Settings {
    fn hurdle(&self) -> Result<Option<Hurdle>> {
        self.hurdle.as_ref().map(|values| Hurdle::new(values.to_vec())).transpose()
    }
}

impl Kind for Number {
    type Settings = Settings;
    type Learned = NumberStats;
    type Field = NumberField<Plain>;

    const WANTS: &'static str = "a numeric column";

    fn accepts(column: &Arrow) -> bool {
        column.is_numeric() || column.is_null()
    }

    fn arrow(_: &Settings) -> Arrow {
        Arrow::Float64
    }

    fn check(settings: &Settings) -> Result<()> {
        settings.hurdle().map(drop)
    }

    fn learn(settings: &Settings, learned: &mut NumberStats, column: &Column) -> Result<Skipped> {
        learned.learn(&Plain, settings.hurdle()?.as_ref(), column)
    }

    fn bind(settings: Settings, learned: NumberStats, builder: &mut FieldBuilder) -> Result<NumberField<Plain>> {
        Ok(NumberField::new(Plain, learned, builder, settings.objective, settings.hurdle()?))
    }
}

/// Numbers as they are.
pub struct Plain;

impl Numeric for Plain {
    /// NaN means nothing, and an integer that a float64 cannot count is a mistake.
    fn read(&self, column: &Column) -> Result<Encoded<Vec<f64>>> {
        let whole = column.kind(0).is_integer();
        let cell = |&value: &f64| {
            match value {
            value if value.is_nan() => Cell::Other,
            value if whole && value.abs() >= EXACT => Cell::Mistake(
                "holds an integer beyond the 2^53 that a float64 counts exactly. If it is an identifier, declare it as \
                 a category"
                    .into(),
            ),
            value => Cell::Known(value),
        }
        };
        Ok(Encoded::sort(column.numbers(0)?.values().iter().map(cell)))
    }
}
