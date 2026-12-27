//! Enums: one label from a declared, fixed list.
//!
//! It reads and predicts like a category, but its labels are declared, in order, and a value that is not declared is a
//! mistake.

use anyhow::Result;
use arrow::array::Array;
use arrow::datatypes::DataType as Arrow;
use serde::{Deserialize, Serialize};

use super::category::{self, Field};
use super::contract::{FieldBuilder, Fingerprint, Kind};
use super::helpers::drift::{self, Drift};
use super::helpers::labels::{Declared, labelled};
use super::{Column, Skipped, Vocabulary};
use crate::settings::{JsonSchema, Validate};

/// One of a declared list of labels.
pub struct Enum;

/// One of a declared list of labels. Predicts a ``value``, one of them, and its ``probability``.
///
/// Give the labels in order, ``rf.Enum("low", "high")``, or as ``values=``. A value is found as Python's
/// ``==`` finds it, so ``1`` is not ``"1"``, and one that is not declared is refused.
#[derive(Clone, Deserialize, JsonSchema, Validate)]
#[serde(deny_unknown_fields)]
#[garde(allow_unvalidated)]
#[schemars(extend("positional" = "values"))]
pub struct Settings {
    /// The labels, in order.
    values: Declared,
    /// Share of labels read as unknown while training, to learn what an unknown one means.
    #[serde(default = "rarely")]
    #[garde(range(min = 0.0, max = 1.0))]
    unknown: f64,
    /// Also predict this many of the likeliest labels, as ``top``.
    #[serde(default)]
    top: usize,
}

fn rarely() -> f64 {
    0.01
}

impl Kind for Enum {
    type Settings = Settings;
    type Learned = Learned;
    type Field = Field;

    const WANTS: &'static str = "booleans, integers, floats, text or bytes";

    fn accepts(column: &Arrow) -> bool {
        labelled(column)
    }

    fn arrow(settings: &Settings) -> Arrow {
        settings.values.array().data_type().clone()
    }

    fn learn(settings: &Settings, learned: &mut Learned, column: &Column) -> Result<Skipped> {
        let read = settings.values.places(column)?;
        learned.counts.resize(settings.values.len(), 0);
        read.content.iter().for_each(|&place| learned.counts[place as usize] += 1);
        Ok(Skipped::from(&read))
    }

    fn bind(settings: Settings, _: Learned, builder: &mut FieldBuilder) -> Result<Field> {
        let Settings { values, unknown, top } = settings;
        let label = builder.layers.table("label", values.len(), builder.width);
        let logits = builder.head.layers.linear("label", builder.width, values.len());
        Ok(Field::new(Vocabulary::declared(values), true, category::Settings { unknown, top }, label, logits, builder))
    }
}

/// How often a profile read each declared label.
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Learned {
    counts: Vec<u64>,
}

impl Fingerprint for Learned {
    fn merge(&mut self, other: Self) {
        drift::add(&mut self.counts, &other.counts);
    }

    fn drift(&self, current: &Self) -> Option<Drift> {
        drift::counts(&self.counts, &current.counts)
    }
}
