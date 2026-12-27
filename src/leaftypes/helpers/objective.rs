//! The error a predicted number is trained on, as an option a field declares. Number, Duration
//! and Ordinal take it.

use serde::{Deserialize, Serialize};

use crate::settings::JsonSchema;

/// The error a prediction is trained on: absolute, squared, or Huber's, which is squared within one
/// and absolute beyond. Number, Duration and Ordinal take it.
///
/// A type's settings may hold one, given as `"mae"`, `"mse"` or `"huber"`. A
/// [`NumberField`](crate::leaftypes::helpers::numbers::NumberField) trains on one.
#[derive(Clone, Copy, Default, Deserialize, Serialize, PartialEq, Debug, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Objective {
    /// Absolute error, which aims at a median.
    #[default]
    Mae,
    /// Squared error, which aims at a mean.
    Mse,
    /// Huber's error: half the square within one, and less a half beyond.
    Huber,
}

impl Objective {
    /// Whether a prediction is trained on the signed log scale, as `mae` is.
    pub fn logarithmic(self) -> bool {
        self == Objective::Mae
    }
}
