//! What a node asks for besides being read: the inputs it hides, the lists it drops, and the tasks a model learns
//! besides its targets.
//!
//! Any node declares these. A leaf, a branch or the model can hide some of its inputs while training (`hide=`), drop
//! whole fields or lists while training (`ablate=`), and ask the model to reconstruct some of its values
//! (`task=rf.reconstruct(...)`). A branch's declarations reach every leaf beneath it; a task leaves alone the direct
//! children it names in `ignore`, and by itself what it could not ask for: targets, which are answers already, and
//! fields of a type that cannot be predicted, such as text. [`rules`](super::rules) compiles them.

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use strum::IntoStaticStr;

use crate::query::{Path, Query};
use crate::settings::{self, Invalid, JsonSchema, OneOrMany, Validate, above_zero, below_one, names, needs, readable};

/// One selector of `hide=`: a share of records chosen at random, or a query of a Boolean that marks them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged, expecting = "invalid type: expected a share of records or the path of a Boolean")]
pub enum Hide {
    Rate(f64),
    Query(String),
}

/// A learning task declared on a leaf, a branch or the model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, IntoStaticStr)]
#[serde(tag = "kind", rename_all = "lowercase")]
#[strum(serialize_all = "lowercase")]
pub enum Task {
    Reconstruct(Reconstruct),
    Forecast(Forecast),
    Contrast(Contrast),
}

/// Ask the model to recover chosen input values from the rest: a task that needs no answers beside the data.
///
/// Give it as ``task=`` to a field, a branch or the model. With no selector every value is chosen.
/// A Boolean column (``query``) marks values to choose, and ``rate`` draws a share of them again in
/// every batch. Chosen values read as masked, or with ``ablate=True`` leave the encoder entirely, and
/// the model learns to say what they were. Validation and tests draw the same values in every epoch.
/// Predictions answer only tasks that do not draw at random, at the values their query marks, and
/// say so in an ``inferred`` flag.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema, Validate)]
#[serde(default, deny_unknown_fields)]
#[garde(allow_unvalidated)]
pub struct Reconstruct {
    /// Share of records to choose, drawn again for every batch. ``1.0`` chooses all of them, and
    /// ``0.0`` turns the task off.
    #[garde(range(min = 0.0, max = 1.0))]
    pub rate: Option<f64>,
    /// The path of a Boolean in the declaring record that marks the records to choose. ``.`` enters
    /// a struct.
    #[garde(inner(custom(readable(Query::local))))]
    pub query: Option<String>,
    /// On a branch: choose runs of this many neighbouring records rather than single ones. Needs
    /// ``rate``.
    #[garde(range(min = 1), custom(needs(self.rate.is_some(), "a rate, to draw runs by")))]
    pub span: Option<usize>,
    /// On a branch or the model: direct children to leave alone.
    #[garde(custom(names))]
    pub ignore: OneOrMany<String>,
    /// Take the chosen values out of the encoder instead of reading them as masked.
    pub ablate: bool,
    /// On a branch or the model: in every batch, choose this many of the leaves beneath it at
    /// random, and reconstruct only those.
    #[garde(range(min = 1))]
    pub fields: Option<usize>,
}

/// Ask the model to tell the last ``horizon`` records of a list from those before them:
///
/// ```python
/// class Day(rf.Branch):
///     sold = rf.Number
///     price = rf.Number
///     weekday = rf.Enum(*range(7))
///
/// days = Day.series(length=90, task=rf.forecast(horizon=7, targets="sold", known="weekday"))
/// ```
///
/// Give it as ``task=`` to a branch with a ``length`` and ``overflow="tail"`` or ``"random"``, whose records come in
/// their order, the oldest first. Training, validation and tests read ``length + horizon`` records of a list. In the
/// last ``horizon`` of them, but never in all of a shorter list, every field is hidden except those ``known`` ahead,
/// and the ``targets`` are asked for.
///
/// A prediction tells the records at the end of each list whose targets are all null, ``horizon`` of them at most, from
/// up to ``length`` records before them. Give those records with what is known of them, a calendar or a plan; the
/// targets may be left out of the data altogether. Each answer says in ``inferred`` whether it was asked for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema, Validate)]
#[serde(deny_unknown_fields)]
pub struct Forecast {
    /// How many records to tell.
    #[garde(range(min = 1))]
    pub horizon: usize,
    /// The branch's own fields to tell, by name.
    #[garde(length(min = 1), custom(names))]
    pub targets: OneOrMany<String>,
    /// Its fields that stay to be read in the records it tells. Each needs a value there.
    #[serde(default)]
    #[garde(custom(names), custom(apart(&self.targets)))]
    pub known: OneOrMany<String>,
}

/// Ask the model to tell the records of a branch's lists apart: a task that needs no answers, for lists that have
/// few or none:
///
/// ```python
/// visits = Visit.series(length=200, task=rf.contrast())
/// ```
///
/// In every batch it learns from, the branch cuts two overlapping windows out of each list and reads each by itself.
/// What it makes of a record in one window should be nearer to what it makes of the same record in the other than to
/// other records of the list, and than to the other lists of the batch. It compares the windows again with every two
/// neighbours pooled into one, and so on, so that it learns to tell long stretches apart as well as single records.
///
/// Give it as ``task=`` to a branch, whose records are then read as one token each (``fieldwise=False``). The branch
/// reads its lists whole for everything else, and predictions cut no windows. Lists are compared with those trained
/// at once on the same device: where ``fit`` splits its batches to fit the card's memory, with fewer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema, Validate)]
#[serde(default, deny_unknown_fields)]
pub struct Contrast {
    /// Records in a window. Two windows of the most records a list can hold, 128 each at most, if left out. A
    /// shorter list is read whole in both.
    #[garde(range(min = 1))]
    pub width: Option<usize>,
    /// The least share of a window that the other one overlaps.
    #[garde(custom(above_zero), custom(below_one))]
    pub overlap: f64,
    /// The chance that a window hides a record, drawn for each window by itself, so that the same record cannot
    /// be found by what it holds alone.
    #[garde(range(min = 0.0), custom(below_one))]
    pub mask: f64,
}

impl Default for Contrast {
    fn default() -> Self {
        Self { width: None, overlap: 0.5, mask: 0.5 }
    }
}

/// Two windows as wide as fit in `records` with this `overlap`, 128 at most.
pub fn fitting(records: Option<usize>, overlap: f64) -> usize {
    records.map_or(128, |records| ((records as f64 / (2.0 - overlap)).floor() as usize).clamp(1, 128))
}

impl Task {
    /// Its name in a declaration, and that of the function in Python that makes one.
    pub fn kind(&self) -> &'static str {
        self.into()
    }

    /// Check the task on its own, before it has a place.
    pub fn check(&self) -> Result<()> {
        let checked = match self {
            Self::Reconstruct(task) => settings::check(task),
            Self::Forecast(task) => settings::check(task),
            Self::Contrast(task) => settings::check(task),
        };
        checked.map_err(|why| anyhow!("{}: {why}", self.kind()))
    }
}

/// Refuse a forecast's `known` fields that are among its `targets`.
fn apart(targets: &[String]) -> impl FnOnce(&[String], &()) -> garde::Result {
    |known, _| match known.iter().find(|name| targets.contains(name)) {
        Some(name) => {
            Err(Invalid::new(format!("names '{name}', which is in targets: what is asked for cannot be read")))
        }
        None => Ok(()),
    }
}

/// Refuse selectors that choose everything, or that are no path of a Boolean.
fn selectors(hide: &[Hide], _: &()) -> garde::Result {
    hide.iter().try_for_each(|hide| match hide {
        Hide::Rate(rate) if (0.0..1.0).contains(rate) => Ok(()),
        Hide::Rate(rate) => Err(Invalid::new(format!("must be at least 0 and below 1, got {rate}"))),
        Hide::Query(query) => readable(Query::local)(query, &()),
    })
}

/// What a node hides, asks to reconstruct, drops and writes out, beside what it is.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, Validate)]
#[serde(default, deny_unknown_fields)]
#[garde(allow_unvalidated)]
pub struct Policy {
    /// Inputs to hide while training: shares of records, or Boolean columns that mark them.
    #[garde(custom(selectors))]
    pub hide: OneOrMany<Hide>,
    /// On a leaf: the chance that a record goes without it while training. On a branch: the chance
    /// that a parent record goes without its whole list.
    #[garde(range(min = 0.0, max = 1.0))]
    pub ablate: f64,
    /// What to learn of the values beneath, besides any targets.
    pub task: Vec<Task>,
    /// Write this node's learned representation beside the predictions.
    pub embed: bool,
}

impl Policy {
    /// The forecast it declares, if any. A branch has at most one.
    pub fn forecast(&self) -> Option<&Forecast> {
        self.task.iter().find_map(|task| match task {
            Task::Forecast(task) => Some(task),
            _ => None,
        })
    }

    /// The contrast it declares, if any. A branch has at most one.
    pub fn contrast(&self) -> Option<&Contrast> {
        self.task.iter().find_map(|task| match task {
            Task::Contrast(task) => Some(task),
            _ => None,
        })
    }

    /// Settle how wide the windows of a contrast are where it leaves that out, for lists of up to `records`.
    pub(crate) fn settle(&mut self, records: Option<usize>) {
        for task in &mut self.task {
            if let Task::Contrast(task) = task {
                task.width.get_or_insert(fitting(records, task.overlap));
            }
        }
    }

    /// Whether the policy says nothing, so that declarations without one keep their old form.
    pub fn is_plain(&self) -> bool {
        *self == Policy::default()
    }
}

/// Where the declaring record holds the Boolean a rule reads. `what` names the setting that says so.
pub(super) fn selector(query: &str, what: &str) -> Result<Path> {
    Query::local(query).with_context(|| format!("{what} takes the path of a Boolean in the declaring record"))
}
