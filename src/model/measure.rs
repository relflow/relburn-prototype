//! What a pass over held-out data measures: its loss, and every objective's metrics by name.
//!
//! Metrics count every record and every cell of the pass alike, whatever batch they came in: a head tallies each batch on
//! the device ([`Head::tally`](crate::leaftypes::Head::tally)), the pass adds the tallies up, and the head makes metrics
//! of the sums ([`Head::metrics`](crate::leaftypes::Head::metrics)). Only a branch's contrast, which has no count of its
//! own, is a mean over batches.

use anyhow::{Context, Result, ensure};
use burn::tensor::Tensor;
use indexmap::{IndexMap, IndexSet};
use serde::Serialize;
use std::time::Instant;

use crate::data::load::{self, Draw, Source};
use crate::leaftypes::{AnyHead, Sums};
use crate::model::fit::Fit;
use crate::model::network::{Loss, Marks, Network, Scored};
use crate::nn::read;
use crate::nn::weights::Weights;
use crate::schema::rules::Split;

/// Batches that add up on the device between two reads. float32 counts every integer up to 2^24, and a pass may be
/// of any length.
const SPELL: usize = 64;

/// Numbers that batches add up: on the device, and every [`SPELL`] batches on the host, in float64.
#[derive(Default)]
struct Total {
    held: Option<Tensor<1>>,
    batches: usize,
    sums: Vec<f64>,
}

impl Total {
    fn add(&mut self, batch: Tensor<1>) -> Result<()> {
        self.held = Some(match self.held.take() {
            Some(held) => held + batch,
            None => batch,
        });
        self.batches += 1;
        if self.batches == SPELL {
            self.read()?;
        }
        Ok(())
    }

    /// The sums so far, none before the first batch.
    fn read(&mut self) -> Result<&[f64]> {
        self.batches = 0;
        if let Some(held) = self.held.take() {
            let more = read::values(held)?;
            self.sums.resize(more.len(), 0.0);
            self.sums.iter_mut().zip(more).for_each(|(sum, more)| *sum += f64::from(more));
        }
        Ok(&self.sums)
    }
}

/// Mean loss over rows.
#[derive(Default)]
pub(crate) struct Meter {
    total: Total,
    pub rows: usize,
    /// Loss summed before a run resumed.
    before: f64,
}

impl Meter {
    /// Go on from a run that had summed this loss over this many rows.
    pub fn from(before: f64, rows: usize) -> Self {
        Self { before, rows, ..Self::default() }
    }

    pub fn add(&mut self, loss: Tensor<1>, rows: usize) -> Result<()> {
        self.rows += rows;
        self.total.add(loss * rows as f32)
    }

    pub fn sum(&mut self) -> Result<f64> {
        Ok(self.before + self.total.read()?.iter().sum::<f64>())
    }

    /// NaN over no rows.
    pub fn mean(&mut self) -> Result<f64> {
        Ok(self.sum()? / self.rows as f64)
    }
}

/// What a pass has measured of one objective so far.
#[derive(Default)]
struct MeasuredObjective {
    /// Records asked about, those that hold a value, and those of them that were scored. Of a contrast, its batches.
    asked: usize,
    valued: usize,
    cells: usize,
    /// The state loss of every record and how many states were named right. For a contrast, its losses.
    states: Total,
    /// The content loss of every cell, and what the head tallied.
    contents: Total,
}

impl MeasuredObjective {
    fn add(&mut self, Scored { losses, marks }: Scored) -> Result<()> {
        let mut losses = losses.into_iter().map(|(_, loss)| loss);
        let state = losses.next().context("an objective was scored without a loss")?;
        let Some(Marks { accuracy, asked, valued, cells, tally }) = marks else {
            self.asked += 1;
            return self.states.add(state);
        };
        (self.asked, self.valued, self.cells) = (self.asked + asked, self.valued + valued, self.cells + cells);
        self.states.add(Tensor::cat(vec![state, accuracy], 0) * asked as f32)?;
        let Some(content) = losses.next() else { return Ok(()) };
        self.contents.add(Tensor::cat([content * cells as f32].into_iter().chain(tally).collect(), 0))
    }

    /// Every metric by its key, such as `loss.state`. A contrast has no `head`, and its loss is all there is of it. A
    /// metric of the type's own takes the place of the core's.
    fn metrics(mut self, head: Option<&dyn AnyHead>) -> Result<IndexMap<String, f64>> {
        let keys = if head.is_some() { ["loss.state", "accuracy.state"] } else { ["loss", ""] };
        let mean = |sum: &f64| sum / self.asked as f64;
        let mut found: IndexMap<String, f64> =
            keys.into_iter().map(String::from).zip(self.states.read()?.iter().map(mean)).collect();
        let Some(head) = head else { return Ok(found) };
        let mut sums = Sums { valued: self.valued as f64, cells: self.cells as f64, ..Sums::default() };
        if let [loss, tally @ ..] = self.contents.read()? {
            (sums.loss, sums.tally) = (*loss, tally.to_vec());
            found.insert("loss.content".into(), loss / sums.cells);
        }
        found.extend(head.metrics(&sums));
        Ok(found)
    }
}

/// What fixed weights score on a source.
#[derive(Clone, Debug, Serialize)]
pub struct Evaluation {
    /// Rows read, and the batches they came in.
    pub rows: usize,
    pub batches: usize,
    /// Time the whole pass took.
    pub seconds: f64,
    /// Mean loss over rows. NaN where tasks asked nothing of any.
    pub loss: f64,
    /// Every objective's metrics by name, such as `.churn/validate.auc.content`, in the order of
    /// [`Schema::objectives`]. One that no batch asked for has no losses, and its type's metrics count nothing.
    ///
    /// [`Schema::objectives`]: crate::schema::Schema::objectives
    pub metrics: Vec<(String, f64)>,
}

/// A metric's name, made of an address, a pass and a key.
pub(crate) fn name(address: &str, split: Split, key: &str) -> String {
    format!("{}/{}.{key}", address.replace('/', "."), split.name())
}

/// The head of an objective that is a target, whose leaf it names, and none for a contrast.
fn head(network: &Network, leaf: Option<usize>) -> Result<Option<&dyn AnyHead>> {
    leaf.map(|leaf| network.encoder.codecs[leaf].head().context("a target has no head")).transpose()
}

/// The names a pass may report its metrics by, whatever it reads.
pub(crate) fn names(network: &Network, split: Split) -> Result<IndexSet<String>> {
    let mut found = IndexSet::new();
    for (address, leaf) in network.encoder.schema.objectives() {
        let Some(head) = head(network, leaf)? else {
            found.insert(name(address, split, "loss"));
            continue;
        };
        found.extend(["loss.state", "accuracy.state", "loss.content"].map(|key| name(address, split, key)));
        found.extend(head.metrics(&Sums::default()).iter().map(|(key, _)| name(address, split, key)));
    }
    Ok(found)
}

/// Score fixed weights on what `fit.split.validate` takes of a source, in its own order. Tasks hide and choose records
/// as they do in `split`, from `fit.seed`.
pub fn evaluate(network: &Network, weights: &Weights, source: &Source, fit: &Fit, split: Split) -> Result<Evaluation> {
    let found = pass(network, weights, source, fit, split);
    found.map_err(|error| read::doing(error, || format!("scoring {} rows at once: lower batch_size", fit.batch_size)))
}

fn pass(network: &Network, weights: &Weights, source: &Source, fit: &Fit, split: Split) -> Result<Evaluation> {
    let start = Instant::now();
    let take = fit.sample.validate;
    let draw = Draw { batch_size: fit.batch_size, shuffle: 0, seed: fit.seed, keep: take.keep(), most: take.most() };
    let (mut meter, mut rows, mut batches) = (Meter::default(), 0, 0);
    let schema = &network.encoder.schema;
    let mut objectives: Vec<MeasuredObjective> = schema.objectives().map(|_| MeasuredObjective::default()).collect();
    for batch in load::epoch(&network.encoder, source, &draw, fit.workers, split, 0)? {
        let batch = batch?;
        let count = batch.rows;
        let Loss { total, each } = network.measure(weights, batch)?;
        // A batch that asks nothing of any objective has no loss.
        if each.iter().any(Option::is_some) {
            meter.add(total, count)?;
        }
        for (measured, scored) in objectives.iter_mut().zip(each) {
            scored.map(|scored| measured.add(scored)).transpose()?;
        }
        (rows, batches) = (rows + count, batches + 1);
        read::flush(&weights.device)?;
    }
    ensure!(rows > 0, "the source to {} has no rows. Check its location and its preprocessors", split.name());
    let loss = meter.mean()?;
    let mut metrics = Vec::new();
    for ((address, leaf), measured) in schema.objectives().zip(objectives) {
        let own = measured.metrics(head(network, leaf)?)?;
        metrics.extend(own.into_iter().map(|(key, value)| (name(address, split, &key), value)));
    }
    Ok(Evaluation { rows, batches, seconds: start.elapsed().as_secs_f64(), loss, metrics })
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    #[test]
    fn a_total_of_many_batches_counts_every_one() {
        let device = Device::flex();
        let mut total = Total::default();
        assert!(total.read().unwrap().is_empty());
        // Past 2^24 float32 loses a count of one.
        total.add(Tensor::from_floats([16_777_216.0, 0.5], &device)).unwrap();
        total.read().unwrap();
        for _ in 0..3 * SPELL + 5 {
            total.add(Tensor::from_floats([1.0, 0.5], &device)).unwrap();
        }
        let added = (3 * SPELL + 5) as f64;
        assert_eq!(total.read().unwrap(), [16_777_216.0 + added, 0.5 + added / 2.0]);
    }

    #[test]
    fn a_meter_weighs_losses_by_rows_and_goes_on_from_a_resumed_run() {
        let device = Device::flex();
        let mut meter = Meter::from(6.0, 3);
        meter.add(Tensor::from_floats([4.0], &device), 1).unwrap();
        assert_eq!((meter.sum().unwrap(), meter.mean().unwrap()), (10.0, 2.5));
        assert!(Meter::default().mean().unwrap().is_nan());
    }

    #[test]
    fn names_are_relflows() {
        assert_eq!(name("/orders/late", Split::Validate, "loss.state"), ".orders.late/validate.loss.state");
        assert_eq!(name("/y", Split::Test, "accuracy@0.5.content"), ".y/test.accuracy@0.5.content");
    }
}
