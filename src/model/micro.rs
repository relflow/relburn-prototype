//! How many rows a card trains at once, found before a fit.
//!
//! A batch's memory grows with what its rows hold, so the probe trains two steps on the heaviest batch among the
//! first [`SEEN`] rows of the fit's first epoch, as the fit will draw them, and reads how much of the card the
//! second step held. While that is more than [`ROOM`] of the card, or the card runs out, it halves the rows
//! trained at once, down to [`FEWEST`], and adds up as many batches a step as make the batch: the rows a step
//! learns from stay the same. A fit given `accumulate`, and a fit on the CPU, train the batch as given.
//!
//! A batch of the heaviest rows of the data would be the wrong probe. A batch holds only the records its rows have, so
//! that one is far heavier than any a fit draws: 4.3 times on rel-avito's user-clicks. There this probe trains the
//! whole batch of 512, in half of a 24 GB card, where by their slots the heaviest rows would fit only 128 at once, and
//! a pass at 128 takes a third longer.

use anyhow::Result;
use std::sync::Arc;

use crate::data::load::Source;
use crate::model::fit::Fit;
use crate::model::network::Network;
use crate::nn::read::OutOfMemory;
use crate::nn::weights::Values;

/// The share of the card two steps on the heaviest batch may take, as the adapter's `HEADROOM`: the rest is room
/// for what the probe did not see, such as a later epoch's heavier batch and the memory a card keeps for reuse
/// over an epoch.
pub const ROOM: f64 = 0.8;

/// The fewest rows a card trains at once, as the adapter's `MIN_BATCH`.
pub const FEWEST: usize = 8;

/// The rows of a fit's first epoch the probe reads for their heaviest batch, or one batch where that is more. A
/// batch's weight is a sum over its rows, which varies little from batch to batch, so the heaviest of these is
/// close to an epoch's heaviest: on user-clicks the heaviest batch of 512 came within 3% of 640,000 slots in
/// each of 8 epochs. And a fit on more data than this starts without reading it all first.
pub const SEEN: usize = 65_536;

/// What the probe found: the rows a card trains at once, and the batches it adds up before a step.
#[derive(Clone, Debug, PartialEq)]
pub struct MicroBatch {
    pub rows: usize,
    pub accumulate: usize,
    /// Each size tried, from the batch down: its rows, and the share of the card its second step held, or `None`
    /// where the card ran out.
    pub tried: Vec<(usize, Option<f64>)>,
}

/// `fit` with its batch and accumulate settled, and what the probe found if it ran: as given where `fit` gives
/// `accumulate`, the most rows of the batch that train within [`ROOM`] of a card where it does not, and the
/// whole batch elsewhere.
///
/// # Errors
/// If the probe's steps fail other than by running out of the card's memory, or run out even at [`FEWEST`] rows.
pub fn settle(network: &Arc<Network>, values: &Values, train: &Source, fit: &Fit) -> Result<(Fit, Option<MicroBatch>)> {
    let settled = |rows: usize, accumulate| Fit { batch_size: rows, accumulate: Some(accumulate), ..fit.clone() };
    if let Some(accumulate) = fit.accumulate {
        return Ok((settled(fit.batch_size, accumulate), None));
    }
    #[cfg(feature = "gpu")]
    if let Some(found) = card::probe(network, values, train, fit)? {
        return Ok((settled(found.rows, found.accumulate), Some(found)));
    }
    let _ = (network, values, train);
    Ok((settled(fit.batch_size, 1), None))
}

/// The rows trained at once when a step adds up `accumulate` batches to `batch` rows: the step then learns from at
/// least the batch, and from fewer than `accumulate` rows more.
pub fn split(batch: usize, accumulate: usize) -> usize {
    batch.div_ceil(accumulate)
}

/// Every count of rows the probe may try for `batch`, most first: the batch, then halves of it down to [`FEWEST`].
pub fn sizes(batch: usize) -> Vec<usize> {
    let halves = (1..usize::BITS).map(|half| split(batch, 1 << half)).take_while(|&rows| rows >= FEWEST);
    std::iter::once(batch).chain(halves).collect()
}

/// The first of the [`sizes`] of `batch` whose `steps` take at most [`ROOM`] of the card, and how many batches of so many
/// rows make a step. `steps` says what share of the card two steps at those rows held. The fewest rows are taken even
/// where they take more, since the card may still hold them.
///
/// # Errors
/// What `steps` failed with, but for the card running out of memory above the fewest rows.
pub fn descend(batch: usize, mut steps: impl FnMut(usize) -> Result<f64>) -> Result<MicroBatch> {
    let (sizes, mut tried) = (sizes(batch), Vec::new());
    for (halvings, &rows) in sizes.iter().enumerate() {
        let last = halvings + 1 == sizes.len();
        let share = match steps(rows) {
            Ok(share) => Some(share),
            Err(error) if !last && error.chain().any(|cause| cause.is::<OutOfMemory>()) => None,
            Err(error) => return Err(error),
        };
        tried.push((rows, share));
        if last || share.is_some_and(|share| share <= ROOM) {
            return Ok(MicroBatch { rows, accumulate: 1 << halvings, tried });
        }
    }
    unreachable!("a batch has a size")
}

#[cfg(feature = "gpu")]
mod card {
    use anyhow::{Context, Result};
    use arrow::array::RecordBatch;
    use std::sync::Arc;

    use super::{MicroBatch, SEEN, descend, sizes};
    use crate::connect::Memory;
    use crate::data::load::{self, Draw, Source};
    use crate::model::fit::{Checkpoint, Fit, SplitSamples};
    use crate::model::network::Network;
    use crate::model::train::{Begun, TrainingStep};
    use crate::nn::gpu;
    use crate::nn::stream::DeviceStream;
    use crate::nn::weights::Values;

    /// The probe, on a card: `None` where `fit.device` is none, or its runtime states no size, or there are no
    /// rows to train on.
    pub fn probe(network: &Arc<Network>, values: &Values, train: &Source, fit: &Fit) -> Result<Option<MicroBatch>> {
        if gpu::held(&fit.device).is_none() {
            return Ok(None);
        }
        // As the fit draws its first epoch, for the first rows of it.
        let take = fit.sample.train;
        let seen = SEEN.max(fit.batch_size);
        let most = Some(take.most().map_or(seen, |rows| rows.min(seen)));
        let draw = Draw { batch_size: fit.batch_size, shuffle: fit.shuffle, seed: fit.seed, keep: take.keep(), most };
        let sizes = sizes(fit.batch_size);
        let heaviest = load::heaviest(&network.encoder.schema, train, &draw, &sizes)?;
        let Some(heaviest) = heaviest.into_iter().collect::<Option<Vec<RecordBatch>>>() else {
            return Ok(None);
        };
        let mut heaviest = heaviest.iter();
        // Each try has a stream of its own, as the pages of one that computed more are too large for it: 1,300 rows took
        // 85% of a card after 2,600 had been tried, and 76% by themselves. The last one's is the next to be lent, so the
        // training goes on there, with pages of the right size.
        let mut stream: Option<DeviceStream> = None;
        let steps = |rows| {
            let batch = heaviest.next().context("a batch for each size")?;
            if let Some(larger) = stream.take() {
                larger.retire();
                gpu::recover(&fit.device)?;
            }
            stream.insert(DeviceStream::fresh()).run(|| steps(network, values, batch, rows, fit))
        };
        descend(fit.batch_size, steps).map(Some)
    }

    /// The share of the card the second of two steps on `batch`, the heaviest of `rows` rows, held. The first
    /// compiles and tunes what the second runs, and the memory it kept for reuse is given back before the second.
    fn steps(network: &Arc<Network>, values: &Values, batch: &RecordBatch, rows: usize, fit: &Fit) -> Result<f64> {
        gpu::release(&fit.device)?;
        let memory = Memory { schema: batch.schema(), batches: vec![batch.clone(), batch.clone()] };
        let probe = Fit {
            epochs: 1,
            steps: Some(2),
            batch_size: rows,
            accumulate: Some(1),
            shuffle: 0,
            replicas: Vec::new(),
            sample: SplitSamples::default(),
            checkpoint: Checkpoint::default(),
            ..fit.clone()
        };
        let device = fit.device.clone();
        let mut release = |step: &TrainingStep| {
            if step.step == 1 {
                gpu::release(&device)?;
            }
            Ok(true)
        };
        let begun = Begun { network: network.clone(), values: values.clone(), state: None, best: None, saver: None };
        begun.train(&Source::new(Arc::new(memory)), None, &probe, &mut release)?;
        Ok(gpu::held(&fit.device).map_or(0.0, |held| held.share()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::anyhow;

    #[test]
    fn halves_cover_the_batch() {
        assert_eq!(sizes(512), [512, 256, 128, 64, 32, 16, 8]);
        assert_eq!(sizes(500), [500, 250, 125, 63, 32, 16, 8]);
        // No half of fewer than the fewest rows, and a batch of fewer is tried whole.
        assert_eq!((sizes(20), sizes(15), sizes(3), sizes(1)), (vec![20, 10], vec![15, 8], vec![3], vec![1]));
        for (batch, accumulate) in [(500, 8), (37, 4), (9, 2), (1, 4)] {
            let rows = split(batch, accumulate);
            assert!(rows * accumulate >= batch && (rows - 1) * accumulate < batch, "{batch} {accumulate}");
        }
    }

    /// [`descend`] over steps that take these shares of the card at these rows, `None` where the card runs out.
    fn descended(batch: usize, shares: &[(usize, Option<f64>)]) -> Result<MicroBatch> {
        descend(batch, |rows| {
            let (_, share) = shares.iter().find(|(tried, _)| *tried == rows).expect("rows the test did not expect");
            share.ok_or_else(|| anyhow::Error::new(OutOfMemory::Full(Some(1 << 30))).context("training"))
        })
    }

    #[test]
    fn the_probe_halves_until_two_steps_fit_within_the_room() {
        let found = descended(512, &[(512, Some(0.41))]).unwrap();
        assert_eq!(found, MicroBatch { rows: 512, accumulate: 1, tried: vec![(512, Some(0.41))] });
        // Over the room, then out of memory, then within it.
        let tried = [(512, Some(0.93)), (256, None), (128, Some(0.62))];
        let found = descended(512, &tried).unwrap();
        assert_eq!(found, MicroBatch { rows: 128, accumulate: 4, tried: tried.to_vec() });
        // Exactly the room is within it.
        assert_eq!(descended(64, &[(64, Some(ROOM))]).unwrap().rows, 64);
    }

    #[test]
    fn the_probe_stops_at_the_fewest_rows() {
        // Never within the room: the fewest rows, which the card may still hold.
        let over: Vec<_> = [500, 250, 125, 63, 32, 16, 8].map(|rows| (rows, Some(0.9))).into();
        let found = descended(500, &over).unwrap();
        assert_eq!((found.rows, found.accumulate, found.tried), (8, 64, over));
        // A batch with no half of at least the fewest rows is tried whole.
        let found = descended(12, &[(12, Some(0.95))]).unwrap();
        assert_eq!((found.rows, found.accumulate), (12, 1));
        // Running out even at the fewest rows is the fit's error.
        let error = descended(16, &[(16, None), (8, None)]).unwrap_err();
        assert!(error.chain().any(|cause| cause.is::<OutOfMemory>()), "{error:#}");
    }

    #[test]
    fn the_probe_stops_at_any_other_failure() {
        let mut calls = 0;
        let error = descend(512, |_| {
            calls += 1;
            Err(anyhow!("the kernel failed"))
        });
        assert_eq!((error.unwrap_err().to_string(), calls), ("the kernel failed".to_string(), 1));
    }
}
