//! Labels admitted while training: what a batch needs before it runs, once its fields with a
//! vocabulary have admitted its labels. A profile admits the labels of the data it measures, so
//! training admits only those it did not read.
//!
//! Between two batches, [`admit`] grows tables and heads to the room the vocabularies made, keeping trained rows and
//! Adam's moments.

use anyhow::{Result, ensure};
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::sync::Arc;

use crate::data::encode::{Batch, BatchEncoder};
use crate::data::load::{self, Draw, SampleSize, Source, threads};
use crate::model::network::Network;
use crate::model::{Model, Ready};
use crate::nn::adam::Adam;
use crate::nn::weights::{self, Spec, Values, Weights};
use crate::schema::rules::Split;

/// The same network on an encoder of its own, whose vocabularies hold what this one's do now. Training
/// admits labels into its own encoder, so that a predictor made before, or one made of the weights so
/// far, keeps the vocabulary its weights were trained with.
pub fn freeze(network: &Network) -> Result<Arc<Network>> {
    let frozen = Network::new(snapshot(&network.encoder)?)?;
    let same = frozen.specs.iter().zip(&network.specs).all(|(own, other)| own.shape == other.shape);
    ensure!(same && frozen.specs.len() == network.specs.len(), "a network on the same vocabularies came out different");
    Ok(Arc::new(frozen))
}

/// An encoder of its own whose vocabularies and shared tables hold what `encoder`'s do now, with a profile that says
/// so, as a model saves it.
pub(crate) fn snapshot(encoder: &BatchEncoder) -> Result<Arc<BatchEncoder>> {
    Ok(Arc::new(BatchEncoder::on(encoder.schema.clone(), Arc::new(encoder.learned()), encoder.shared())?))
}

/// Grow values for `network` from those of `before`, where its vocabularies made room: new rows start
/// as their layers say, drawn from `seed`.
pub fn regrow(before: &[Spec], values: &Values, network: &Network, seed: u64) -> Result<Values> {
    let mut rng = StdRng::seed_from_u64(seed);
    weights::regrow(before, values, &network.specs, |part, _| Ok(part.start(&mut rng)))
}

/// Rows encoded at a time by [`Model::encode`]. Admitting batch after batch numbers labels and makes
/// room as admitting them all at once does.
const ROWS: usize = 1024;

impl Model {
    /// Encode a source in its order, for what that leaves behind: for training, every Category, Set and Group admits
    /// the labels it has not seen and counts them all, and the network grows to the room they made, new rows starting
    /// as their layers say, drawn from `seed`. A model that has measured no data profiles the source instead, which
    /// admits and counts every label it holds. Other splits only look labels up, so the model is left as it was, and
    /// encoding only shows whether the data can be read.
    ///
    /// # Errors
    /// If the model has seen no data yet and the split is not training, or the source cannot be read
    /// or encoded.
    pub fn encode(&mut self, source: &Source, train: bool, seed: u64) -> Result<()> {
        if train && self.ready.is_none() {
            let profile = self.profile(source, SampleSize::All, seed)?;
            return self.adopt(profile, seed);
        }
        let ready = self.ready()?;
        let network = freeze(&ready.network)?;
        let draw = Draw { batch_size: ROWS, shuffle: 0, seed, keep: 1.0, most: None };
        if !train {
            let mut epoch = load::epoch(&network.encoder, source, &draw, threads(), Split::Validate, 0)?;
            return epoch.try_for_each(|batch| batch.map(drop));
        }
        let mut grew = false;
        for batch in load::epoch(&network.encoder, source, &draw, threads(), Split::Train, 0)? {
            grew |= network.encoder.admit(std::slice::from_mut(&mut batch?))?;
        }
        let grown = Arc::new(Network::new(snapshot(&network.encoder)?)?);
        let values =
            if grew { regrow(&ready.network.specs, &ready.values, &grown, seed)? } else { ready.values.clone() };
        self.ready = Some(Ready { network: grown, values });
        Ok(())
    }
}

/// Admit the labels of a training step's batches and number them. Where a vocabulary made room, grow the network, its
/// weights and Adam's memory, new rows starting as their layers say from draws that `seed` decides. Steps must come in
/// the order they train.
pub fn admit(
    network: &mut Arc<Network>,
    weights: &mut Weights,
    adam: &mut Adam,
    batches: &mut [Batch],
    seed: u64,
) -> Result<()> {
    if network.encoder.admit(batches)? {
        let grown = Network::new(network.encoder.clone())?;
        let values = regrow(&network.specs, &weights.values()?, &grown, seed)?;
        adam.regrow(&network.specs, &grown.specs)?;
        *weights = Weights::new(&values, &weights.device);
        *network = Arc::new(grown);
    }
    Ok(())
}
