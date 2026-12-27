//! A model: a declaration, what was measured about its data, and its weights.

pub mod admit;
pub mod assign;
pub mod file;
pub mod fit;
pub mod jacobian;
pub mod measure;
pub mod micro;
pub mod mutate;
pub mod network;
pub mod predict;
pub mod step;
pub mod train;

use anyhow::{Context, Result, bail, ensure};
use arrow::array::RecordBatch;
use arrow::datatypes::SchemaRef;
use burn::tensor::Device;
use std::sync::Arc;

use crate::data::encode::{BatchEncoder, SharedLabels};
use crate::data::frame::Frame;
use crate::data::load::{self, SampleSize, Source};
use crate::data::mask::{self, DrawKey, Route};
use crate::data::profile::Profile;
use crate::leaftypes;
use crate::model::fit::{BEST, Fit, Keep};
use crate::model::measure::Evaluation;
use crate::model::mutate::KeptNodes;
use crate::model::network::Network;
use crate::model::predict::Predictor;
use crate::model::train::{Begun, Listener, Report, Trained};
use crate::nn::stream;
use crate::nn::weights::{self, Named, Values, Weights};
use crate::schema::rules::Split;
use crate::schema::{Declaration, Schema};

pub use assign::Overridden;
pub use file::Saver;

/// A model at any stage: declared, then measured, then trained.
pub struct Model {
    pub schema: Arc<Schema>,
    ready: Option<Ready>,
    /// What changes left behind: what was learned of nodes that the network does not read.
    kept: KeptNodes,
    /// What the model was before the Group override that lasts, if one does.
    overriding: Option<Ready>,
    /// The version of relflow that saved it, where it comes from a file.
    pub version: Option<String>,
}

/// Where one leaf's records went in a batch.
pub struct Routed {
    pub address: String,
    /// For each list on the way down to the leaf, root first: the most records one holds.
    pub lengths: Vec<usize>,
    /// For each record of the leaf's branch: its row, then its place in each list on the way down.
    pub coordinates: Vec<Vec<u32>>,
    pub route: Route,
}

/// What a model has once it has seen data.
#[derive(Clone)]
pub struct Ready {
    pub network: Arc<Network>,
    pub values: Values,
}

impl Ready {
    /// Columns of the source it was measured on, before any step. They say how to read plain rows.
    pub fn columns(&self) -> &SchemaRef {
        &self.network.encoder.profile.columns
    }
}

impl Model {
    pub fn new(declared: Declaration) -> Result<Self> {
        let predicts = |kind: &str| leaftypes::find(kind, "").map_or(true, |found| found.predicts());
        let mut schema = Schema::new(declared, &predicts)?;
        let types = crate::data::encode::bind(&schema)?;
        for (leaf, kind) in schema.leaves.iter_mut().zip(types) {
            leaf.previous = kind.previous(&leaf.options);
            let (what, address) = (&leaf.kind, &leaf.address);
            if leaf.previous {
                let why = "reads the record before each one in its list";
                ensure!(leaf.branch != 0, "{what} '{address}' {why}, so it must sit in a branch, not at the root");
                ensure!(
                    leaf.sources.len() == 1 && leaf.sources[0].up == 0,
                    "{what} '{address}' {why}, so it reads one column of its own records, without '../'"
                );
            }
        }
        mutate::check(&schema.declared)?;
        Ok(Self { schema: Arc::new(schema), ready: None, kept: KeptNodes::default(), overriding: None, version: None })
    }

    pub fn ready(&self) -> Result<&Ready> {
        self.ready.as_ref().context("the model has seen no data yet. Call fit, or profile, first")
    }

    pub fn is_ready(&self) -> bool {
        self.ready.is_some()
    }

    /// Refuse to train, save or rebuild the model while a Group override lasts, so that what it pinned for a while is
    /// never kept.
    fn steady(&self) -> Result<()> {
        ensure!(self.overriding.is_none(), Overridden::Save);
        Ok(())
    }

    /// Measure a source, reading as much of it as `take` says, in its order. The model does not change:
    /// [`adopt`](Model::adopt) the profile to bind the model to it. `seed` draws the rows a share reads.
    ///
    /// # Errors
    /// If the source cannot be read, or the model could not be bound to what was read: a profile is a dry
    /// run of the start of training.
    pub fn profile(&self, source: &Source, take: SampleSize, seed: u64) -> Result<Profile> {
        let profile = Arc::new(load::profile(&self.schema, source, take, seed)?);
        Network::new(Arc::new(BatchEncoder::new(self.schema.clone(), profile.clone())?))?;
        Ok(Arc::unwrap_or_clone(profile))
    }

    /// Bind the model to a profile of its fields, and start the weights over from `seed`.
    pub fn adopt(&mut self, profile: Profile, seed: u64) -> Result<()> {
        self.build(self.schema.clone(), profile, SharedLabels::new(), KeptNodes::default(), seed).map(drop)
    }

    /// The profile the model is bound to, with each vocabulary as training left it: what it saves.
    pub fn profiled(&self) -> Result<Profile> {
        Ok(self.ready()?.network.encoder.learned())
    }

    /// Train on a source, measuring first what no data has measured, and tell `listener` how it goes.
    pub fn fit(
        &mut self,
        train: &Source,
        validate: Option<&Source>,
        fit: &Fit,
        listener: &mut dyn Listener,
    ) -> Result<Vec<Report>> {
        let trained = self.begin(train, fit, "")?.train(train, validate, fit, listener)?;
        self.finish(trained)
    }

    /// Get a run ready that trains on a source: measure what no data has measured, or with a checkpoint to resume, take
    /// the run it saved, measured as it was. `extra` is text that each file of the run holds, for [`load`](Self::load)
    /// to give back.
    pub fn begin(&mut self, train: &Source, fit: &Fit, extra: &str) -> Result<Begun> {
        self.steady()?;
        let (mut state, mut best) = (None, None);
        match fit.checkpoint.resumes() {
            None => self.prepare(train, fit)?,
            Some(path) => {
                let resumed = self.resume(&path)?;
                // The weights of the best epoch are in the file that was saved after it.
                if resumed.best.number.is_some() && fit.checkpoint.keep == Keep::Best {
                    best = Self::load(&path.with_file_name(BEST))?.0.ready.map(|ready| (ready.network, ready.values));
                }
                state = Some(resumed);
            }
        }
        let saver = fit.checkpoint.path.as_ref().map(|_| self.saver(extra)).transpose()?;
        let ready = self.ready()?;
        Ok(Begun { network: ready.network.clone(), values: ready.values.clone(), state, best, saver })
    }

    /// Take what a run that this model [began](Self::begin) came to, and give what each of its epochs did.
    ///
    /// # Errors
    /// If the model was changed while it trained, so that the weights no longer fit it.
    pub fn finish(&mut self, trained: Trained) -> Result<Vec<Report>> {
        let ready = self.ready.as_mut().context("the model has seen no data yet")?;
        ensure!(
            Arc::ptr_eq(&ready.network, &trained.given),
            "the model was changed while it trained, so its training was lost"
        );
        ready.network = trained.network;
        ready.values = trained.values;
        Ok(trained.reports)
    }

    /// Measure what training on `train` needs measured, reading as much of it as an epoch does:
    /// everything if nothing was, as [`profile`](Model::profile) does, else the nodes added or reset
    /// since.
    pub fn prepare(&mut self, train: &Source, fit: &Fit) -> Result<()> {
        match self.ready {
            None => {
                let profile = self.profile(train, fit.sample.train, fit.seed)?;
                self.adopt(profile, fit.seed)
            }
            Some(_) => self.measure(train, fit.sample.train, fit.seed),
        }
    }

    /// The loss over a source, and every target's metrics, with tasks choosing records as they do in `split`.
    pub fn evaluate(&self, source: &Source, fit: &Fit, split: Split) -> Result<Evaluation> {
        let Ready { network, values, .. } = self.ready()?;
        stream::lent(&fit.device, || {
            let weights = Weights::new(values, &fit.device.clone().inner());
            measure::evaluate(network, &weights, source, fit, split)
        })
    }

    /// Which records of every leaf a batch hides, drops and asks about, as `key` draws them. It needs no data measured
    /// first.
    pub fn routes(&self, batch: &RecordBatch, key: &DrawKey) -> Result<Vec<Routed>> {
        let schema = &self.schema;
        let frame = Frame::drawn(schema, batch, key.split != Split::Predict, key)?;
        let routes = mask::routes(schema, &frame, key)?;
        let mut routed = Vec::with_capacity(routes.len());
        for (leaf, route) in routes.into_iter().enumerate() {
            let (lengths, coordinates) = mask::coordinates(schema, &frame, schema.leaves[leaf].branch);
            routed.push(Routed { address: schema.leaves[leaf].address.clone(), lengths, coordinates, route });
        }
        Ok(routed)
    }

    /// Fix the weights on a device for predicting.
    pub fn predictor(&self, device: &Device) -> Result<Predictor> {
        let ready = self.ready()?;
        Predictor::new(ready.network.clone(), &ready.values, device)
    }

    /// A predictor of the same weights that embeds every input field in a batch of its own. The
    /// conformance suite holds it against [`predictor`](Model::predictor), whose fields of one type
    /// share batches, to show that sharing one changes no prediction.
    pub fn alone(&self, device: &Device) -> Result<Predictor> {
        // A model names every field's part of a weight, however fields are batched, so the names carry them over.
        let (ready, _) = Ready::new(self.ready()?.network.encoder.alone(), &mut self.weights()?, 0)?;
        Predictor::new(ready.network, &ready.values, device)
    }

    /// Every weight by name, with its shape and values: the network's, then those kept aside.
    ///
    /// # Errors
    /// If the model has seen no data yet.
    pub fn weights(&self) -> Result<Named> {
        let Ready { network, values } = self.ready()?;
        let mut held = weights::named(&network.specs, values);
        held.extend(self.kept.weights.iter().map(|(name, weight)| (name.clone(), weight.clone())));
        Ok(held)
    }

    /// Overwrite weights by name, those kept aside included. All of them have to be there unless `partial`, and no
    /// other name may be.
    pub fn restore(&mut self, mut found: Named, partial: bool) -> Result<()> {
        let mut weights = self.weights()?;
        for (name, (shape, values)) in &mut weights {
            let Some((given, data)) = found.remove(name) else {
                ensure!(partial, "the weights have no '{name}'. Load them into a model with the same schema");
                continue;
            };
            let other = "Load it into a model with the same schema";
            ensure!(given == *shape, "weight '{name}' has shape {given:?}, the model needs {shape:?}. {other}");
            *values = data;
        }
        if let Some(name) = found.keys().next() {
            bail!("the model has no weight '{name}'. Load it into a model with the same schema");
        }
        let encoder = &self.ready()?.network.encoder;
        let (profile, shared) = (encoder.learned(), encoder.shared());
        let kept = KeptNodes { weights, ..self.kept.clone() };
        self.build(self.schema.clone(), profile, shared, kept, 0).map(drop)
    }
}
