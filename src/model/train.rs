//! The training loop: a `Run` goes over the training data epoch by epoch and step by step, and tells a [`Listener`]
//! how it goes.

use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, Tensor};
use itertools::Itertools;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use xxhash_rust::xxh3::xxh3_64;

use crate::data::encode::Batch;
use crate::data::load::{self, Draw, SampleSize, Source};
use crate::leaftypes::helpers::vocabulary::Sparse;
use crate::model::Saver;
use crate::model::admit;
use crate::model::fit::{BEST, Checkpoint, Fit, Keep, LAST, Mode};
use crate::model::measure::{self, Evaluation, Meter};
use crate::model::micro::{self, MicroBatch};
use crate::model::network::Network;
use crate::model::step::{self, ObjectiveLosses, Step};
use crate::nn::adam::{Adam, OptimizerState};
use crate::nn::read;
use crate::nn::stream::{self, DeviceStream};
use crate::nn::weights::{Values, Weights};
use crate::schema::rules::Split::{Train, Validate};

/// What one epoch did.
#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub epoch: usize,
    /// Steps taken since training began.
    pub steps: usize,
    pub rows: usize,
    pub seconds: f64,
    /// Mean loss over the epoch's rows.
    pub loss: f64,
    /// Mean loss of the averaged weights on the validation source.
    pub validation: Option<f64>,
    /// What the averaged weights score there of every target, by name, such as `.churn/validate.auc.content`.
    pub metrics: Vec<(String, f64)>,
    /// Learning rate of the epoch's last step.
    pub rate: f64,
}

/// The names of a report's two losses, those their metrics have among them.
const LOSS: [&str; 3] = ["loss", "loss/train", "loss/train_epoch"];
const VALIDATION: [&str; 2] = ["validation", "loss/validate"];

impl Report {
    /// A number of the report by name, as early stopping and rollback watch it. The losses also go by the names their
    /// metrics have.
    pub fn get(&self, name: &str) -> Option<f64> {
        match name {
            _ if LOSS.contains(&name) => Some(self.loss),
            _ if VALIDATION.contains(&name) => self.validation,
            _ => self.metrics.iter().find(|(own, _)| own == name).map(|(_, value)| *value),
        }
    }
}

/// Who hears how a run goes. Every method does nothing unless it is written, and those that answer end the run by
/// answering false. `()` hears nothing, and a closure hears of every step.
pub trait Listener {
    /// How many rows a card trains at once, as the probe found them before training ([`micro`]).
    fn probed(&mut self, _found: &MicroBatch) -> Result<()> {
        Ok(())
    }

    /// Fields whose labels training saw too little, by address, told before each pass over the validation data.
    fn sparse(&mut self, _fields: &[(String, Sparse)]) -> Result<()> {
        Ok(())
    }

    /// A step is done.
    fn step(&mut self, _step: &TrainingStep) -> Result<bool> {
        Ok(true)
    }

    /// An epoch is done.
    fn epoch(&mut self, _report: &Report) -> Result<bool> {
        Ok(true)
    }

    /// The run was saved to this path.
    fn saved(&mut self, _path: &Path) -> Result<()> {
        Ok(())
    }
}

impl Listener for () {}

impl<F: FnMut(&TrainingStep) -> Result<bool>> Listener for F {
    fn step(&mut self, step: &TrainingStep) -> Result<bool> {
        self(step)
    }
}

/// One training step, as tracking sees it. Its losses stay on the device until they are asked for.
///
/// A step over several batches, on several devices or accumulating, tells the loss over all its rows,
/// and the mean of each objective's losses over its batches.
pub struct TrainingStep<'a> {
    /// Steps taken since training began, this one included.
    pub step: usize,
    /// The epoch it belongs to, from 0.
    pub epoch: usize,
    /// Batches of the epoch taken so far, on all devices.
    pub batches: usize,
    /// Rows in its batches.
    pub rows: usize,
    /// Time from the batches being ready to the weights being updated.
    pub seconds: f64,
    /// Learning rate of the step.
    pub rate: f64,
    /// The network being trained, to predict with `average`. Its vocabularies go on admitting labels:
    /// [`admit::freeze`] holds them as they are now.
    pub network: &'a Arc<Network>,
    /// Its weights as the step left them.
    weights: &'a Weights,
    /// `None` where no batch of the step asked anything of any objective.
    loss: Option<Tensor<1>>,
    objectives: ObjectiveLosses,
    adam: &'a Adam,
}

impl TrainingStep<'_> {
    /// The batch's loss, as training minimizes it. `None` where no batch of the step asked anything of any objective,
    /// so that it moved no weight.
    pub fn loss(&self) -> Result<Option<f64>> {
        self.loss.clone().map(read::scalar).transpose()
    }

    /// What the step measured, by name: its loss, as `loss/train`, each objective's losses, how many labels a target
    /// has learned, and how the labels of each group field spread over its groups. An objective that no row asked for
    /// has no losses. The device is read once.
    pub fn metrics(&self) -> Result<Vec<(String, f64)>> {
        let schema = &self.network.encoder.schema;
        let mut told: Vec<(String, Tensor<1>)> = Vec::new();
        told.extend(self.loss.iter().map(|loss| ("loss/train".into(), loss.clone())));
        let own = |leaf: usize, key: &str| measure::name(&schema.leaves[leaf].address, Train, key);
        let addresses: Vec<&str> = schema.objectives().map(|(address, _)| address).collect();
        for (&(objective, key), loss) in &self.objectives {
            told.push((measure::name(addresses[objective], Train, key), loss.clone()));
        }
        for (leaf, key, value) in crate::model::assign::spreads(self.network, self.weights)? {
            told.push((own(leaf, key), value));
        }
        if told.is_empty() {
            return Ok(Vec::new());
        }
        let (names, values): (Vec<String>, Vec<Tensor<1>>) = told.into_iter().unzip();
        let mut found: Vec<(String, f64)> =
            names.into_iter().zip(read::values(Tensor::cat(values, 0))?.into_iter().map(f64::from)).collect();
        for leaf in schema.targets() {
            let labels = self.network.encoder.codecs[leaf].vocabulary().map(|vocabulary| vocabulary.len() as f64);
            found.extend(labels.map(|labels| (own(leaf, "vocabulary.size"), labels)));
        }
        Ok(found)
    }

    /// The averaged weights so far, which training would return if it stopped here.
    ///
    /// # Errors
    /// On a card, if it failed in the steps behind them, as when it ran out of memory.
    pub fn average(&self) -> Result<Values> {
        self.adam.average()
    }
}

/// Settings that decide which batches come in which order. A run resumes only with the same ones.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BatchOrder {
    pub seed: u64,
    pub batch_size: usize,
    pub shuffle: usize,
    pub accumulate: usize,
    pub devices: usize,
    pub sample: SampleSize,
}

impl BatchOrder {
    fn of(fit: &Fit) -> Self {
        Self {
            seed: fit.seed,
            batch_size: fit.batch_size,
            shuffle: fit.shuffle,
            accumulate: fit.accumulate.unwrap_or(1),
            devices: 1 + fit.replicas.len(),
            sample: fit.sample.train,
        }
    }

    /// How many batches make a step.
    fn step(&self) -> usize {
        self.devices * self.accumulate
    }
}

/// How far a run is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Place {
    /// The epoch under way, and how many of its batches are done on all devices.
    pub epoch: usize,
    pub batches: usize,
    /// Steps since the run began.
    pub steps: usize,
    /// Loss summed over the epoch's rows so far, and those rows.
    pub sum: f64,
    pub rows: usize,
}

/// The best number of an epoch so far, of those that a checkpoint watches, and the epochs since that were no better.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BestEpoch {
    pub number: Option<f64>,
    pub since: usize,
}

impl BestEpoch {
    /// Take an epoch's number into account. Whether it is the best one.
    fn take(&mut self, number: f64, checkpoint: &Checkpoint) -> bool {
        // The delta turns around for a number that is to fall.
        let mode = checkpoint.mode();
        let delta = if mode == Mode::Max { checkpoint.min_delta } else { -checkpoint.min_delta };
        let better = number.is_finite() && self.number.is_none_or(|best| mode.better(number - delta, best));
        let since = if better { 0 } else { self.since + 1 };
        *self = Self { number: if better { Some(number) } else { self.number }, since };
        better
    }
}

/// Everything about a run between two of its steps, to pick it up again as if it had never stopped. A checkpoint holds
/// its weights as tensors, and the rest as JSON.
#[derive(Clone, Serialize, Deserialize)]
pub struct RunState {
    pub place: Place,
    /// For a run that looks for its best epoch, or stops early.
    pub best: BestEpoch,
    pub order: BatchOrder,
    /// The weights as the optimizer moves them. Its moments hold their average.
    #[serde(skip)]
    pub live: Values,
    pub moments: OptimizerState,
}

/// A network, on vocabularies of its own, and weights that fit it.
type Trainee = (Arc<Network>, Values);

/// A run about to start, apart from the model it trains, which may be read while the run goes on.
pub struct Begun {
    pub network: Arc<Network>,
    /// The weights it starts from, or for a run that was saved, those it had averaged by then.
    pub values: Values,
    /// Where a run that was saved goes on from.
    pub state: Option<RunState>,
    /// The network and the weights of its best epoch so far, where the run is to end with them.
    pub best: Option<Trainee>,
    /// Writes the files that a checkpoint with a path asks for.
    pub saver: Option<Saver>,
}

/// What a run comes to.
pub struct Trained {
    /// The network it was given.
    pub given: Arc<Network>,
    /// The network its weights fit, which may have grown from the one it was given as vocabularies admitted labels.
    pub network: Arc<Network>,
    pub values: Values,
    /// What each epoch did.
    pub reports: Vec<Report>,
}

impl Begun {
    /// Train on a source, or carry on as if the run had never stopped.
    pub fn train(
        self,
        train: &Source,
        validate: Option<&Source>,
        fit: &Fit,
        listener: &mut dyn Listener,
    ) -> Result<Trained> {
        stream::lent(&fit.device, || {
            let fit = &self.settled(train, fit, listener).map_err(|error| at_once(error, fit))?;
            let Self { network, values, state, best, saver } = self;
            let start = state.as_ref().map_or(&values, |state| &state.live);
            let run = Run::new(network, start, validate, fit, saver.as_ref()).and_then(|mut run| {
                if let Some(state) = state {
                    run.restore(state, best)?;
                }
                run.train(train, listener)
            });
            run.map_err(|error| at_once(error, fit))
        })
    }

    /// `fit`, saying how many rows it trains at once and how many such batches make a step. Without `accumulate`, a
    /// card finds that out first ([`micro`]), and a run that was saved goes on with what it found then: its batch in as
    /// many parts as it added up a step.
    fn settled(&self, train: &Source, fit: &Fit, listener: &mut dyn Listener) -> Result<Fit> {
        if let (Some(state), None) = (&self.state, fit.accumulate) {
            let accumulate = state.order.accumulate;
            let batch_size = micro::split(fit.batch_size, accumulate);
            return Ok(Fit { batch_size, accumulate: Some(accumulate), ..fit.clone() });
        }
        let (fit, found) = micro::settle(&self.network, &self.values, train, fit)?;
        if let Some(found) = &found {
            listener.probed(found)?;
        }
        Ok(fit)
    }
}

/// Running out of the card's memory, with what the run was training at once and how to train fewer rows.
fn at_once(error: anyhow::Error, fit: &Fit) -> anyhow::Error {
    read::doing(error, || {
        let (rows, accumulate) = (fit.batch_size, fit.accumulate.unwrap_or(1));
        format!(
            "training {rows} rows at once on each device: pass batch_size={} and accumulate={}, which keep the rows \
             each step learns from",
            rows.div_ceil(2),
            accumulate * 2
        )
    })
}

/// A run of training, as it is between one step and the next.
struct Run<'a> {
    given: Arc<Network>,
    fit: &'a Fit,
    validate: Option<&'a Source>,
    saver: Option<&'a Saver>,
    order: BatchOrder,
    /// The network as it has grown so far. Labels are admitted into vocabularies of the run's own, so that the model
    /// keeps those its weights fit until the run ends.
    network: Arc<Network>,
    weights: Weights,
    adam: Adam,
    replicas: Replicas,
    place: Place,
    best: BestEpoch,
    /// The network and the weights of the best epoch, where the run is to end with them.
    kept: Option<Trainee>,
}

/// The devices beside the first that take a share of every step, each with weights of its own.
struct Replicas {
    weights: Vec<Weights>,
    /// They compute on new threads every step, each on one stream for the whole run.
    streams: Vec<DeviceStream>,
}

impl Replicas {
    fn new(devices: &[Device], weights: &Weights) -> Result<Self> {
        let values = weights.values()?;
        let copies = devices.iter().map(|device| Weights::new(&values, &device.clone().autodiff()));
        Ok(Self { weights: copies.collect(), streams: devices.iter().map(|_| DeviceStream::borrow()).collect() })
    }

    /// Give every device the weights as they are now.
    fn copy(&mut self, weights: &Weights) -> Result<()> {
        if !self.weights.is_empty() {
            let values = weights.values()?;
            self.weights.iter_mut().for_each(|replica| *replica = Weights::new(&values, &replica.device));
        }
        Ok(())
    }
}

impl<'a> Run<'a> {
    fn new(
        given: Arc<Network>,
        values: &Values,
        validate: Option<&'a Source>,
        fit: &'a Fit,
        saver: Option<&'a Saver>,
    ) -> Result<Self> {
        ensure!(fit.epochs > 0 && fit.batch_size > 0, "epochs and batch_size must be positive");
        ensure!(fit.accumulate != Some(0), "accumulate must be positive");
        watches(&fit.checkpoint, &given, validate.is_some())?;
        ensure!(
            given.encoder.schema.objectives().next().is_some(),
            "the model has no targets to learn. Declare one with predict=True, or a task that needs none"
        );
        let network = admit::freeze(&given)?;
        let weights = Weights::new(values, &fit.device.clone().autodiff());
        let decays = fit.decays.decays(&network.specs);
        let adam = Adam::new(fit.optimizer, decays, values, &weights);
        let replicas = Replicas::new(&fit.replicas, &weights)?;
        Ok(Self {
            given,
            fit,
            validate,
            saver,
            order: BatchOrder::of(fit),
            network,
            weights,
            adam,
            replicas,
            place: Place::default(),
            best: BestEpoch::default(),
            kept: None,
        })
    }

    /// Go on from where a run was saved, with the network and the weights of its best epoch if it keeps them.
    fn restore(&mut self, state: RunState, kept: Option<Trainee>) -> Result<()> {
        ensure!(
            state.order == self.order,
            "the checkpoint's run read its batches with other settings: {:?}. Resume with the same seed, batch_size, \
             shuffle, accumulate, devices and sample",
            state.order
        );
        self.adam.restore(state.moments)?;
        (self.place, self.best, self.kept) = (state.place, state.best, kept);
        Ok(())
    }

    fn train(mut self, train: &Source, listener: &mut dyn Listener) -> Result<Trained> {
        let mut reports = Vec::new();
        let mut go = self.steps_left();
        if self.validate.is_some() {
            listener.sparse(&self.network.encoder.sparse())?;
        }
        while go && self.place.epoch < self.fit.epochs {
            let report;
            (report, go) = self.epoch(train, listener)?;
            reports.push(report);
        }
        let (network, values) = match self.kept {
            Some(best) => best,
            None => (admit::freeze(&self.network)?, self.adam.average()?),
        };
        Ok(Trained { given: self.given, network, values, reports })
    }

    /// Whether the run may take another step.
    fn steps_left(&self) -> bool {
        self.fit.steps.is_none_or(|most| self.place.steps < most)
    }

    /// Train an epoch, or the rest of one that was cut short, measure it and save the run. What it did, and whether the
    /// run goes on.
    fn epoch(&mut self, train: &Source, listener: &mut dyn Listener) -> Result<(Report, bool)> {
        let start = Instant::now();
        let Place { epoch, batches: done, sum, rows, .. } = self.place;
        let mut meter = Meter::from(sum, rows);
        let take = self.fit.sample.train;
        let Fit { batch_size, shuffle, seed, .. } = *self.fit;
        let draw = Draw { batch_size, shuffle, seed, keep: take.keep(), most: take.most() };
        let mut batches = load::epoch(&self.network.encoder, train, &draw, self.fit.workers, Train, epoch as u64)?;
        let mut read = 0;
        for batch in batches.by_ref().take(done) {
            read += batch?.rows;
        }
        let (mut go, mut ended) = (true, false);
        while go && !ended {
            let taken = batches.by_ref().take(self.order.step()).collect::<Result<Vec<Batch>>>()?;
            ended = taken.len() < self.order.step();
            if taken.is_empty() {
                break;
            }
            read += taken.iter().map(|batch| batch.rows).sum::<usize>();
            go = self.step(taken, &mut meter, listener)?;
            // At the end of an epoch, its own checkpoint follows.
            if self.fit.checkpoint.every.is_some_and(|every| self.place.steps.is_multiple_of(every)) && !ended {
                self.save(&[LAST], self.now(&mut meter)?, listener)?;
            }
        }
        let now = self.now(&mut meter)?;
        ensure!(read > 0 || now.rows > 0, "the training source has no rows. Check its location and its preprocessors");
        // NaN for an epoch that asked nothing of any objective.
        let loss = now.sum / now.rows as f64;
        let seconds = start.elapsed().as_secs_f64();
        let average = self.adam.average()?;
        let measured = self.measure(&average, listener)?;
        let validation = measured.as_ref().map(|found| found.loss);
        let metrics = measured.map(|found| found.metrics).unwrap_or_default();
        let (steps, rate) = (now.steps, self.fit.optimizer.learning_rate);
        let report = Report { epoch, steps, rows: now.rows, seconds, loss, validation, metrics, rate };
        go &= listener.epoch(&report)?;
        let improved = self.improves(&report, average)?;
        go &= self.fit.checkpoint.patience.is_none_or(|patience| self.best.since < patience);
        // A run resumed from an epoch that was cut short takes the rest of it.
        self.place = match ended {
            true => Place { epoch: epoch + 1, steps, ..Place::default() },
            false => now,
        };
        self.save(if improved { &[BEST, LAST] } else { &[LAST] }, self.place, listener)?;
        Ok((report, go))
    }

    /// Where the run is, with what the epoch's losses add up to by now.
    fn now(&self, meter: &mut Meter) -> Result<Place> {
        let sum = meter.sum()?;
        ensure!(
            sum.is_finite(),
            "the training loss became {sum} in epoch {}. Lower the learning rate",
            self.place.epoch
        );
        Ok(Place { sum, rows: meter.rows, ..self.place })
    }

    /// One step on these batches. Whether the run goes on.
    fn step(&mut self, mut batches: Vec<Batch>, meter: &mut Meter, listener: &mut dyn Listener) -> Result<bool> {
        let (began, count) = (Instant::now(), batches.len());
        let rows = batches.iter().map(|batch| batch.rows).sum::<usize>();
        // What a step draws, for the weights of new labels and for dropout, goes by its place alone. So a run that was
        // paused draws what it would have drawn.
        let seed = xxh3_64(format!("{}:{}:{}", self.fit.seed, self.place.epoch, self.place.batches).as_bytes());
        self.weights.device.seed(seed);
        admit::admit(&mut self.network, &mut self.weights, &mut self.adam, &mut batches, seed)?;
        self.replicas.copy(&self.weights)?;
        let weights: Vec<&Weights> = std::iter::once(&self.weights).chain(&self.replicas.weights).collect();
        let Step { grads, loss, objectives } =
            step::run(&self.network, &weights, &self.replicas.streams, batches, self.order.step(), self.fit.jacobian)?;
        if let Some((loss, rows)) = &loss {
            meter.add(loss.clone(), *rows)?;
        }
        // A step that asked for nothing moves no weight, but it counts, and the running average takes it.
        self.adam.apply(&mut self.weights, grads);
        self.adam.restart(&self.weights)?;
        // What the step made CubeCL's pools let go of goes back to the driver before the next step takes its own.
        for weights in std::iter::once(&self.weights).chain(&self.replicas.weights) {
            read::flush(&weights.device)?;
        }
        let seconds = began.elapsed().as_secs_f64();
        self.place.steps += 1;
        self.place.batches += count;
        let step = TrainingStep {
            step: self.place.steps,
            epoch: self.place.epoch,
            batches: self.place.batches,
            rows,
            seconds,
            rate: self.fit.optimizer.learning_rate,
            network: &self.network,
            weights: &self.weights,
            loss: loss.map(|(loss, _)| loss),
            objectives,
            adam: &self.adam,
        };
        Ok(listener.step(&step)? && self.steps_left())
    }

    /// Score the averaged weights on the validation data, if there is any.
    fn measure(&self, average: &Values, listener: &mut dyn Listener) -> Result<Option<Evaluation>> {
        let Some(source) = self.validate else { return Ok(None) };
        listener.sparse(&self.network.encoder.sparse())?;
        let weights = Weights::new(average, &self.fit.device.clone().inner());
        measure::evaluate(&self.network, &weights, source, self.fit, Validate).map(Some)
    }

    /// Whether this is the best epoch so far, for a run that watches a number. A run that ends with it keeps its weights.
    fn improves(&mut self, report: &Report, average: Values) -> Result<bool> {
        let checkpoint = &self.fit.checkpoint;
        if !checkpoint.watches(self.validate.is_some()) {
            return Ok(false);
        }
        let (monitor, epoch) = (&checkpoint.monitor, report.epoch);
        let number = report.get(monitor).with_context(|| format!("epoch {epoch} reports no '{monitor}'"))?;
        let better = self.best.take(number, checkpoint);
        if better && checkpoint.keep == Keep::Best {
            // The vocabularies as they are now go with these weights.
            self.kept = Some((admit::freeze(&self.network)?, average));
        }
        Ok(better)
    }

    /// Write the run as it is at `place` to these files of its folder, if it has one.
    fn save(&self, files: &[&str], place: Place, listener: &mut dyn Listener) -> Result<()> {
        let (Some(folder), Some(saver)) = (&self.fit.checkpoint.path, self.saver) else { return Ok(()) };
        std::fs::create_dir_all(folder).with_context(|| format!("cannot make '{}'", folder.display()))?;
        let state = RunState {
            place,
            best: self.best,
            order: self.order.clone(),
            live: self.weights.values()?,
            moments: self.adam.moments()?,
        };
        for path in files.iter().map(|file| folder.join(file)) {
            saver.save(&path, &self.network, &state.moments.mean, Some(&state))?;
            listener.saved(&path)?;
        }
        Ok(())
    }
}

/// Check that the epochs of a run report the number its checkpoint watches, if it watches one: a pass over the training
/// data may take hours, and a misspelt name should not come out after it.
fn watches(checkpoint: &Checkpoint, network: &Network, validates: bool) -> Result<()> {
    let monitor = checkpoint.monitor.as_str();
    if !checkpoint.watches(validates) || LOSS.contains(&monitor) {
        return Ok(());
    }
    let names = measure::names(network, Validate)?;
    ensure!(
        VALIDATION.contains(&monitor) || names.contains(monitor),
        "no epoch reports '{monitor}'. A checkpoint's monitor is 'validation', 'loss' or a metric of the validation \
         pass: {}",
        names.iter().join(", ")
    );
    ensure!(
        validates,
        "a checkpoint's patience and keep='best' watch what the validation pass measures. Pass validate=, or \
         monitor='loss'"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn early_stopping_counts_epochs_without_a_clear_improvement() {
        let ends = |checkpoint: Checkpoint, values: &[f64]| -> Vec<bool> {
            let mut best = BestEpoch::default();
            let mut since = |value| (best.take(value, &checkpoint), best.since).1;
            values.iter().map(|&value| since(value) >= checkpoint.patience.unwrap()).collect()
        };
        let falling = Checkpoint { patience: Some(2), min_delta: 0.1, ..Checkpoint::default() };
        assert_eq!(ends(falling.clone(), &[1.0, 0.95, 0.85, 0.8, 0.79]), [false, false, false, false, true]);
        assert_eq!(ends(falling, &[1.0, f64::NAN, f64::NAN]), [false, false, true]);
        let rising = Checkpoint { mode: Some(Mode::Max), patience: Some(1), ..Checkpoint::default() };
        assert_eq!(ends(rising, &[0.5, 0.6, 0.6]), [false, false, true]);
    }
}
