//! Models, training and prediction from Python. The interpreter is free while Rust works.

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{Array, AsArray, Float32Array, RecordBatch, make_array};
use arrow::datatypes::{Float32Type, Schema};
use arrow::pyarrow::{FromPyArrow, PyArrowType, ToPyArrow};
use arrow_data::ArrayData;
use burn::tensor::Device;
use pyo3::call::PyCallArgs;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyBool, PyBytes, PyDict, PyInt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use super::connect::Source;
use super::profile::Profile;
use super::{json, raise, unlocked};
use crate::data::load::{self, Request, SampleSize};
use crate::data::mask::DrawKey;
use crate::leaftypes::helpers::vocabulary::Sparse;
use crate::model::fit::{Fit, SplitSamples};
use crate::model::measure::Evaluation;
use crate::model::micro::MicroBatch;
use crate::model::mutate::Change;
use crate::model::predict;
use crate::model::train::{Listener, Report, TrainingStep};
use crate::model::{self, admit};
use crate::nn::weights;
use crate::schema::rules;
use crate::settings::parse;

/// A device by name: `cpu`, or `cuda:0` in a build that can use a card on a machine that has it.
fn device(name: &str) -> Result<Device> {
    let (kind, at) = name.split_once(':').unwrap_or((name, "0"));
    let at: usize = at.parse().with_context(|| format!("device '{name}' has no number after its colon"))?;
    match kind {
        "cpu" => Ok(Device::flex()),
        #[cfg(feature = "cuda")]
        "cuda" => {
            // Opening a card that is not there would panic in CubeCL.
            let cards = crate::nn::gpu::cards();
            ensure!(at < cards, "there is no '{name}': this machine has {cards} card(s) that CUDA can use");
            Ok(crate::nn::gpu::cuda(at))
        }
        _ => {
            let _ = at;
            bail!("this build cannot run on '{name}'. Use 'cpu', or build with the feature for that device")
        }
    }
}

/// The name of the device that `name` means: for `auto`, the first card where this build can use one and finds one,
/// and the CPU elsewhere. Refuses a device that is not there.
#[pyfunction]
#[pyo3(name = "device")]
pub fn settle_device(py: Python, name: &str) -> PyResult<String> {
    let settle = || -> Result<String> {
        if name != "auto" {
            return device(name).map(|_| name.to_string());
        }
        #[cfg(feature = "cuda")]
        if crate::nn::gpu::cards() > 0 {
            return Ok("cuda:0".to_string());
        }
        Ok("cpu".to_string())
    };
    unlocked(py, settle)
}

/// `rf.Data`'s `sample`: an int is the most rows a pass reads, and a float the chance that each row is read.
impl FromPyObject<'_, '_> for SampleSize {
    type Error = PyErr;

    fn extract(object: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        if object.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err("sample is a share of the rows or a number of rows, not a bool"));
        }
        if object.is_instance_of::<PyInt>() {
            return Ok(Self::Rows(object.extract()?));
        }
        Ok(Self::Share(object.extract()?))
    }
}

/// Tells Python how a run of training goes, through the methods of its `training.Run`.
struct Told<'a> {
    run: Py<PyAny>,
    /// Whether it wants what each step measured, for which a card has to finish the step.
    measured: bool,
    /// Steps at which it gets a predictor of the weights so far.
    snapshots: Vec<usize>,
    device: &'a Device,
}

/// Where a run is after a step, as a dictionary.
#[derive(IntoPyObject)]
struct StepTold {
    step: usize,
    epoch: usize,
    batches: usize,
    rows: usize,
    learning_rate: f64,
}

impl Told<'_> {
    /// Call a method of the run. Any of them ends the run by returning False.
    fn tell<A>(&self, method: &str, told: A) -> Result<bool>
    where
        A: for<'py> PyCallArgs<'py>,
    {
        Python::attach(|py| Ok(!self.run.bind(py).call_method1(method, told)?.is(PyBool::new(py, false))))
    }

    /// The model as it would predict if the run stopped at this step, on vocabularies that no longer change.
    fn snapshot(&self, step: &TrainingStep) -> Result<Predictor> {
        let network = admit::freeze(step.network)?;
        Ok(Predictor(Arc::new(predict::Predictor::new(network, &step.average()?, self.device)?)))
    }
}

impl Listener for Told<'_> {
    fn probed(&mut self, found: &MicroBatch) -> Result<()> {
        self.tell("probed", (found.rows, found.accumulate, found.tried.clone())).map(drop)
    }

    fn sparse(&mut self, fields: &[(String, Sparse)]) -> Result<()> {
        for (address, sparse) in fields {
            self.tell("sparse", (address, "validate", sparse.few, sparse.size, sparse.least))?;
        }
        Ok(())
    }

    fn step(&mut self, step: &TrainingStep) -> Result<bool> {
        let predictor = self.snapshots.contains(&step.step).then(|| self.snapshot(step)).transpose()?;
        let mut metrics = if self.measured { step.metrics()? } else { Vec::new() };
        if self.measured && step.seconds > 0.0 {
            metrics.push(("throughput/train".into(), step.rows as f64 / step.seconds));
        }
        let TrainingStep { step, epoch, batches, rows, rate: learning_rate, .. } = *step;
        self.tell("step", (StepTold { step, epoch, batches, rows, learning_rate }, Metrics(metrics), predictor))
    }

    fn epoch(&mut self, report: &Report) -> Result<bool> {
        self.tell("epoch", (EpochTold::from(report),))
    }

    fn saved(&mut self, path: &Path) -> Result<()> {
        self.tell("saved", (path.to_path_buf(),)).map(drop)
    }
}

#[pyclass(module = "relflow.native")]
pub struct Model(model::Model);

#[pymethods]
impl Model {
    #[new]
    fn new(py: Python, declaration: &str) -> PyResult<Self> {
        let build = || model::Model::new(serde_json::from_str(declaration)?);
        Ok(Self(unlocked(py, build)?))
    }

    #[staticmethod]
    fn load(py: Python, path: PathBuf) -> PyResult<(Self, String)> {
        let (model, extra) = unlocked(py, || model::Model::load(&path))?;
        Ok((Self(model), extra))
    }

    /// The model as bytes, which `parse` reads.
    fn bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &unlocked(py, || self.0.bytes())?))
    }

    #[staticmethod]
    fn parse(py: Python, bytes: &[u8]) -> PyResult<Self> {
        Ok(Self(unlocked(py, || model::Model::parse(bytes))?))
    }

    /// Write the model. `extra` is text the caller gets back when loading.
    fn save(&self, py: Python, path: PathBuf, extra: &str) -> PyResult<()> {
        unlocked(py, || self.0.save(&path, extra))
    }

    #[getter]
    fn declaration(&self) -> PyResult<String> {
        json(&self.0.schema.declared)
    }

    #[getter]
    fn ready(&self) -> bool {
        self.0.is_ready()
    }

    /// A warning of the lists with no length limit, and their addresses, or None when every list has one.
    fn unbounded(&self) -> Option<(String, Vec<String>)> {
        self.0.schema.unbounded().map(|unbounded| (unbounded.to_string(), unbounded.0))
    }

    /// Address, branch, type and role of every leaf, in the order of the declaration.
    fn leaves(&self) -> Vec<(String, String, String, bool)> {
        let branches = &self.0.schema.branches;
        let leaves = self.0.schema.leaves.iter();
        leaves
            .map(|leaf| (leaf.address.clone(), branches[leaf.branch].address.clone(), leaf.kind.clone(), leaf.predict))
            .collect()
    }

    /// Addresses of what the network learns: its targets, the leaves a task reconstructs or tells, and the branches
    /// that contrast their lists.
    fn objectives(&self) -> Vec<String> {
        self.0.schema.objectives().map(|(address, _)| address.to_string()).collect()
    }

    /// Measure a source, as much of it as `sample` says: an int is the most rows, the first in order, and a
    /// float the chance that each row is read, drawn from `seed`. The model does not change.
    #[pyo3(signature = (source, sample=None, seed=0))]
    fn profile(&self, py: Python, source: &Source, sample: Option<SampleSize>, seed: u64) -> PyResult<Profile> {
        let take = sample.unwrap_or_default();
        let profile = unlocked(py, || self.0.profile(&source.0, take, seed))?;
        Ok(Profile(Arc::new(profile)))
    }

    /// Encode a source in its order, for what it leaves behind: for training, vocabularies admit the
    /// labels they have not seen and the network grows to hold them.
    #[pyo3(signature = (source, train, seed=0))]
    fn encode(&mut self, py: Python, source: &Source, train: bool, seed: u64) -> PyResult<()> {
        unlocked(py, || self.0.encode(&source.0, train, seed))
    }

    /// The profile the model is bound to, with each vocabulary as training left it, or None before it has
    /// seen data.
    fn profiled(&self, py: Python) -> PyResult<Option<Profile>> {
        if !self.0.is_ready() {
            return Ok(None);
        }
        let profile = unlocked(py, || self.0.profiled())?;
        Ok(Some(Profile(Arc::new(profile))))
    }

    /// Columns the model was measured on.
    fn columns(&self) -> PyResult<PyArrowType<Schema>> {
        Ok(PyArrowType(self.0.ready().map_err(raise)?.columns().as_ref().clone()))
    }

    /// Bind the model to a profile instead of measuring, and start the weights over from `seed`.
    fn adopt(&mut self, py: Python, profile: &Profile, seed: u64) -> PyResult<()> {
        let profile = (*profile.0).clone();
        unlocked(py, || self.0.adopt(profile, seed))
    }

    /// Every weight by name, as its shape and flat values.
    fn weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let found = PyDict::new(py);
        for (name, (shape, values)) in self.0.weights().map_err(raise)? {
            let values = Float32Array::from(values);
            found.set_item(name, (shape, values.to_data().to_pyarrow(py)?))?;
        }
        Ok(found)
    }

    /// What the group field at `address` learned: its labels as JSON, the group each leans to most, and
    /// each one's leaning to every group.
    fn assignments(&self, address: &str) -> PyResult<(String, Vec<usize>, Vec<Vec<f32>>)> {
        let found = self.0.assignments(address).map_err(raise)?;
        let labels = json(&found.labels)?;
        Ok((labels, found.groups, found.probabilities))
    }

    /// Pin `token`, a label as JSON, of the group field at `address` to `group`, and give its place.
    fn assign(&mut self, py: Python, address: &str, token: &str, group: usize) -> PyResult<usize> {
        let assign = || self.0.assign(address, &serde_json::from_str(token)?, group);
        unlocked(py, assign)
    }

    /// Start a Group override of the field at `address`: `assignments` is JSON, a list of labels each
    /// with its group. Nothing changes if it is refused.
    fn override_assignments(&mut self, py: Python, address: &str, assignments: &str) -> PyResult<()> {
        let begin = || {
            let assignments: Vec<(serde_json::Value, usize)> = serde_json::from_str(assignments)?;
            self.0.begin_override(address, &assignments)
        };
        unlocked(py, begin)
    }

    /// End the Group override: put back what was pinned before, and drop the labels it admitted.
    fn end_override(&mut self, py: Python) -> PyResult<()> {
        unlocked(py, || self.0.end_override())
    }

    /// Take a new declaration, keeping what still fits of what was learned. `reset` names leaves and
    /// branches to learn again, and `seed` decides the weights of new and reset ones.
    fn change(&mut self, py: Python, declaration: &str, reset: Vec<String>, seed: u64) -> PyResult<()> {
        let change = || {
            let declared = serde_json::from_str(declaration)?;
            self.0.change(Change { declared, reset: reset.into_iter().collect(), seed })
        };
        unlocked(py, change)
    }

    /// What the model keeps of nodes its network does not read, as JSON.
    fn kept(&self) -> PyResult<String> {
        json(self.0.kept())
    }

    /// Overwrite weights by name. Unless `partial`, every weight must be given.
    fn restore(&mut self, weights: &Bound<PyDict>, partial: bool) -> PyResult<()> {
        let mut found = weights::Named::new();
        for (name, value) in weights {
            let (shape, values): (Vec<usize>, Bound<PyAny>) = value.extract()?;
            let values = make_array(ArrayData::from_pyarrow_bound(&values)?);
            let values = values.as_primitive_opt::<Float32Type>().context("weights must be float32").map_err(raise)?;
            found.insert(name.extract::<String>()?, (shape, values.values().to_vec()));
        }
        self.0.restore(found, partial).map_err(raise)
    }

    /// Train, and tell `run`, a `training.Run`, how it goes. The model is not held while training, so `run` may read it.
    ///
    /// `settings` and `checkpoint` are JSON, as [`Fit`] and `Checkpoint` read them, and `extra` is saved with
    /// every checkpoint. `reads` says how much of each source a pass reads. `devices` share each step, the first of
    /// them running the optimizer. `measured` tells the metrics of each step, and `snapshots` are steps at which `run`
    /// gets a predictor of the weights so far, step 0 being before the first.
    #[pyo3(signature = (
        train, validate, run, *, settings, devices, checkpoint, extra, reads, measured, snapshots,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        slf: Py<Self>,
        py: Python,
        train: &Source,
        validate: Option<&Source>,
        run: Py<PyAny>,
        settings: &str,
        devices: Vec<String>,
        checkpoint: Option<&str>,
        extra: &str,
        reads: (Option<SampleSize>, Option<SampleSize>),
        measured: bool,
        snapshots: Vec<usize>,
    ) -> PyResult<()> {
        let settle = || -> Result<Fit> {
            let mut fit = Fit::read(&serde_json::from_str(settings)?)?;
            let mut devices = devices.iter().map(|name| self::device(name));
            fit.device = devices.next().context("training needs a device")??;
            fit.replicas = devices.collect::<Result<_>>()?;
            fit.sample = SplitSamples { train: reads.0.unwrap_or_default(), validate: reads.1.unwrap_or_default() };
            if let Some(checkpoint) = checkpoint {
                fit.checkpoint = parse(&serde_json::from_str(checkpoint)?)?;
            }
            Ok(fit)
        };
        let fit = settle().map_err(raise)?;
        let begun = {
            let model = &mut slf.borrow_mut(py).0;
            unlocked(py, || model.begin(&train.0, &fit, extra))?
        };
        if snapshots.contains(&0) {
            let predictor = predict::Predictor::new(begun.network.clone(), &begun.values, &fit.device);
            run.bind(py).call_method1("begin", (Predictor(Arc::new(predictor.map_err(raise)?)),))?;
        }
        let mut told = Told { run, measured, snapshots, device: &fit.device };
        let validate = validate.map(|source| &source.0);
        let trained = unlocked(py, || begun.train(&train.0, validate, &fit, &mut told))?;
        slf.borrow_mut(py).0.finish(trained).map(drop).map_err(raise)
    }

    /// Every metric of a source by name: its loss, the rows a second and those of each target. Tasks choose records
    /// as they do in `strata`, from `seed`, which also draws the rows a share in `sample` keeps.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (source, batch_size, device, strata="validate", seed=0, sample=None))]
    fn evaluate(
        &self,
        py: Python,
        source: &Source,
        batch_size: usize,
        device: &str,
        strata: &str,
        seed: u64,
        sample: Option<SampleSize>,
    ) -> PyResult<Metrics> {
        let evaluate = || {
            let fit = Fit { device: self::device(device)?, ..scoring(batch_size, seed, sample) };
            self.0.evaluate(&source.0, &fit, split(strata)?)
        };
        Ok(measured(strata, unlocked(py, evaluate)?))
    }

    /// Which records of every leaf a batch hides, drops and asks about. Each leaf gives its address,
    /// the longest list at each depth (rows first), the coordinates of its records, and four flags
    /// per record: present, visible, trainable and inferred.
    #[allow(clippy::type_complexity)]
    fn routes(
        &self,
        py: Python,
        rows: PyArrowType<RecordBatch>,
        strata: &str,
        seed: u64,
        epoch: u64,
    ) -> PyResult<Vec<(String, Vec<usize>, Vec<Vec<u32>>, [Vec<bool>; 4])>> {
        let encode = || {
            let split = split(strata)?;
            let routed = self.0.routes(&rows.0, &DrawKey { seed, split, epoch, ordinal: 0 })?;
            let routed = routed.into_iter().map(|routed| {
                let route = routed.route;
                let flags = [route.present, route.visible, route.trainable, route.inferred];
                (routed.address, routed.lengths, routed.coordinates, flags)
            });
            Ok(routed.collect())
        };
        unlocked(py, encode)
    }

    /// Fix the weights on a device for predicting.
    fn predictor(&self, py: Python, device: &str) -> PyResult<Predictor> {
        let predictor = unlocked(py, || self.0.predictor(&self::device(device)?))?;
        Ok(Predictor(Arc::new(predictor)))
    }
}

/// How a pass over held-out data reads it.
fn scoring(batch: usize, seed: u64, sample: Option<SampleSize>) -> Fit {
    let strata = SplitSamples { validate: sample.unwrap_or_default(), ..SplitSamples::default() };
    Fit { batch_size: batch, seed, sample: strata, ..Fit::default() }
}

/// Numbers by name, as a dictionary in their order.
struct Metrics(Vec<(String, f64)>);

impl<'py> IntoPyObject<'py> for Metrics {
    type Target = PyDict;
    type Output = Bound<'py, PyDict>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.0.into_py_dict(py)
    }
}

/// What an epoch did, as a dictionary.
#[derive(IntoPyObject)]
struct EpochTold {
    epoch: usize,
    steps: usize,
    rows: usize,
    seconds: f64,
    loss: f64,
    validation: Option<f64>,
    learning_rate: f64,
    metrics: Metrics,
}

impl From<&Report> for EpochTold {
    fn from(report: &Report) -> Self {
        let Report { epoch, steps, rows, seconds, loss, validation, ref metrics, rate: learning_rate } = *report;
        Self { epoch, steps, rows, seconds, loss, validation, learning_rate, metrics: Metrics(metrics.clone()) }
    }
}

/// What a pass measured, by name.
fn measured(strata: &str, found: Evaluation) -> Metrics {
    let Evaluation { rows, seconds, loss, metrics, .. } = found;
    let speed = if seconds > 0.0 { rows as f64 / seconds } else { 0.0 };
    let own = [(format!("loss/{strata}"), loss), (format!("throughput/{strata}"), speed)];
    Metrics(own.into_iter().chain(metrics).collect())
}

/// A pass by the name Python gives it.
fn split(name: &str) -> Result<rules::Split> {
    serde_json::from_value(serde_json::Value::String(name.into()))
        .with_context(|| format!("strata must be train, validate, test or predict, not '{name}'"))
}

/// Rows that could not be predicted, with why.
type Faults = Vec<(usize, String)>;

/// A batch of predictions with the rows kept alongside, and what was wrong with some rows.
type PredictedBatch = (PyArrowType<RecordBatch>, PyArrowType<RecordBatch>, Faults);

#[pyclass(frozen, module = "relflow.native")]
pub struct Predictor(pub Arc<predict::Predictor>);

#[pymethods]
impl Predictor {
    /// Columns of a prediction.
    fn columns(&self) -> PyArrowType<Schema> {
        PyArrowType(self.0.columns.as_ref().clone())
    }

    /// As `Model.evaluate`, with the weights this holds, on their device.
    #[pyo3(signature = (source, batch_size, strata="validate", seed=0, sample=None))]
    fn evaluate(
        &self,
        py: Python,
        source: &Source,
        batch_size: usize,
        strata: &str,
        seed: u64,
        sample: Option<SampleSize>,
    ) -> PyResult<Metrics> {
        let fit = scoring(batch_size, seed, sample);
        let evaluate = || self.0.evaluate(&source.0, &fit, split(strata)?);
        Ok(measured(strata, unlocked(py, evaluate)?))
    }

    /// Predict the rows of one batch.
    fn run(&self, py: Python, rows: PyArrowType<RecordBatch>) -> PyResult<(PyArrowType<RecordBatch>, Faults)> {
        let predicted = unlocked(py, || self.0.run(rows.0))?;
        let faults = predicted.faults.into_iter().map(|fault| (fault.row, fault.message));
        Ok((PyArrowType(predicted.rows), faults.collect()))
    }

    /// Predict a source in its own order, a batch at a time. `keep` names columns to carry along.
    fn stream(&self, py: Python, source: &Source, keep: Vec<String>, rows: usize) -> PyResult<Predictions> {
        let open = || load::requests(&self.0.encoder, &source.0, &keep, rows);
        let requests = Mutex::new(Some(Box::new(unlocked(py, open)?) as Box<_>));
        Ok(Predictions { predictor: self.0.clone(), keep, requests })
    }
}

/// Predictions of a source, as they are made.
#[pyclass(frozen, module = "relflow.native")]
pub struct Predictions {
    predictor: Arc<predict::Predictor>,
    keep: Vec<String>,
    requests: Mutex<Option<Box<dyn Iterator<Item = Result<Request>> + Send>>>,
}

#[pymethods]
impl Predictions {
    fn __iter__(this: PyRef<Self>) -> PyRef<Self> {
        this
    }

    fn __next__(&self, py: Python) -> PyResult<Option<PredictedBatch>> {
        unlocked(py, || {
            let mut requests = self.requests.lock().unwrap_or_else(|lock| lock.into_inner());
            let Some(request) = requests.as_mut().and_then(Iterator::next) else {
                *requests = None;
                return Ok(None);
            };
            let request = request?;
            let columns = request.rows.schema();
            let at = self.keep.iter().map(|name| {
                let found = columns.index_of(name);
                found.with_context(|| format!("there is no column '{name}' to keep. The data has: {}", names(&columns)))
            });
            let kept = request.rows.project(&at.collect::<Result<Vec<_>>>()?)?;
            let predicted = self.predictor.answer(request)?;
            ensure!(kept.num_rows() == predicted.rows.num_rows(), "predictions lost rows");
            let faults = predicted.faults.into_iter().map(|fault| (fault.row, fault.message));
            Ok(Some((PyArrowType(kept), PyArrowType(predicted.rows), faults.collect())))
        })
    }
}

fn names(columns: &Schema) -> String {
    columns.fields().iter().map(|field| field.name().as_str()).collect::<Vec<_>>().join(", ")
}
