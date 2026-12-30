//! The model file: a safetensors file with every weight by name, and all else that a model is as JSON in its metadata.
//! A checkpoint is such a file of a model in training, with the state of its run beside.

use anyhow::{Context, Result, ensure};
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use serde::de::DeserializeOwned;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::data::profile::Profile;
use crate::model::mutate::KeptNodes;
use crate::model::network::Network;
use crate::model::train::RunState;
use crate::model::{Model, Ready};
use crate::nn::weights::{self, Named, Values};
use crate::schema::{Declaration, Schema};

/// Version of the saved form. A file has to have this one, as no other is read. 9 is the first where every slot's part
/// of a `Cross` weight has a row for each number of its token, where ids are hashed by their bytes alone, where labels
/// and digests are written as serde writes them, and where a checkpoint leaves the weights of its best epoch to that
/// epoch's file.
pub(crate) const FORMAT: &str = "9";

/// What a file holds of a model beside its weights. A run takes it as it starts, so that its checkpoints are of the
/// model it trains even if the model changes meanwhile.
pub struct Saver {
    schema: Arc<Schema>,
    kept: KeptNodes,
    /// Text that callers want back from [`Model::load`].
    extra: String,
}

impl Saver {
    /// Write a model with this network and these weights, and the state of its run if it is a checkpoint.
    pub fn save(&self, path: &Path, network: &Network, values: &Values, run: Option<&RunState>) -> Result<()> {
        write(path, &self.bytes(network, values, run)?)
    }

    /// What [`save`](Saver::save) writes.
    fn bytes(&self, network: &Network, values: &Values, run: Option<&RunState>) -> Result<Vec<u8>> {
        let mut metadata = HashMap::from([
            ("declaration".to_string(), serde_json::to_string(&self.schema.declared)?),
            ("profile".to_string(), serde_json::to_string(&network.encoder.learned())?),
            ("shared".to_string(), serde_json::to_string(&network.encoder.shared())?),
            ("kept".to_string(), serde_json::to_string(&self.kept)?),
            ("extra".to_string(), self.extra.clone()),
        ]);
        let own = weights::parts(&network.specs, values);
        let own = own.map(|(part, values)| (part.name.clone(), part.shape.clone(), values));
        let aside = self.kept.weights.iter().map(|(name, (shape, values))| (name.clone(), shape.clone(), &values[..]));
        let mut tensors: Vec<(String, Vec<usize>, &[f32])> = own.chain(aside).collect();
        if let Some(run) = run {
            metadata.insert("run".to_string(), serde_json::to_string(run)?);
            for (kind, values) in [("live", &run.live), ("first", &run.moments.first), ("second", &run.moments.second)]
            {
                let values = values.iter().enumerate();
                tensors.extend(values.map(|(at, values)| (format!("#{kind}.{at}"), vec![values.len()], &values[..])));
            }
        }
        serialize(&tensors, metadata)
    }
}

/// Tensors and all else that a model is, as the bytes of a file.
fn serialize(tensors: &[(String, Vec<usize>, &[f32])], mut metadata: HashMap<String, String>) -> Result<Vec<u8>> {
    metadata.insert("format".to_string(), FORMAT.to_string());
    metadata.insert("version".to_string(), crate::version());
    let mut views = Vec::with_capacity(tensors.len());
    for (name, shape, values) in tensors {
        views.push((name, TensorView::new(Dtype::F32, shape.clone(), bytemuck::cast_slice(values))?));
    }
    Ok(safetensors::serialize(views, Some(metadata))?)
}

/// Write a file aside and move it into place, so that a reader never sees half of one.
fn write(path: &Path, bytes: &[u8]) -> Result<()> {
    let aside = path.with_extension("partial");
    std::fs::write(&aside, bytes).with_context(|| format!("cannot write '{}'", aside.display()))?;
    std::fs::rename(&aside, path).with_context(|| format!("cannot write '{}'", path.display()))
}

/// A model file as it was read.
struct ModelFile {
    path: PathBuf,
    metadata: HashMap<String, String>,
    /// The weights of the model, those it kept aside among them.
    weights: Named,
    /// Those of a run, whose names start with `#`.
    run: Named,
}

impl ModelFile {
    fn open(path: &Path) -> Result<Self> {
        Self::parse(path, &std::fs::read(path).with_context(|| format!("cannot read '{}'", path.display()))?)
    }

    /// The model in the bytes of a file at `path`.
    fn parse(path: &Path, bytes: &[u8]) -> Result<Self> {
        let not = || format!("'{}' is not a relflow model", path.display());
        let (_, header) = SafeTensors::read_metadata(bytes).with_context(not)?;
        let metadata = header.metadata().as_ref().with_context(not)?.clone();
        let format = metadata.get("format").with_context(not)?;
        ensure!(format == FORMAT, "'{}' has format {format}, this version reads {FORMAT}", path.display());
        let mut tensors = Named::new();
        for (name, view) in SafeTensors::deserialize(bytes)?.tensors() {
            ensure!(view.dtype() == Dtype::F32, "weight '{name}' is {:?}, not float32", view.dtype());
            tensors.insert(name, (view.shape().to_vec(), bytemuck::pod_collect_to_vec(view.data())));
        }
        let (run, weights) = tensors.into_iter().partition(|(name, _)| name.starts_with('#'));
        Ok(Self { path: path.to_path_buf(), metadata, weights, run })
    }

    /// What the metadata holds under `name`.
    fn read<T: DeserializeOwned>(&self, name: &str) -> Result<T> {
        let text = self.metadata.get(name).with_context(|| format!("'{}' holds no {name}", self.path.display()))?;
        Ok(serde_json::from_str(text)?)
    }

    /// The run's tensors of one kind, one for each of `count` weights.
    fn values(&mut self, kind: &str, count: usize) -> Result<Values> {
        let mut take = |at: usize| Some(self.run.remove(&format!("#{kind}.{at}"))?.1);
        (0..count)
            .map(|at| take(at).with_context(|| format!("the checkpoint holds no {kind} of weight {at}")))
            .collect()
    }
}

impl Model {
    /// Write everything needed to predict or train on into one safetensors file. `extra` is text the
    /// caller wants back from [`load`](Model::load).
    ///
    /// # Errors
    /// If the model has seen no data, a Group override lasts, or the file cannot be written.
    pub fn save(&self, path: &Path, extra: &str) -> Result<()> {
        let saver = self.saver(extra)?;
        let Ready { network, values, .. } = self.ready()?;
        saver.save(path, network, values, None)
    }

    /// What [`save`](Model::save) writes, for whoever keeps models elsewhere than in files. [`parse`](Model::parse)
    /// reads it.
    pub fn bytes(&self) -> Result<Vec<u8>> {
        let saver = self.saver("")?;
        let Ready { network, values, .. } = self.ready()?;
        saver.bytes(network, values, None)
    }

    /// Read a model from what [`bytes`](Model::bytes) gave.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        Ok(Self::opened(ModelFile::parse(Path::new("a copy of a model"), bytes)?)?.0)
    }

    /// What saving checkpoints of a run of this model needs, taken now, with `extra` text for each file.
    ///
    /// # Errors
    /// If the model has seen no data, or a Group override lasts, which keeps what it pinned out of files.
    pub fn saver(&self, extra: &str) -> Result<Saver> {
        self.steady()?;
        self.ready()?;
        Ok(Saver { schema: self.schema.clone(), kept: self.kept.clone(), extra: extra.to_string() })
    }

    /// Read a model that [`save`](Model::save) wrote, with its extra text. Third-party types must be
    /// registered before. A checkpoint reads as the model it averaged.
    pub fn load(path: &Path) -> Result<(Self, String)> {
        Self::opened(ModelFile::open(path)?)
    }

    fn opened(mut file: ModelFile) -> Result<(Self, String)> {
        let mut model = Self::new(file.read("declaration")?)?;
        model.take(&mut file)?;
        model.version = file.metadata.remove("version");
        Ok((model, file.metadata.remove("extra").unwrap_or_default()))
    }

    /// Take the measurements, kept weights and averaged weights of a checkpoint that a run saved, and the
    /// state of its run. The checkpoint must be of a model with this declaration, changes included.
    pub fn resume(&mut self, path: &Path) -> Result<RunState> {
        let mut file = ModelFile::open(path)?;
        ensure!(
            file.read::<Declaration>("declaration")? == self.schema.declared,
            "'{}' is a checkpoint of a model declared otherwise. Resume it into a model declared as the one that \
             saved it, with the same changes",
            path.display()
        );
        let mut state: RunState = file.read("run").with_context(|| {
            format!("'{}' is a saved model, not a checkpoint of a run. Load it with rf.load", path.display())
        })?;
        self.take(&mut file)?;
        let mean = &self.ready()?.values;
        state.live = file.values("live", mean.len())?;
        state.moments.first = file.values("first", mean.len())?;
        state.moments.second = file.values("second", mean.len())?;
        state.moments.mean.clone_from(mean);
        Ok(state)
    }

    /// Take what a file holds of a model with this declaration. The weights that are none of the network's are those
    /// the model kept aside.
    fn take(&mut self, file: &mut ModelFile) -> Result<()> {
        let kept = KeptNodes { weights: std::mem::take(&mut file.weights), ..file.read("kept")? };
        let drawn = self.build(self.schema.clone(), file.read("profile")?, file.read("shared")?, kept, 0)?;
        ensure!(drawn.is_empty(), "'{}' lacks the weights {}", file.path.display(), drawn.join(", "));
        Ok(())
    }
}

impl Profile {
    /// Write the profile to `path`, as a model file without a model: what [`load`](Profile::load) reads.
    pub fn save(&self, path: &Path) -> Result<()> {
        write(path, &serialize(&[], HashMap::from([("profile".to_string(), serde_json::to_string(self)?)]))?)
    }

    /// Read the profile of a file that [`save`](Profile::save), [`Model::save`] or a checkpoint of a run
    /// wrote: a model's and a checkpoint's is the profile the model was bound to.
    pub fn load(path: &Path) -> Result<Profile> {
        ModelFile::open(path)?.read("profile")
    }
}
