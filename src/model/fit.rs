//! What a run of training is told: settings by name, which Python's `fit`, presets and `rf.Checkpoint` take from here,
//! and beside them the devices it trains on and how much of its data it reads.

use anyhow::Result;
use burn::tensor::Device;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use crate::data::load::{SampleSize, threads};
use crate::nn::adam::{AdamSettings, DecayRules};
use crate::settings::{JsonSchema, Options, Validate, needs, parse};

/// How to train.
#[derive(Clone, Deserialize, JsonSchema, Validate)]
#[serde(default)]
#[garde(allow_unvalidated)]
pub struct Fit {
    /// Passes over the training data.
    #[garde(range(min = 1))]
    pub epochs: usize,
    /// Most optimizer steps in all.
    pub steps: Option<usize>,
    /// Rows per step.
    #[garde(range(min = 1))]
    pub batch_size: usize,
    /// Batches each device adds up before a step, each of ``batch_size`` rows. Left out, a fit on a card finds how many
    /// rows it trains at once, and adds them up to ``batch_size`` rows a step.
    #[garde(range(min = 1))]
    pub accumulate: Option<usize>,
    /// Rows each training row is shuffled among. 0 keeps the source's order.
    pub shuffle: usize,
    /// Decides the starting weights and the order of rows.
    pub seed: u64,
    #[serde(skip)]
    #[schemars(!skip, flatten)]
    pub optimizer: AdamSettings,
    #[serde(skip)]
    #[schemars(!skip, flatten)]
    pub decays: DecayRules,
    /// Weigh the gradients of the targets with UPGrad, so that no step works against any of them. Each step costs a
    /// pass per target in the batch.
    pub jacobian: bool,
    /// Threads that turn rows into what the model reads. A quarter of the cores, up to 4, by default.
    #[garde(range(min = 1))]
    pub workers: usize,
    /// Where the optimizer runs, and the first share of every step.
    #[serde(skip)]
    pub device: Device,
    /// More devices that each take a share of every step.
    #[serde(skip)]
    pub replicas: Vec<Device>,
    /// How much of each source a pass reads.
    #[serde(skip)]
    pub sample: SplitSamples,
    #[serde(skip)]
    pub checkpoint: Checkpoint,
}

impl Default for Fit {
    fn default() -> Self {
        Self {
            epochs: 8,
            steps: None,
            batch_size: 64,
            accumulate: None,
            shuffle: 16_384,
            seed: 0,
            optimizer: AdamSettings::default(),
            decays: DecayRules::default(),
            jacobian: false,
            workers: threads(),
            device: Device::flex(),
            replicas: Vec::new(),
            sample: SplitSamples::default(),
            checkpoint: Checkpoint::default(),
        }
    }
}

impl Fit {
    /// Read how to train from settings by name, those of the optimizer among them.
    pub fn read(given: &Options) -> Result<Self> {
        Ok(Self { optimizer: parse(given)?, decays: parse(given)?, ..parse(given)? })
    }
}

/// What a pass reads of the data it trains on and of the data it validates on.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SplitSamples {
    pub train: SampleSize,
    pub validate: SampleSize,
}

/// What a run saves, which weights it ends with, and when it stops: ``Model.fit(checkpoint=...)``.
///
/// ```python
/// model.fit(train, valid, checkpoint=rf.Checkpoint(keep="best", patience=3))
/// model.fit(train, checkpoint=rf.Checkpoint(path="runs/churn", every=500, resume=True))
/// ```
///
/// The second carries on from its last save when it is run again, so one command starts a run and restarts it.
#[derive(Clone, Debug, PartialEq, Deserialize, JsonSchema, Validate)]
#[serde(default, deny_unknown_fields)]
#[garde(allow_unvalidated)]
pub struct Checkpoint {
    /// A folder to save the run in: ``last.rf`` after every epoch, and ``best.rf`` at each better one. Each opens
    /// with ``rf.load`` as the model its run would predict with.
    #[schemars(extend("format" = "path"))]
    pub path: Option<PathBuf>,
    /// Also save ``last.rf`` every this many steps.
    #[garde(range(min = 1), custom(needs(self.path.is_some(), "path=, the folder the run is saved in")))]
    pub every: Option<usize>,
    /// Carry on from ``last.rf`` when the folder has one, as if the run had never stopped, and start afresh when it
    /// has none. The other settings have to be those of the run that saved it.
    #[garde(custom(needs(self.path.is_some(), "path=, the folder the run is saved in")))]
    pub resume: bool,
    /// The weights the run ends with: those of its last step, or of its best epoch.
    pub keep: Keep,
    /// What makes an epoch better: the ``validation`` loss, the training ``loss``, or a metric that the validation
    /// pass measures of a target, by its name in ``model.history``, such as ``.churn/validate.auc.content``.
    pub monitor: String,
    /// Whether ``monitor`` should go down or up. ``None`` is up for accuracy, AUROC, precision, recall, specificity,
    /// F1 and coverage, and down for anything else.
    pub mode: Option<Mode>,
    /// Stop after this many epochs without a better one. ``None`` runs every epoch.
    #[garde(range(min = 1))]
    pub patience: Option<usize>,
    /// The least change of ``monitor`` that counts as better.
    #[garde(range(min = 0.0))]
    pub min_delta: f64,
}

/// What an epoch is measured by unless a checkpoint says otherwise.
const VALIDATION: &str = "validation";

impl Default for Checkpoint {
    fn default() -> Self {
        Self {
            path: None,
            every: None,
            resume: false,
            keep: Keep::Last,
            monitor: VALIDATION.into(),
            mode: None,
            patience: None,
            min_delta: 0.0,
        }
    }
}

impl Checkpoint {
    /// Which way of [`monitor`](Self::monitor) is better.
    pub fn mode(&self) -> Mode {
        self.mode.unwrap_or_else(|| Mode::of(&self.monitor))
    }

    /// Whether a run looks for its best epoch: to end with it, to stop after it, or to save it where something measures
    /// one, as validation data does if the run has some.
    pub fn watches(&self, validates: bool) -> bool {
        let saves = self.path.is_some() && (validates || self.monitor != VALIDATION);
        self.keep == Keep::Best || self.patience.is_some() || saves
    }

    /// The file to carry on from, if the run is to resume and there is one.
    pub fn resumes(&self) -> Option<PathBuf> {
        self.path.as_ref().filter(|_| self.resume).map(|folder| folder.join(LAST)).filter(|last| last.exists())
    }
}

/// The run as it was last saved, in a checkpoint's folder, and as it was after its best epoch.
pub const LAST: &str = "last.rf";
pub const BEST: &str = "best.rf";

/// The weights a run ends with: those of its last step, or of its best epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Keep {
    Last,
    Best,
}

/// Which way of a watched number is better.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Min,
    Max,
}

impl Mode {
    /// Which way a number of this name gets better: up for a share of answers that are right, such as an accuracy
    /// or AUROC, and down for a loss, an error or anything else.
    pub fn of(monitor: &str) -> Self {
        const RISING: [&str; 7] = ["accuracy", "auc", "precision", "recall", "specificity", "f1", "coverage"];
        let key = monitor.rsplit('/').next().unwrap_or(monitor);
        if key.split(['.', '@']).any(|word| RISING.contains(&word)) { Self::Max } else { Self::Min }
    }

    pub fn better(self, value: f64, than: f64) -> bool {
        match self {
            Mode::Min => value < than,
            Mode::Max => value > than,
        }
    }
}
