//! What lies between a request's rows and its answer, and how many requests the model answers at once.

use actix_web::web;
use anyhow::{Context, Error, Result, anyhow, ensure};
use arrow::array::{ArrayRef, RecordBatch};
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use tokio::sync::Semaphore;

use crate::data::load::{BatchStep, Request};
use crate::model::predict::{Predicted, Predictor};
use crate::serve::Refusal;

/// Told of everything that fails and is no fault of a request.
pub type OnFailure = Arc<dyn Fn(Error) + Send + Sync>;

/// A model with the steps around it: everything between a request's rows and its answer.
#[derive(Clone)]
pub struct Pipeline {
    pub predictor: Arc<Predictor>,
    /// Steps rows pass through before the model reads them.
    pub before: Vec<Arc<dyn BatchStep>>,
    /// Steps predictions pass through, with the kept columns alongside.
    pub after: Vec<Arc<dyn BatchStep>>,
    /// Columns to carry along, each with the name it gets.
    pub retain: Vec<(String, String)>,
    /// relflow version that saved the model, sent with its predictions.
    pub version: Option<String>,
    pub report: OnFailure,
}

/// Columns by name, and that each may be null.
type NamedColumns = Vec<(String, ArrayRef, bool)>;

impl Pipeline {
    /// Answer every row of a batch.
    ///
    /// # Errors
    /// Where the rows cannot be read, by a preprocessor or by the model, the request is told why. What fails otherwise
    /// is the server's own doing: the request only hears that it failed, and [`OnFailure`] hears how.
    pub fn run(&self, rows: RecordBatch) -> Result<Predicted, Refusal> {
        let asked = rows.num_rows();
        let refused = |error: Error| Refusal::Unpredictable(format!("{error:#}"));
        let read = self.before.iter().try_fold(rows, |rows, step| step.apply(rows)).map_err(refused)?;
        ensure_rows("preprocessor", asked, &read).map_err(|error| self.failed(error))?;
        let (kept, request) = self.request(read).map_err(refused)?;
        self.answer(kept, request).map_err(|error| self.failed(error))
    }

    /// Report what went wrong in the server, for a request that is told no more than that.
    pub fn failed(&self, error: Error) -> Refusal {
        (self.report)(error);
        Refusal::Failed
    }

    /// The columns to carry along, and the rows as the model reads them.
    fn request(&self, read: RecordBatch) -> Result<(NamedColumns, Request)> {
        let mut kept = NamedColumns::new();
        for (name, column) in &self.retain {
            let found = read.column_by_name(column).cloned();
            let found = found.with_context(|| format!("the request has no column '{column}' to retain"))?;
            kept.push((name.clone(), found, true));
        }
        Ok((kept, Request::new(&self.predictor.encoder, read)?))
    }

    /// Predictions beside the columns to carry along, as the postprocessors make them.
    fn answer(&self, mut columns: NamedColumns, request: Request) -> Result<Predicted> {
        let Predicted { rows, faults } = self.predictor.answer(request)?;
        let predicted = rows.schema_ref().fields().iter().zip(rows.columns());
        columns.extend(predicted.map(|(field, column)| (field.name().clone(), column.clone(), true)));
        let made = RecordBatch::try_from_iter_with_nullable(columns)?;
        let made = self.after.iter().try_fold(made, |rows, step| step.apply(rows))?;
        ensure_rows("postprocessor", rows.num_rows(), &made)?;
        Ok(Predicted { rows: made, faults })
    }
}

/// A request needs an answer for each of its rows.
fn ensure_rows(step: &str, asked: usize, rows: &RecordBatch) -> Result<()> {
    ensure!(rows.num_rows() == asked, "a {step} turned the {asked} row(s) of a request into {}", rows.num_rows());
    Ok(())
}

/// How much is taken on at once.
#[derive(Clone, Debug)]
pub struct Limits {
    /// Requests that the model answers at once, each on a thread of its own.
    pub threads: usize,
    /// Most requests waiting for such a thread.
    pub queue: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self { threads: num_cpus::get_physical(), queue: 1024 }
    }
}

/// A model that answers on other threads than those that take the requests.
pub struct Workers {
    pub pipeline: Pipeline,
    limits: Limits,
    /// Threads, and room to wait for one, that no request has.
    free: Arc<Semaphore>,
    room: Arc<Semaphore>,
}

impl Workers {
    pub fn new(pipeline: Pipeline, limits: Limits) -> Result<Self> {
        ensure!(limits.threads > 0 && limits.queue > 0, "threads and queue must be positive");
        let free = Arc::new(Semaphore::new(limits.threads));
        let room = Arc::new(Semaphore::new(limits.threads + limits.queue));
        Ok(Self { pipeline, limits, free, room })
    }

    /// Requests waiting for a thread.
    pub fn waiting(&self) -> usize {
        (self.limits.queue + self.free.available_permits()).saturating_sub(self.room.available_permits())
    }

    /// Answer the rows of one request.
    pub async fn run(&self, batches: Vec<RecordBatch>) -> Result<Vec<Predicted>, Refusal> {
        let room = self.room.clone().try_acquire_owned().map_err(|_| Refusal::Busy)?;
        let free = self.free.clone().acquire_owned().await.expect("nobody closes it");
        let pipeline = self.pipeline.clone();
        let answer = move || {
            // Held until the model is done, even where the client went away.
            let _held = (room, free);
            let run = || batches.into_iter().map(|rows| pipeline.run(rows)).collect::<Result<Vec<_>, _>>();
            // A data type or a step that panics takes no thread with it.
            catch_unwind(AssertUnwindSafe(run)).unwrap_or_else(|panic| Err(pipeline.failed(said(&*panic))))
        };
        web::block(answer).await.unwrap_or(Err(Refusal::Failed))
    }
}

/// What a panic said.
fn said(panic: &(dyn Any + Send)) -> Error {
    let text = panic.downcast_ref::<String>().map(String::as_str).or_else(|| panic.downcast_ref::<&str>().copied());
    anyhow!("the model panicked: {}", text.unwrap_or("it did not say why"))
}
