//! What lies between a request's rows and its answer, and how many requests the model answers at once.

use actix_web::web;
use anyhow::{Context, Result, ensure};
use arrow::array::RecordBatch;
use std::sync::Arc;
use tokio::sync::Semaphore;

use crate::data::load::{BatchStep, Request};
use crate::model::predict::{Predicted, Predictor};
use crate::serve::Refusal;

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
}

impl Pipeline {
    /// Answer every row of a batch.
    pub fn run(&self, rows: RecordBatch) -> Result<Predicted> {
        let asked = rows.num_rows();
        let read = self.before.iter().try_fold(rows, |rows, step| step.apply(rows))?;
        ensure!(
            read.num_rows() == asked,
            "a preprocessor turned {asked} rows into {}. A request needs an answer for each of its rows",
            read.num_rows()
        );
        let mut columns = Vec::new();
        for (name, column) in &self.retain {
            let kept = read.column_by_name(column).cloned();
            let kept = kept.with_context(|| format!("the request has no column '{column}' to retain"))?;
            columns.push((name.clone(), kept, true));
        }
        let request = Request::new(&self.predictor.encoder, read)?;
        let Predicted { rows, faults } = self.predictor.answer(request)?;
        let predicted = rows.schema_ref().fields().iter().zip(rows.columns());
        columns.extend(predicted.map(|(field, column)| (field.name().clone(), column.clone(), true)));
        let rows = RecordBatch::try_from_iter_with_nullable(columns)?;
        let rows = self.after.iter().try_fold(rows, |rows, step| step.apply(rows))?;
        ensure!(rows.num_rows() == asked, "a postprocessor turned {asked} rows into {}", rows.num_rows());
        Ok(Predicted { rows, faults })
    }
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
    pipeline: Pipeline,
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
            batches.into_iter().map(|rows| pipeline.run(rows)).collect::<Result<Vec<_>>>()
        };
        // A data type or a step that panics takes no thread with it.
        let answered = web::block(answer).await.unwrap_or_else(|_| anyhow::bail!("the model failed on this request"));
        answered.map_err(|error| Refusal::Unpredictable(format!("{error:#}")))
    }
}
