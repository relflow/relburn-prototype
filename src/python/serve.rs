//! The server from Python. Processors take the interpreter only while they run.

use anyhow::{Error, Result};
use arrow::datatypes::Schema;
use arrow::pyarrow::PyArrowType;
use pyo3::prelude::*;
use std::sync::{Arc, Mutex, MutexGuard};

use super::connect::steps;
use super::model::Predictor;
use super::{raise, unlocked};
use crate::serve::workers::{Limits, OnFailure, Pipeline};
use crate::serve::{self, ServerOptions};

#[pyclass(frozen, module = "relflow.native")]
pub struct Server(Mutex<serve::Server>);

impl Server {
    fn held(&self) -> MutexGuard<'_, serve::Server> {
        self.0.lock().unwrap_or_else(|lock| lock.into_inner())
    }
}

#[pymethods]
impl Server {
    /// Start serving. `before` and `after` are functions from one record batch to another, `retain`
    /// pairs names with the columns they carry along, `report` is called with every exception that is no fault of a
    /// request, and `version` is the one that saved the model.
    #[new]
    #[pyo3(signature = (
        predictor, columns, *, before, after, retain, report, address, threads, queue, strict, version=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python,
        predictor: &Predictor,
        columns: PyArrowType<Schema>,
        before: Vec<Py<PyAny>>,
        after: Vec<Py<PyAny>>,
        retain: Vec<(String, String)>,
        report: Py<PyAny>,
        address: String,
        threads: Option<usize>,
        queue: usize,
        strict: bool,
        version: Option<String>,
    ) -> PyResult<Self> {
        let [before, after] = [before, after].map(|calls| steps(calls.into_iter().map(|call| (call, None)).collect()));
        let report: OnFailure = Arc::new(move |error: Error| {
            Python::attach(|py| {
                if let Err(raised) = report.call1(py, (raise(error).into_value(py),)) {
                    raised.print(py);
                }
            });
        });
        let pipeline = Pipeline { predictor: predictor.0.clone(), before, after, retain, version, report };
        let limits = Limits { threads: threads.unwrap_or(Limits::default().threads), queue };
        let start = || -> Result<_> {
            serve::Server::start(&pipeline, &columns.0, ServerOptions { address, limits, strict, signals: false })
        };
        Ok(Self(Mutex::new(unlocked(py, start)?)))
    }

    /// Host and port it listens on.
    #[getter]
    fn address(&self) -> String {
        self.held().address.to_string()
    }

    #[getter]
    fn running(&self) -> bool {
        self.held().is_running()
    }

    /// Finish the requests at hand, then stop.
    fn stop(&self, py: Python) -> PyResult<()> {
        unlocked(py, || self.held().stop())
    }
}
