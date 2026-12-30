//! Sources and processors, seen from Python. Record batches cross as Arrow, uncopied.

use anyhow::{Context, Result, anyhow};
use arrow::array::{RecordBatch, RecordBatchIterator, RecordBatchReader};
use arrow::datatypes::{Schema, SchemaRef};
use arrow::error::ArrowError;
use arrow::ffi_stream::FFI_ArrowArrayStream;
use arrow::pyarrow::{FromPyArrow, PyArrowType, Table, ToPyArrow};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyIterator};
use std::iter::once;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use super::unlocked;
use crate::connect::{self, BatchStream, Connector, Memory, Scan};
use crate::data::load::{self, BatchStep};

/// A Python function from one record batch to another, and the columns it reads if it said so.
pub struct BatchFunction {
    call: Py<PyAny>,
    fields: Option<Vec<String>>,
}

impl BatchStep for BatchFunction {
    fn apply(&self, batch: RecordBatch) -> Result<RecordBatch> {
        Python::attach(|py| {
            let batch = self.call.bind(py).call1((batch.to_pyarrow(py)?,))?;
            Ok(RecordBatch::from_pyarrow_bound(&batch)?)
        })
    }

    fn fields(&self) -> Option<Vec<String>> {
        self.fields.clone()
    }
}

/// Functions as steps, each given with the columns it reads or None.
pub fn steps(functions: Vec<(Py<PyAny>, Option<Vec<String>>)>) -> Vec<Arc<dyn BatchStep>> {
    functions.into_iter().map(|(call, fields)| Arc::new(BatchFunction { call, fields }) as Arc<dyn BatchStep>).collect()
}

/// A connector written in Python: an object with a `schema`, a number of `parts`, and `read(part, columns, rows)`,
/// which yields the batches of a part.
struct PythonConnector {
    connector: Py<PyAny>,
    schema: SchemaRef,
    parts: usize,
}

impl Connector for PythonConnector {
    fn schema(&self) -> Result<SchemaRef> {
        Ok(self.schema.clone())
    }

    fn parts(&self) -> Result<usize> {
        Ok(self.parts)
    }

    fn read(&self, part: usize, scan: &Scan) -> Result<BatchStream> {
        let fields = self.schema.fields().iter().filter(|field| scan.wants(&format!("/{}", field.name())));
        let schema = Arc::new(Schema::new(fields.cloned().collect::<Vec<_>>()));
        let columns: Vec<&str> = schema.fields().iter().map(|field| field.name().as_str()).collect();
        let batches = Python::attach(|py| -> PyResult<_> {
            Ok(self.connector.bind(py).call_method1("read", (part, columns, scan.rows))?.try_iter()?.unbind())
        })?;
        Ok(Box::new(PythonBatches { batches, schema }))
    }
}

/// Batches that Python yields. Each is asked for by itself, so that what Python raises is raised again as it is.
struct PythonBatches {
    batches: Py<PyIterator>,
    /// The columns wanted of them.
    schema: SchemaRef,
}

impl Iterator for PythonBatches {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        let next = Python::attach(|py| -> PyResult<_> {
            let batch = self.batches.bind(py).clone().next().transpose()?;
            batch.map(|batch| RecordBatch::from_pyarrow_bound(&batch)).transpose()
        });
        let batch = next.map_err(|error| ArrowError::ExternalError(Box::new(error))).transpose()?;
        Some(batch.and_then(|batch| {
            let columns = self.schema.fields().iter().map(|field| batch.schema().index_of(field.name()));
            batch.project(&columns.collect::<Result<Vec<_>, _>>()?)
        }))
    }
}

impl RecordBatchReader for PythonBatches {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

/// A file of Parquet or Arrow IPC that is written table by table.
#[pyclass(frozen, module = "relflow.native")]
pub struct Writer(Mutex<Option<connect::Writer>>);

impl Writer {
    fn held(&self) -> Result<MutexGuard<'_, Option<connect::Writer>>> {
        self.0.lock().map_err(|_| anyhow!("writing the file failed before"))
    }
}

#[pymethods]
impl Writer {
    /// Start the file at `path`, with the rows of the file `before` first if one is given.
    #[new]
    fn new(
        py: Python,
        path: PathBuf,
        schema: PyArrowType<Schema>,
        before: Option<PathBuf>,
        parquet: bool,
    ) -> PyResult<Self> {
        let writer = unlocked(py, || connect::Writer::create(&path, parquet, &schema.0, before.as_deref()))?;
        Ok(Self(Mutex::new(Some(writer))))
    }

    /// Write the rows of a table.
    fn write(&self, py: Python, table: PyArrowType<Table>) -> PyResult<()> {
        let (batches, _) = table.0.into_inner();
        unlocked(py, || {
            let mut held = self.held()?;
            let writer = held.as_mut().context("the file is closed")?;
            batches.iter().try_for_each(|batch| writer.write(batch))
        })
    }

    /// Finish the file.
    fn close(&self, py: Python) -> PyResult<()> {
        unlocked(py, || self.held()?.take().map_or(Ok(()), connect::Writer::close))
    }
}

/// Something that yields record batches, with the steps they pass through.
#[pyclass(frozen, module = "relflow.native")]
pub struct Source(pub load::Source);

impl Source {
    fn new(connector: Arc<dyn Connector>) -> Self {
        Self(load::Source::new(connector))
    }
}

#[pymethods]
impl Source {
    /// Parquet files on this machine.
    #[staticmethod]
    fn files(py: Python, paths: Vec<PathBuf>) -> PyResult<Self> {
        unlocked(py, || connect::files(&paths)).map(Self::new)
    }

    /// Parquet in object stores: files, folders and globs, by their URLs. `saved` are settings of the stores that the
    /// environment does not hold, by the names it has for them.
    #[staticmethod]
    fn remote(py: Python, urls: Vec<String>, saved: Vec<(String, String)>) -> PyResult<Self> {
        unlocked(py, || connect::remote(&urls, saved)).map(Self::new)
    }

    /// What a connector written in Python reads.
    #[staticmethod]
    fn python(connector: &Bound<PyAny>) -> PyResult<Self> {
        let schema = Arc::new(Schema::from_pyarrow_bound(&connector.getattr("schema")?)?);
        let parts = connector.getattr("parts")?.extract()?;
        Ok(Self::new(Arc::new(PythonConnector { connector: connector.clone().unbind(), schema, parts })))
    }

    /// The same source, read `readers` parts at once and `chunk` rows at a time where they are given.
    #[pyo3(signature = (readers=None, chunk=None))]
    fn reading(&self, readers: Option<usize>, chunk: Option<usize>) -> Self {
        Self(load::Source { readers, chunk, ..self.0.clone() })
    }

    /// Hold Arrow data. Each chunk is a part.
    #[staticmethod]
    fn hold(table: PyArrowType<Table>) -> Self {
        let (batches, schema) = table.0.into_inner();
        Self(load::Source::new(Arc::new(Memory { schema, batches })))
    }

    /// The same source with more steps.
    fn through(&self, functions: Vec<(Py<PyAny>, Option<Vec<String>>)>) -> Self {
        let mut source = self.0.clone();
        source.steps.extend(steps(functions));
        Self(source)
    }

    /// Columns before any step.
    fn schema(&self, py: Python) -> PyResult<PyArrowType<Schema>> {
        let schema = unlocked(py, || self.0.connector.schema())?;
        Ok(PyArrowType(schema.as_ref().clone()))
    }

    fn parts(&self, py: Python) -> PyResult<usize> {
        unlocked(py, || self.0.connector.parts())
    }

    /// Stream one part, before any step.
    #[pyo3(signature = (part, fields=None, rows=8192))]
    fn read(
        &self,
        py: Python,
        part: usize,
        fields: Option<Vec<String>>,
        rows: usize,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        let scan = Scan { fields, rows };
        Ok(PyArrowType(unlocked(py, || self.0.connector.read(part, &scan))?))
    }

    /// Every part, one after another and before any step, for whatever else reads Arrow.
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        // The schema is a wish that a producer need not grant.
        drop(requested_schema);
        let connector = self.0.connector.clone();
        let known = || Ok((connector.schema()?, connector.parts()?));
        let (schema, parts) = unlocked(py, known)?;
        let batches = (0..parts).flat_map(move |part| -> Box<dyn Iterator<Item = Result<_, ArrowError>> + Send> {
            match connector.read(part, &Scan::default()) {
                Ok(stream) => Box::new(stream),
                Err(error) => Box::new(once(Err(ArrowError::ExternalError(error.into())))),
            }
        });
        let stream = FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(batches, schema)));
        PyCapsule::new_with_value(py, stream, c"arrow_array_stream")
    }
}
