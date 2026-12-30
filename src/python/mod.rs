//! The Python module. It hands Arrow data and Python plugins to the core, and keeps no logic of its
//! own: what a field or a source means is decided in Python or in the core, never here.

mod connect;
mod model;
mod profile;
#[cfg(feature = "serve")]
mod serve;
mod settings;
mod types;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::settings::mistyped;

/// Batches allocate on many threads at once.
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Work without Python's lock, so that its other threads run meanwhile, and raise what goes wrong.
fn unlocked<T: Send>(py: Python, work: impl FnOnce() -> anyhow::Result<T> + Send) -> PyResult<T> {
    py.detach(work).map_err(raise)
}

/// As JSON, for the package to read.
fn json(value: &impl serde::Serialize) -> PyResult<String> {
    serde_json::to_string(value).map_err(|error| raise(error.into()))
}

/// Raise what Python raised, or a ValueError that tells the whole chain of causes. A setting of a wrong type is a
/// TypeError. What a Group override refuses is a RuntimeError. Running out of the card's memory is a
/// MemoryError, which a caller can catch to try fewer rows at once.
fn raise(error: anyhow::Error) -> PyErr {
    let causes: Vec<String> = error.chain().map(ToString::to_string).collect();
    if error.downcast_ref::<crate::model::Overridden>().is_some() {
        return pyo3::exceptions::PyRuntimeError::new_err(causes.join(": "));
    }
    if error.chain().any(mistyped) {
        return PyTypeError::new_err(causes.join(": "));
    }
    // The causes before it say what was being done, and how to do it in less memory.
    if let Some(at) = error.chain().position(|cause| cause.is::<crate::nn::read::OutOfMemory>()) {
        return Python::attach(|py| {
            let raised = pyo3::exceptions::PyMemoryError::new_err(causes[at].clone());
            causes[..at].iter().for_each(|note| drop(raised.value(py).call_method1("add_note", (note,))));
            raised
        });
    }
    // What Python raised, even inside a stream's error, is raised again. The causes before it say what was
    // being done, unless they only repeat it.
    let Some(at) = error.chain().position(|cause| cause.is::<PyErr>()) else {
        return PyValueError::new_err(causes.join(": "));
    };
    Python::attach(|py| {
        let raised =
            error.chain().nth(at).and_then(|cause| cause.downcast_ref::<PyErr>()).map(|raised| raised.clone_ref(py));
        let raised = raised.unwrap_or_else(|| PyValueError::new_err(causes.join(": ")));
        let notes = causes[..at].iter().filter(|note| !note.contains(&causes[at]));
        notes.for_each(|note| drop(raised.value(py).call_method1("add_note", (note,))));
        raised
    })
}

#[pymodule]
fn native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<connect::Source>()?;
    module.add_class::<connect::Writer>()?;
    module.add_class::<model::Model>()?;
    module.add_class::<model::Predictor>()?;
    module.add_class::<model::Predictions>()?;
    module.add_class::<profile::Profile>()?;
    #[cfg(feature = "serve")]
    module.add_class::<serve::Server>()?;
    module.add_function(wrap_pyfunction!(types::describe, module)?)?;
    module.add_function(wrap_pyfunction!(types::check, module)?)?;
    module.add_function(wrap_pyfunction!(model::settle_device, module)?)?;
    module.add_function(wrap_pyfunction!(settings::check_settings, module)?)?;
    module.add_function(wrap_pyfunction!(settings::describe_settings, module)?)?;
    module.add("__version__", crate::version())
}
