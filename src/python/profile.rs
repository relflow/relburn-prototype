//! Profiles from Python: what a pass over some data measured of a model's fields, to keep, merge,
//! compare and hand to another model. The interpreter is free while Rust works.

use pyo3::prelude::*;
use std::path::PathBuf;
use std::sync::Arc;

use super::{json, raise, unlocked};
use crate::data::profile;

/// What one pass over some data measured of a model's fields and lists.
#[pyclass(name = "Profile", module = "relflow.native", frozen)]
pub struct Profile(pub Arc<profile::Profile>);

#[pymethods]
impl Profile {
    /// The profile as JSON.
    fn json(&self) -> PyResult<String> {
        json(&*self.0)
    }

    /// The profile that [`json`](Profile::json) wrote.
    #[staticmethod]
    fn parse(text: &str) -> PyResult<Self> {
        let profile: profile::Profile = serde_json::from_str(text).map_err(|error| raise(error.into()))?;
        Ok(Self(Arc::new(profile)))
    }

    /// Rows read.
    #[getter]
    fn rows(&self) -> u64 {
        self.0.rows
    }

    /// How many places each branch's lists held before they were cut, at each of `ranks` from 0 to 1, the
    /// root's first: none for a branch no list of which was read.
    fn lengths(&self, ranks: Vec<f64>) -> Vec<Vec<Option<f64>>> {
        self.0.lists.iter().map(|lists| lists.lengths.quantile(&ranks)).collect()
    }

    /// Write the profile to a file of its own.
    fn save(&self, py: Python, path: PathBuf) -> PyResult<()> {
        unlocked(py, || self.0.save(&path))
    }

    /// Read the profile of a file that a profile, a model or a checkpoint wrote.
    #[staticmethod]
    fn load(py: Python, path: PathBuf) -> PyResult<Self> {
        let profile = unlocked(py, || profile::Profile::load(&path))?;
        Ok(Self(Arc::new(profile)))
    }

    /// This profile and `other`, a profile of other rows of the same fields, as one.
    fn merge(&self, py: Python, other: &Profile) -> PyResult<Self> {
        let merged = py.detach(|| {
            let mut merged = (*self.0).clone();
            merged.merge(&other.0)?;
            Ok(merged)
        });
        Ok(Self(Arc::new(merged.map_err(raise)?)))
    }

    /// How far this profile's data moved from `reference`'s, as a JSON list of rows.
    fn drift(&self, py: Python, reference: &Profile) -> PyResult<String> {
        let found = py.detach(|| Ok(serde_json::to_string(&self.0.drift(&reference.0)?)?));
        found.map_err(raise)
    }

    fn __eq__(&self, other: &Profile) -> bool {
        *self.0 == *other.0
    }
}
