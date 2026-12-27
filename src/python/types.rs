//! Data types as Python sees them: which there are, what each says of itself, and whether a field's options suit it.

use anyhow::{Context, Result};
use pyo3::prelude::*;
use std::collections::BTreeMap;

use crate::leaftypes::{self, Options};
use crate::settings::Schema;

/// Every data type known, with what it is and the options its fields take, as JSON.
#[pyfunction]
pub fn describe() -> PyResult<String> {
    let described: BTreeMap<String, Schema> = leaftypes::names()
        .into_iter()
        .filter_map(|name| Some((name.clone(), leaftypes::find(&name, "").ok()?.describe())))
        .collect();
    super::json(&described)
}

/// Check a field's options, given as JSON, and how many columns it reads, as building a model does. An error starts
/// with `who` takes them.
#[pyfunction]
pub fn check(kind: &str, who: &str, options: &str, sources: usize) -> PyResult<()> {
    let checked = || -> Result<()> {
        let options: Options = serde_json::from_str(options).context("options must be a JSON object")?;
        let data = leaftypes::find(kind, "")?;
        data.check(&options)?;
        data.sources(&options, sources)
    };
    checked().with_context(|| who.to_string()).map_err(super::raise)
}
