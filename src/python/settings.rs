//! Settings that Python gives by name. Python builds the classes of some from their schemas, those of tasks, training,
//! checkpoints and shapes, and has every setting checked here, so that a model's constructor, its methods, templates
//! and run files share one set of checks, and an error names the setting.

use anyhow::{Context, Result, bail};
use pyo3::prelude::*;
use serde::Deserialize;
use serde_json::json;

use super::raise;
use crate::data::load::SampleSize;
use crate::model::fit::{Checkpoint, Fit};
use crate::query::Query;
use crate::schema::policy::{Contrast, Forecast, Policy, Reconstruct};
use crate::schema::rules::Split;
use crate::schema::{BranchShape, Decoder, Granularity, Overflow};
use crate::settings::{Invalid, OneOrMany, Options, Validate, parse, readable, schema};

/// Settings that are only checked here: Python hands them on, or a declaration holds them.
#[expect(dead_code, reason = "reading a setting checks it")]
mod checked {
    use super::*;

    #[derive(Default, Deserialize, Validate)]
    #[serde(default)]
    #[garde(allow_unvalidated)]
    pub struct LeafSettings {
        predict: bool,
        #[garde(inner(custom(queries)))]
        source: Option<OneOrMany<String>>,
        active: bool,
        nullable: bool,
        description: Option<String>,
    }

    /// Refuse a field's sources if one is no query, or if there are none.
    fn queries(sources: &[String], _: &()) -> garde::Result {
        if sources.is_empty() {
            return Err(Invalid::new(
                "must name at least one column. Leave it out for the column named like the field",
            ));
        }
        sources.iter().try_for_each(|source| readable(Query::parse)(source, &()))
    }

    #[derive(Default, Deserialize, Validate)]
    #[serde(default)]
    #[garde(allow_unvalidated)]
    pub struct IndexSettings {
        granularity: Option<Granularity>,
        #[garde(inner(custom(readable(Query::parse))))]
        source: Option<String>,
        description: Option<String>,
    }

    /// What a branch, a model's own record or a preset is given beside its shape.
    #[derive(Default, Deserialize, Validate)]
    #[serde(default)]
    #[garde(allow_unvalidated)]
    pub struct BranchSettings {
        #[garde(inner(custom(readable(Query::single))))]
        source: Option<String>,
        #[garde(range(min = 1))]
        width: Option<usize>,
        #[garde(range(min = 1))]
        length: Option<usize>,
        overflow: Overflow,
        embed: bool,
    }

    /// What `predict`, `validate`, `test`, `profile` and `encode` take beside their data. Their defaults are Python's.
    #[derive(Default, Deserialize, Validate)]
    #[serde(default)]
    #[garde(allow_unvalidated)]
    pub struct PassSettings {
        #[garde(range(min = 1))]
        batch_size: Option<usize>,
        errors: Errors,
        format: Format,
        device: String,
        retain: Vec<String>,
        strata: Option<Split>,
        seed: u64,
        epoch: usize,
    }

    #[derive(Default, Deserialize, Validate)]
    #[serde(default)]
    #[garde(allow_unvalidated)]
    pub struct ServeSettings {
        host: String,
        port: u16,
        #[garde(range(min = 1))]
        threads: Option<usize>,
        #[garde(range(min = 1))]
        batch_size: Option<usize>,
        #[garde(range(min = 1))]
        queue: Option<usize>,
        retain: Vec<String>,
        strict: bool,
    }

    #[derive(Default, Deserialize, Validate)]
    #[serde(default)]
    #[garde(allow_unvalidated)]
    pub struct DataSettings {
        #[garde(custom(some_rows))]
        sample: SampleSize,
        #[garde(range(min = 1))]
        readers: Option<usize>,
        #[garde(range(min = 1))]
        chunk: Option<usize>,
    }

    /// Refuse a sample that reads no row, or more of each than there is.
    fn some_rows(sample: &SampleSize, _: &()) -> garde::Result {
        match *sample {
            SampleSize::Rows(0) => Err(Invalid::new("must be at least 1 row")),
            SampleSize::Share(share) if share <= 0.0 || share > 1.0 => {
                Err(Invalid::new(format!("must be a share of the rows above 0 and at most 1, got {share}")))
            }
            _ => Ok(()),
        }
    }

    /// What to do about a row with a value its field cannot read.
    #[derive(Default, Deserialize)]
    #[serde(rename_all = "lowercase")]
    enum Errors {
        #[default]
        Raise,
        Column,
    }

    /// The files predictions are written as.
    #[derive(Default, Deserialize)]
    #[serde(rename_all = "lowercase")]
    enum Format {
        #[default]
        Parquet,
        Ipc,
    }
}

/// What each group of settings that Python has a class of says of itself, by name, as JSON Schemas.
#[pyfunction]
pub fn describe_settings() -> String {
    let groups = json!({
        "reconstruct": schema::<Reconstruct>(),
        "forecast": schema::<Forecast>(),
        "contrast": schema::<Contrast>(),
        "training": schema::<Fit>(),
        "checkpoint": schema::<Checkpoint>(),
        "shape": schema::<BranchShape>(),
        "decoder": schema::<Decoder>(),
    });
    groups.to_string()
}

/// Check settings given as JSON by name: `what` they are of, and `who` takes them, which starts the error.
#[pyfunction]
pub fn check_settings(what: &str, who: &str, given: &str) -> PyResult<()> {
    let check = || -> Result<()> {
        let given: &Options = &serde_json::from_str(given).context("settings must be a JSON object")?;
        match what {
            "reconstruct" => parse::<Reconstruct>(given).map(drop),
            "forecast" => parse::<Forecast>(given).map(drop),
            "contrast" => parse::<Contrast>(given).map(drop),
            "policy" => parse::<Policy>(given).map(drop),
            "training" => Fit::read(given).map(drop),
            "checkpoint" => parse::<Checkpoint>(given).map(drop),
            "shape" => parse::<BranchShape>(given).map(drop),
            "decoder" => parse::<Decoder>(given).map(drop),
            "branch" => parse::<checked::BranchSettings>(given).map(drop),
            "leaf" => parse::<checked::LeafSettings>(given).map(drop),
            "index" => parse::<checked::IndexSettings>(given).map(drop),
            "pass" => parse::<checked::PassSettings>(given).map(drop),
            "serve" => parse::<checked::ServeSettings>(given).map(drop),
            "data" => parse::<checked::DataSettings>(given).map(drop),
            _ => bail!("no settings are called '{what}'"),
        }
    };
    check().with_context(|| who.to_string()).map_err(raise)
}
