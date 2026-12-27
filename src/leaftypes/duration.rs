//! Durations: the time from one moment to another, read and predicted as a number.
//!
//! Once its two moments are subtracted a duration is a number, encoded, predicted and written by [`NumberField`].

use anyhow::{Result, bail, ensure};
use arrow::datatypes::{DataType as Arrow, TimeUnit};
use chrono::{DateTime, Utc};
use itertools::Itertools;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::contract::{FieldBuilder, Kind};
use super::helpers::calendar::{moment, moments, temporal};
use super::helpers::numbers::{NumberField, NumberStats, Numeric};
use super::helpers::objective::Objective;
use super::{Cell, Column, Encoded, Skipped};
use crate::schema::Granularity;
use crate::settings::{JsonSchema, Validate};

/// Elapsed time from a start to an end, in fixed units.
pub struct Duration;

/// Time from a start to an end, in fixed units, read and predicted as a number. Predicts a ``value``.
///
/// It reads dates, timestamps or ISO text: two columns, ``source=(start, end)``, or one column and a
/// declared ``start`` or ``end``. One column defaults to the one named like the field. The duration is
/// ``end - start`` in ``granularity`` units, negative when the end comes first. Two columns of timestamps
/// both have a timezone, or neither does. Text is read as a period reads it: an offset turns it to UTC, and
/// without one it counts as UTC. With ``delta=True``, a field in a branch reads one column, and each moment
/// ends a duration that starts at the moment of the record before it in its list:
///
/// ```python
/// tenure = rf.Duration(source="signup", end=datetime.date(2027, 1, 1))
/// wait = rf.Duration(source=("placed", "shipped"), granularity="hours")
/// since = rf.Duration(source=("../signup", "placed"))
/// gap = rf.Duration(source="placed", delta=True, granularity="hours")
/// ```
#[derive(Clone, Debug, Deserialize, JsonSchema, Validate)]
#[serde(deny_unknown_fields)]
#[garde(allow_unvalidated)]
pub struct Settings {
    /// A moment every record starts at, when only the end is read.
    #[serde(default)]
    start: Option<Endpoint>,
    /// A moment every record ends at, when only the start is read.
    #[serde(default)]
    end: Option<Endpoint>,
    /// The unit a duration counts.
    #[serde(default = "days")]
    granularity: Granularity,
    /// Measure each moment from the one in the record before it in its list, as the data holds the
    /// list, before it is cropped to its length. A record first in its list, or after a null record or
    /// moment, has no duration.
    #[serde(default)]
    delta: bool,
    /// The error a predicted duration is trained on. ``mae`` is absolute error on a signed log scale,
    /// with the absolute error in units beside it, and predicts a median. ``mse`` and ``huber`` are
    /// squared and Huber's error in units, and ``mse`` predicts a mean.
    #[serde(default)]
    objective: Objective,
}

fn days() -> Granularity {
    Granularity::Days
}

/// A declared moment. Python hands one over as text, or as a date or datetime: `{"type": "date", "value": text}`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(try_from = "Value", into = "String")]
#[schemars(extend("type" = ["string", "object"], "format" = "moment"))]
struct Endpoint(DateTime<Utc>);

impl TryFrom<Value> for Endpoint {
    type Error = anyhow::Error;

    fn try_from(given: Value) -> Result<Self> {
        match moment(given.get("value").unwrap_or(&given).as_str().unwrap_or_default()) {
            Cell::Known(moment) => Ok(Self(moment)),
            Cell::Mistake(why) => bail!("a declared start or end {why}"),
            _ => bail!("a declared start or end names no moment, got {given}"),
        }
    }
}

impl From<Endpoint> for String {
    fn from(Endpoint(moment): Endpoint) -> Self {
        moment.to_rfc3339()
    }
}

impl Kind for Duration {
    type Settings = Settings;
    type Learned = NumberStats;
    type Field = NumberField<Settings>;

    const WANTS: &'static str = "dates, timestamps or ISO text";

    fn accepts(column: &Arrow) -> bool {
        temporal(column)
    }

    /// Requests keep the type the model was trained on. This is for a column that was all null.
    fn arrow(_: &Settings) -> Arrow {
        Arrow::Timestamp(TimeUnit::Microsecond, None)
    }

    fn check(Settings { start, end, delta, .. }: &Settings) -> Result<()> {
        ensure!(
            !delta || start.is_none() && end.is_none(),
            "a duration with delta=True measures one column from the record before. Declare no start or end"
        );
        ensure!(
            start.is_none() || end.is_none(),
            "a declared start and end make a duration that never changes, which is not supported here. \
             Declare one of them and read the other from a column"
        );
        Ok(())
    }

    /// A start and an end, or one of them with the other declared, or with `delta` one column.
    fn sources(settings: &Settings, count: usize) -> Result<()> {
        if settings.delta {
            ensure!(count == 1, "a duration with delta=True reads one column, got {count}");
            return Ok(());
        }
        let declared = usize::from(settings.start.is_some()) + usize::from(settings.end.is_some());
        ensure!(
            count == 2 && declared == 0 || count == 1 && declared == 1,
            "a duration reads source=(start, end), or one column and a declared start or end. \
             It has {count} column(s) and {declared} declared moment(s)"
        );
        Ok(())
    }

    /// With `delta`, each moment is measured from the one in the record before.
    fn previous(settings: &Settings) -> bool {
        settings.delta
    }

    fn learn(settings: &Settings, learned: &mut NumberStats, column: &Column) -> Result<Skipped> {
        learned.learn(settings, None, column)
    }

    fn bind(settings: Settings, learned: NumberStats, builder: &mut FieldBuilder) -> Result<NumberField<Settings>> {
        let objective = settings.objective;
        Ok(NumberField::new(settings, learned, builder, objective, None))
    }
}

/// Whether a column's moments have a timezone, where its type says so. That of text does not.
fn zoned(kind: &Arrow) -> Option<bool> {
    match kind {
        Arrow::Timestamp(_, zone) => Some(zone.is_some()),
        Arrow::Date32 | Arrow::Date64 => Some(false),
        _ => None,
    }
}

impl Numeric for Settings {
    /// `end - start` of every cell in the granularity's units. A cell with a moment that cannot be read is a mistake,
    /// and one with a missing moment is missing.
    fn read(&self, column: &Column) -> Result<Encoded<Vec<f64>>> {
        ensure!(
            (0..column.sources.len()).filter_map(|source| zoned(column.kind(source))).all_equal(),
            "duration '{}' mixes timezone-aware and timezone-naive moments. Give both ends a timezone, or neither",
            column.address
        );
        let declared = |endpoint: &Endpoint| vec![Cell::Known(endpoint.0); column.cells()];
        let (starts, ends) = match (&self.start, &self.end) {
            (Some(start), _) => (declared(start), moments(column, 0)?),
            (_, Some(end)) => (moments(column, 0)?, declared(end)),
            _ => (moments(column, 0)?, moments(column, 1)?),
        };
        let elapsed = |(start, end): (Cell<DateTime<Utc>>, Cell<DateTime<Utc>>)| match (start, end) {
            (Cell::Known(start), Cell::Known(end)) => {
                Cell::Known((end - start).as_seconds_f64() / self.granularity.seconds())
            }
            (Cell::Mistake(why), _) | (_, Cell::Mistake(why)) => Cell::Mistake(why),
            _ => Cell::Missing,
        };
        Ok(Encoded::sort(starts.into_iter().zip(ends).map(elapsed)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, StringArray, TimestampNanosecondArray, TimestampSecondArray};
    use serde_json::json;
    use std::sync::Arc;

    fn read(options: Value, columns: Vec<ArrayRef>) -> Result<Encoded<Vec<f64>>> {
        let settings: Settings = serde_json::from_value(options)?;
        settings.read(&Column::new("/wait", &columns))
    }

    #[test]
    fn a_duration_is_the_time_between_two_columns_or_from_a_declared_moment() {
        let start: ArrayRef = Arc::new(TimestampSecondArray::from(vec![1_767_225_600, 1_767_225_600]));
        let end: ArrayRef =
            Arc::new(TimestampNanosecondArray::from(vec![1_767_229_200_000_000_000, 1_767_222_000_000_000_000]));
        let between = read(json!({"granularity": "minutes"}), vec![start.clone(), end.clone()]).unwrap();
        assert_eq!(between.content, [60.0, -60.0]);
        for start in [json!("2026-01-01"), json!({"type": "datetime", "value": "2026-01-01T02:00:00+02:00"})] {
            assert_eq!(
                read(json!({"start": start, "granularity": "hours"}), vec![end.clone()]).unwrap().content,
                [1.0, -1.0]
            );
        }
        let texts: ArrayRef = Arc::new(StringArray::from(vec!["2026-01-02T01:00+01:00", "NaT", "yesterday"]));
        let read_texts = read(json!({"end": "2026-01-03"}), vec![texts]).unwrap();
        assert_eq!((read_texts.content, read_texts.nulls, read_texts.others), (vec![1.0], vec![1], vec![2]));
        let zoned: ArrayRef = Arc::new(TimestampSecondArray::from(vec![0, 0]).with_timezone("UTC"));
        assert!(read(json!({}), vec![zoned, end]).unwrap_err().to_string().contains("mixes timezone-aware"));
        assert!(
            read(json!({"start": "today"}), vec![start]).unwrap_err().to_string().contains("a declared start or end")
        );
    }
}
