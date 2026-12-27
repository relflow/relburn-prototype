//! Moments, alike for Duration and Period: dates, timestamps and text of ISO 8601.

use anyhow::Result;
use arrow::array::{Array, AsArray};
use arrow::compute::kernels::cast_utils::string_to_datetime;
use arrow::datatypes::{DataType as Arrow, TimeUnit, TimestampMicrosecondType};
use chrono::{DateTime, Utc};

use crate::leaftypes::{Cell, Column};

/// Whether [`moments`] can read a column of this Arrow type.
pub(crate) fn temporal(kind: &Arrow) -> bool {
    match kind {
        Arrow::Dictionary(_, value) => temporal(value),
        Arrow::Null | Arrow::Date32 | Arrow::Date64 | Arrow::Timestamp(..) => true,
        kind => kind.is_string(),
    }
}

/// The moment of every cell of a source, to the microsecond. One that names no timezone counts as UTC.
pub(crate) fn moments(column: &Column, source: usize) -> Result<Vec<Cell<DateTime<Utc>>>> {
    if column.kind(source).is_string() {
        return Ok(column.texts(source)?.iter().flatten().map(moment).collect());
    }
    let moments = column.cast(source, &Arrow::Timestamp(TimeUnit::Microsecond, None))?;
    let moments = moments.as_primitive::<TimestampMicrosecondType>();
    let cell = |at: usize| match moments.is_valid(at).then(|| moments.value_as_datetime(at)).flatten() {
        Some(moment) => Cell::Known(moment.and_utc()),
        None => Cell::Mistake("holds a time too far from 1970 to count in microseconds".into()),
    };
    Ok((0..moments.len()).map(cell).collect())
}

/// The moment that ISO 8601 text tells, as Arrow reads it, such as `2026-01-31`, `2026-01-31 09:30` or
/// `2026-01-31T09:30:00.5+02:00`. Blank text and `NaT` are missing.
pub(crate) fn moment(text: &str) -> Cell<DateTime<Utc>> {
    let text = text.trim();
    if text.is_empty() || text.eq_ignore_ascii_case("nat") {
        return Cell::Missing;
    }
    match string_to_datetime(&Utc, text) {
        Ok(moment) => Cell::Known(moment),
        Err(_) => Cell::Mistake(format!(
            "holds '{text}', which is not an ISO 8601 time, such as 2026-01-31 or 2026-01-31T09:30:00+02:00"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, Date32Array, StringArray, TimestampMillisecondArray, TimestampSecondArray};
    use std::sync::Arc;

    fn read(values: ArrayRef) -> Vec<Cell<i64>> {
        let seconds = |cell| match cell {
            Cell::Known(moment) => Cell::Known(DateTime::timestamp(&moment)),
            Cell::Missing => Cell::Missing,
            _ => Cell::Other,
        };
        moments(&Column::new("/at", &[values]), 0).unwrap().into_iter().map(seconds).collect()
    }

    #[test]
    fn dates_timestamps_and_text_tell_the_same_moment() {
        let (midnight, noon) = (1_767_225_600, 1_767_268_800);
        assert_eq!(read(Arc::new(Date32Array::from(vec![20_454]))), [Cell::Known(midnight)]);
        assert_eq!(read(Arc::new(TimestampSecondArray::from(vec![noon]))), [Cell::Known(noon)]);
        let zoned = TimestampMillisecondArray::from(vec![1000 * noon]).with_timezone("Europe/Amsterdam");
        assert_eq!(read(Arc::new(zoned)), [Cell::Known(noon)], "an instant, whatever clock it is read on");
        let texts = ["2026-01-01T12:00:00Z", " 2026-01-01 14:00+02 ", "2026-01-01T12:00"];
        assert_eq!(read(Arc::new(StringArray::from(texts.to_vec()))), vec![Cell::Known(noon); 3]);
    }

    #[test]
    fn blank_text_and_nat_are_missing_and_other_text_is_a_mistake() {
        let texts = ["", "  ", "NaT", " nat ", "today", "2026", "2026-02-30", "2026-01-01T06"];
        let [missing, mistake] = [Cell::Missing, Cell::Other];
        let read = read(Arc::new(StringArray::from(texts.to_vec())));
        assert!(
            read[..4].iter().all(|cell| *cell == missing) && read[4..].iter().all(|cell| *cell == mistake),
            "{read:?}"
        );
        assert_eq!(self::read(Arc::new(TimestampSecondArray::from(vec![i64::MAX]))), [mistake]);
    }
}
