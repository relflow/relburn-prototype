//! Periods: where a moment falls in its day, week, month and year, as points on circles.
//!
//! Each chosen calendar part of a moment is a sine and a cosine, read through one linear layer. A period cannot be
//! predicted.

use anyhow::{Result, ensure};
use arrow::array::timezone::Tz;
use arrow::datatypes::DataType as Arrow;
use burn::tensor::Tensor;
use chrono::{DateTime, Datelike, NaiveDateTime, Timelike, Utc};
use itertools::Itertools;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::TAU;
use strsim::levenshtein;
use strum::{EnumIter, IntoEnumIterator, IntoStaticStr};

use super::contract::{self, FieldBuilder, Fingerprint, Head, Kind};
use super::helpers::calendar::{moments, temporal};
use super::helpers::drift::{self, Drift};
use super::{Cells, Column, Encoded, Floats, LinearLayer, NoTensors, OnHost, Skipped};
use crate::settings::{JsonSchema, Validate};

/// Moments, by where they fall in the calendar.
pub struct Period;

/// A part of the calendar. It is read by any of three spellings: `"DayOfWeek"`, `"day-of-week"` or `"dayofweek"`.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq, Hash, JsonSchema, EnumIter, IntoStaticStr)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum CalendarPart {
    DayOfYear,
    WeekOfYear,
    MonthOfYear,
    DayOfMonth,
    WeekOfMonth,
    DayOfWeek,
    HourOfDay,
    MinuteOfHour,
    SecondOfMinute,
}

impl CalendarPart {
    /// The part a name spells, whatever its case and separators, or the closest name.
    fn spelled(name: &str) -> Result<CalendarPart, String> {
        let letters = |name: &str| -> String {
            name.chars().filter(char::is_ascii_alphanumeric).map(|letter| letter.to_ascii_lowercase()).collect()
        };
        let wanted = letters(name);
        if let Some(part) = CalendarPart::iter().find(|&part| letters(part.into()) == wanted) {
            return Ok(part);
        }
        let near = CalendarPart::iter().map(<&str>::from).min_by_key(|known| levenshtein(&letters(known), &wanted));
        let near = near.filter(|known| 3 * levenshtein(&letters(known), &wanted) <= known.len());
        Err(format!("unknown Period part '{name}'")
            + &near.map(|near| format!("; did you mean '{near}'?")).unwrap_or_default())
    }

    /// Where a moment falls in this part, and how many places the part has: days, months and weeks from one, hours,
    /// minutes and seconds from zero. Weeks begin on Sunday, so the first of a year or a month may be short.
    fn place(self, moment: NaiveDateTime) -> (u32, u32) {
        let weekday = moment.weekday().num_days_from_sunday();
        // The week of the period whose day `day` this is, from 0.
        let week = |day: u32| (day + (weekday + 371 - day) % 7) / 7 + 1;
        match self {
            CalendarPart::DayOfYear => (moment.ordinal(), 366),
            CalendarPart::WeekOfYear => (week(moment.ordinal0()), 54),
            CalendarPart::MonthOfYear => (moment.month(), 12),
            CalendarPart::DayOfMonth => (moment.day(), 31),
            CalendarPart::WeekOfMonth => (week(moment.day0()), 6),
            CalendarPart::DayOfWeek => (weekday, 7),
            CalendarPart::HourOfDay => (moment.hour(), 24),
            CalendarPart::MinuteOfHour => (moment.minute(), 60),
            CalendarPart::SecondOfMinute => (moment.second(), 60),
        }
    }

    /// The sine and cosine of a moment's place.
    fn circle(self, moment: NaiveDateTime) -> [f32; 2] {
        let (place, size) = self.place(moment);
        let angle = TAU * f64::from(place) / f64::from(size);
        [angle.sin() as f32, angle.cos() as f32]
    }
}

/// Where a moment falls in the calendar: each part a point on a circle, such as the hour of the day.
/// It cannot be predicted.
///
/// Name the parts in order, ``rf.Period("day_of_week", "hour_of_day")``, or as ``parts=``. A column holds
/// dates, timestamps or text. Text is ISO 8601, read as a duration reads it, such as ``2026-01-31``,
/// ``2026-01-31 09:30`` or ``2026-01-31T09:30:00.5+02:00``, and an offset turns it to UTC. A zoned
/// timestamp is read on its own wall clock.
#[derive(Clone, Deserialize, JsonSchema, Validate)]
#[serde(deny_unknown_fields)]
#[garde(allow_unvalidated)]
#[schemars(extend("positional" = "parts"))]
pub struct Settings {
    /// The calendar parts, from ``day_of_year`` down to ``second_of_minute``.
    parts: Vec<CalendarPart>,
}

impl<'de> Deserialize<'de> for CalendarPart {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        CalendarPart::spelled(&name).map_err(serde::de::Error::custom)
    }
}

impl Kind for Period {
    type Settings = Settings;
    type Learned = Learned;
    type Field = Field;

    const WANTS: &'static str = "dates, timestamps or text";

    fn accepts(column: &Arrow) -> bool {
        temporal(column)
    }

    fn arrow(_: &Settings) -> Arrow {
        Arrow::Utf8
    }

    fn check(Settings { parts }: &Settings) -> Result<()> {
        ensure!(!parts.is_empty(), "Period parts cannot be empty");
        ensure!(parts.iter().all_unique(), "Period parts must be unique");
        Ok(())
    }

    fn learn(_: &Settings, learned: &mut Learned, column: &Column) -> Result<Skipped> {
        let moments = clocks(column)?;
        for part in CalendarPart::iter() {
            let counts = learned.parts.entry(<&str>::from(part).into()).or_default();
            for &moment in &moments.content {
                let (place, size) = part.place(moment);
                counts.resize(size as usize + 1, 0);
                counts[place as usize] += 1;
            }
        }
        Ok(Skipped::from(&moments))
    }

    fn bind(Settings { parts }: Settings, _: Learned, builder: &mut FieldBuilder) -> Result<Field> {
        let calendar = builder.layers.project("calendar", 2 * parts.len(), builder.width);
        Ok(Field { parts, calendar })
    }
}

/// Each cell's moment on its own wall clock: a timestamp with a timezone is read in that zone.
fn clocks(column: &Column) -> Result<Encoded<Vec<NaiveDateTime>>> {
    let zone: Tz = match column.kind(0) {
        Arrow::Timestamp(_, Some(zone)) => zone.parse()?,
        _ => "UTC".parse()?,
    };
    let clocks =
        |moments: Vec<DateTime<Utc>>| moments.iter().map(|moment| moment.with_timezone(&zone).naive_local()).collect();
    Ok(Encoded::sort(moments(column, 0)?).map(clocks))
}

/// How many of a field's moments fell on each place of every part of the calendar, by the part's name, whichever parts
/// the field reads. The model reads none of it.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Learned {
    parts: BTreeMap<String, Vec<u64>>,
}

impl Fingerprint for Learned {
    fn merge(&mut self, other: Self) {
        for (name, counts) in other.parts {
            drift::add(self.parts.entry(name).or_default(), &counts);
        }
    }

    /// How far the moments moved in the part of the calendar where they moved most.
    fn drift(&self, current: &Self) -> Option<Drift> {
        let parts = self.parts.iter().filter_map(|(name, counts)| Some((name, counts, current.parts.get(name)?)));
        Drift::most(parts.map(|(name, own, theirs)| (name.as_str(), drift::counts(own, theirs))))
    }
}

crate::tensors! {
    /// The sine and cosine of each moment's place in every part, side by side.
    pub struct Input { circles: Floats }
}

/// A period field, ready to read.
pub struct Field {
    parts: Vec<CalendarPart>,
    /// One linear layer for every part, side by side. Their biases are in the state rows.
    calendar: LinearLayer,
}

impl Field {
    fn circles(&self, column: &Column) -> Result<Encoded<Floats>> {
        let circles = |moments: Vec<NaiveDateTime>| {
            let points = moments.iter().flat_map(|&moment| self.parts.iter().flat_map(move |part| part.circle(moment)));
            Floats { width: 2 * self.parts.len(), values: points.collect() }
        };
        Ok(clocks(column)?.map(circles))
    }
}

impl contract::Field for Field {
    type Input = Input;

    fn encode(&self, column: &Column, _: Option<&mut dyn RngCore>) -> Result<Encoded<Input<OnHost>>> {
        Ok(self.circles(column)?.map(|circles| Input { circles }))
    }

    fn embed(&self, cells: &Cells, Input { circles }: Input) -> Result<Tensor<2>> {
        cells.linear(&self.calendar, circles)
    }
}

impl Head for Field {
    const PREDICTS: bool = false;

    type Truth = NoTensors;
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, TimestampSecondArray};
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use rand_distr::{Distribution, StandardNormal};
    use std::sync::Arc;

    fn at(seconds: i64) -> NaiveDateTime {
        DateTime::from_timestamp(seconds, 0).unwrap().naive_utc()
    }

    #[test]
    fn parts_count_as_relflow_counts_them() {
        // Friday 2024-03-01 10:20:30: week 9 of a year whose first day is a Monday.
        let friday = at(1_709_288_430);
        let parts = [
            CalendarPart::DayOfYear,
            CalendarPart::WeekOfYear,
            CalendarPart::MonthOfYear,
            CalendarPart::DayOfMonth,
            CalendarPart::WeekOfMonth,
        ];
        assert_eq!(parts.map(|part| part.place(friday).0), [61, 9, 3, 1, 1]);
        let clock = [
            CalendarPart::DayOfWeek,
            CalendarPart::HourOfDay,
            CalendarPart::MinuteOfHour,
            CalendarPart::SecondOfMinute,
        ];
        assert_eq!(clock.map(|part| part.place(friday).0), [5, 10, 20, 30]);
        // Before the epoch, numpy floors.
        assert_eq!(CalendarPart::HourOfDay.place(at(-1)).0, 23);
    }

    /// `rows` moments of 2024: days drawn evenly, hours about two in the afternoon, and `later` hours on.
    fn drawn(rows: usize, seed: u64, later: i64) -> Vec<i64> {
        let mut random = StdRng::seed_from_u64(seed);
        let start = 1_704_067_200;
        (0..rows)
            .map(|_| {
                let day = random.random_range(0..366);
                let normal: f64 = StandardNormal.sample(&mut random);
                let hours = 14.0 + 2.0 * normal;
                start + day * 86_400 + (hours * 3600.0) as i64 + later * 3600
            })
            .collect()
    }

    /// What a profile learns of moments.
    fn learned(seconds: &[i64]) -> Learned {
        let array: ArrayRef = Arc::new(TimestampSecondArray::from(seconds.to_vec()));
        let mut learned = Learned::default();
        Period::learn(&Settings { parts: Vec::new() }, &mut learned, &Column::new("/at", &[array])).unwrap();
        learned
    }

    fn drifted(reference: &Learned, current: &Learned) -> Drift {
        reference.drift(current).unwrap()
    }

    #[test]
    fn a_profile_of_moments_sees_the_hour_move_and_no_other_part() {
        let reference = learned(&drawn(5000, 1, 0));
        // Each of nine parts passes what sampling gives it at most about one time in a hundred.
        let fresh = drifted(&reference, &learned(&drawn(5000, 2, 0)));
        assert!(fresh.score < 0.05, "{fresh:?}");
        let later = drifted(&reference, &learned(&drawn(5000, 2, 4)));
        assert!(later.score > 0.1 && later.measures["hour_of_day"] == later.score, "{later:?}");
        for part in ["day_of_year", "month_of_year", "day_of_week", "minute_of_hour", "second_of_minute"] {
            assert!(later.measures[part] < 0.05, "{part}: {later:?}");
        }
    }

    #[test]
    fn profiles_of_parts_of_moments_merge_into_the_profile_of_the_whole() {
        let seconds = drawn(3000, 3, 0);
        let whole = learned(&seconds);
        let (first, second) = seconds.split_at(1000);
        for (one, other) in [(first, second), (second, first)] {
            let mut merged = learned(one);
            merged.merge(learned(other));
            assert_eq!(serde_json::to_value(merged).unwrap(), serde_json::to_value(&whole).unwrap());
        }
    }
}
