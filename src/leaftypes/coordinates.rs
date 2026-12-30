//! Coordinates: a latitude and a longitude, read and predicted on a sphere.
//!
//! A position is embedded as its unit vector, so the date line is no edge, and predicted as a direction from the centre
//! of the training positions, scaled by their spread.

use anyhow::{Result, ensure};
use arrow::array::{ArrayRef, AsArray, FixedSizeListArray, Float64Array};
use arrow::datatypes::{DataType as Arrow, Field as ArrowField, Float64Type};
use burn::tensor::Tensor;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use super::contract::{self, FieldBuilder, Fingerprint, Head, Kind};
use super::helpers::digest::Digest;
use super::helpers::drift::{self, Drift};
use super::helpers::errors;
use super::helpers::moments::Moments;
use super::{Cell, Cells, Column, Encoded, Floats, LinearLayer, OnHost, Skipped, Sums, Written};
use crate::nn::ops;
use crate::settings::{JsonSchema, Validate};

/// The Earth's mean radius, in metres.
const EARTH: f64 = 6_371_009.0;

/// A place on Earth, in degrees.
pub struct Coordinates;

/// A place on Earth: a latitude within ±90 degrees and a longitude within ±180. Predicts a
/// ``value``, ``[latitude, longitude]``.
///
/// It reads one column of ``[latitude, longitude]`` pairs, or ``source=(latitude, longitude)``. A
/// pair with a missing half is missing, and one with a NaN or an infinity is not a measurement.
/// Predictions are scored by the angle between them and the truth, so the date line is no edge.
#[derive(Deserialize, JsonSchema, Validate)]
#[serde(deny_unknown_fields)]
pub struct Settings {}

impl Kind for Coordinates {
    type Settings = Settings;
    type Learned = Learned;
    type Field = Field;

    const WANTS: &'static str = "[latitude, longitude] pairs, or a latitude and a longitude column of numbers";

    fn accepts(column: &Arrow) -> bool {
        let number = |kind: &Arrow| kind.is_integer() || kind.is_floating() || *kind == Arrow::Null;
        match column {
            Arrow::Dictionary(_, values) => number(values),
            Arrow::List(item) | Arrow::LargeList(item) | Arrow::FixedSizeList(item, _) => number(item.data_type()),
            column => number(column),
        }
    }

    fn arrow(_: &Settings) -> Arrow {
        Arrow::List(Arc::new(ArrowField::new("item", Arrow::Float64, true)))
    }

    /// One column of pairs, or a latitude column and a longitude column.
    fn sources(_: &Settings, count: usize) -> Result<()> {
        ensure!(
            (1..=2).contains(&count),
            "it reads one column of pairs, or a latitude column and a longitude column, got {count} columns"
        );
        Ok(())
    }

    fn learn(_: &Settings, learned: &mut Learned, column: &Column) -> Result<Skipped> {
        let read = read(column)?;
        let units: Vec<[f64; 3]> = read.content.iter().copied().map(unit).collect();
        for (axis, moments) in learned.axes.iter_mut().enumerate() {
            moments.learn(&units.iter().map(|unit| unit[axis]).collect::<Vec<_>>());
        }
        let (latitudes, longitudes): (Vec<f64>, Vec<f64>) =
            read.content.iter().map(|&[one, other]| (one, other)).unzip();
        learned.latitudes.update(&latitudes);
        learned.longitudes.update(&longitudes);
        Ok(Skipped::from(&read))
    }

    fn bind(_: Settings, learned: Learned, builder: &mut FieldBuilder) -> Result<Field> {
        builder.head.output = vec![ArrowField::new("value", Arrow::FixedSizeList(item(), 2), true)].into();
        Ok(Field {
            center: learned.center(),
            scale: learned.scale(),
            project: builder.layers.linear("project", 3, builder.width),
            value: builder.head.layers.linear("value", builder.width, 3),
        })
    }
}

/// One half of a predicted position.
fn item() -> Arc<ArrowField> {
    Arc::new(ArrowField::new("item", Arrow::Float64, false))
}

/// What a profile learned of a field's positions.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Learned {
    /// How each axis of their unit vectors spreads, which the model reads.
    axes: [Moments; 3],
    latitudes: Digest,
    longitudes: Digest,
}

impl Learned {
    /// The mean unit vector, or a point on the equator when the positions cancel out.
    fn center(&self) -> [f64; 3] {
        let center = self.axes.map(|axis| axis.mean);
        if center.iter().all(|axis| axis.abs() < 1e-12) { [1.0, 0.0, 0.0] } else { center }
    }

    /// One scale for all three axes, which keeps the sphere round near a narrow cluster.
    fn scale(&self) -> f64 {
        self.axes.iter().map(|axis| axis.var).sum::<f64>().sqrt().max(1e-9)
    }
}

impl Fingerprint for Learned {
    fn merge(&mut self, other: Self) {
        self.axes.iter_mut().zip(&other.axes).for_each(|(own, theirs)| own.merge(theirs));
        self.latitudes.merge(&other.latitudes);
        self.longitudes.merge(&other.longitudes);
    }

    /// How far the latitudes or the longitudes moved, whichever is more.
    fn drift(&self, current: &Self) -> Option<Drift> {
        Drift::most([
            ("latitudes", drift::numbers(&self.latitudes, &current.latitudes)),
            ("longitudes", drift::numbers(&self.longitudes, &current.longitudes)),
        ])
    }
}

/// A latitude and a longitude in degrees as a point on the unit sphere.
fn unit(position: [f64; 2]) -> [f64; 3] {
    let [latitude, longitude] = position.map(f64::to_radians);
    [latitude.cos() * longitude.cos(), latitude.cos() * longitude.sin(), latitude.sin()]
}

/// The latitude and longitude of every cell, in degrees, from one column of pairs or from two columns.
fn read(column: &Column) -> Result<Encoded<Vec<[f64; 2]>>> {
    if column.sources.len() == 2 {
        let (latitudes, longitudes) = (column.numbers(0)?, column.numbers(1)?);
        return Ok(Encoded::sort(latitudes.iter().zip(&longitudes).map(|(one, other)| position(one, other))));
    }
    let pair = |pair: ArrayRef| match pair.as_primitive::<Float64Type>().iter().collect::<Vec<_>>()[..] {
        [latitude, longitude] => position(latitude, longitude),
        _ => Cell::Mistake("is not a [latitude, longitude] pair".into()),
    };
    Ok(Encoded::sort(column.lists(0, &Arrow::Float64)?.iter().flatten().map(pair)))
}

/// Two halves as a position, or why they are none.
fn position(latitude: Option<f64>, longitude: Option<f64>) -> Cell<[f64; 2]> {
    for (half, name, limit) in [(latitude, "latitude", 90.0), (longitude, "longitude", 180.0)] {
        if let Some(value) = half.filter(|value| value.is_finite() && value.abs() > limit) {
            return Cell::Mistake(format!("has {name} {value}, beyond ±{limit} degrees"));
        }
    }
    match (latitude, longitude) {
        (Some(latitude), Some(longitude)) if (latitude + longitude).is_finite() => Cell::Known([latitude, longitude]),
        (Some(_), Some(_)) => Cell::Other,
        _ => Cell::Missing,
    }
}

crate::tensors! {
    /// Each position as a point on the unit sphere.
    pub struct Input { unit: Floats }

    /// Each true position, as a point on the unit sphere.
    pub struct Truth { unit: Floats }
}

/// A coordinates field, ready to encode and predict.
pub struct Field {
    /// The centre of the training positions, and the scale of their spread.
    center: [f64; 3],
    scale: f64,
    /// Reads a unit vector.
    project: LinearLayer,
    /// Reads the predicted direction.
    value: LinearLayer,
}

impl Field {
    /// The great-circle angle between each predicted position and the true one, in radians. It has a gradient of zero
    /// where the two are the same, which a square root by itself has not.
    fn angles(&self, Truth { unit }: Truth, direction: Tensor<2>) -> Tensor<2> {
        let center = Tensor::<1>::from_floats(self.center.map(|axis| axis as f32), &direction.device());
        let direction = direction * self.scale as f32 + center.unsqueeze_dim(0);
        let predicted = direction.clone() / direction.square().sum_dim(1).sqrt();
        let cross = predicted.clone().cross(unit.clone(), 1);
        let sine = cross.square().sum_dim(1).clamp_min(f32::MIN_POSITIVE).sqrt();
        let cosine = (predicted * unit).sum_dim(1);
        sine.atan2(cosine)
    }

    /// A predicted direction as degrees of latitude and longitude, turned in float64.
    fn degrees(&self, direction: &[f32]) -> [f64; 2] {
        let [mut x, y, z] = [0, 1, 2].map(|axis| self.center[axis] + self.scale * f64::from(direction[axis]));
        if x == 0.0 && y == 0.0 {
            x = 1e-15;
        }
        [z.atan2(x.hypot(y)), y.atan2(x)].map(f64::to_degrees)
    }
}

/// The positions of a column, three values to each.
fn units(column: &Column) -> Result<Encoded<Floats>> {
    let units = |positions: Vec<[f64; 2]>| positions.into_iter().flat_map(unit).map(|axis| axis as f32).collect();
    Ok(read(column)?.map(|positions| Floats { width: 3, values: units(positions) }))
}

impl contract::Field for Field {
    type Input = Input;

    fn encode(&self, column: &Column, _: Option<&mut dyn RngCore>) -> Result<Encoded<Input<OnHost>>> {
        Ok(units(column)?.map(|unit| Input { unit }))
    }

    fn embed(&self, cells: &Cells, Input { unit }: Input) -> Result<Tensor<2>> {
        Ok(ops::gelu(cells.linear(&self.project, unit)?))
    }
}

impl Head for Field {
    type Truth = Truth;

    fn truth(&self, column: &Column) -> Result<Encoded<Truth<OnHost>>> {
        Ok(units(column)?.map(|unit| Truth { unit }))
    }

    fn decode(&self, cells: &Cells, pooled: Tensor<2>) -> Result<Tensor<2>> {
        cells.linear(&self.value, pooled)
    }

    /// The great-circle angle to the truth, in units of the spread.
    fn loss(&self, truth: Truth, answer: Tensor<2>) -> Tensor<1> {
        self.angles(truth, answer).mean() / self.scale as f32
    }

    /// Angles between the places decoded and the true ones, also where a cell is likeliest to hold no value.
    fn tally(&self, truth: Truth, answer: Tensor<2>) -> Option<Tensor<1>> {
        Some(errors::tally(self.angles(truth, answer)))
    }

    /// Distances along the ground, in metres.
    fn metrics(&self, sums: &Sums) -> Vec<(String, f64)> {
        errors::metrics(sums, sums.cells, EARTH)
    }

    /// `[latitude, longitude]`, or zeros for a cell likeliest to hold no value.
    fn write(&self, direction: Floats, cells: &Written) -> Result<Vec<ArrayRef>> {
        let places = direction.values.chunks(3).zip(cells.valued());
        let degrees = places.flat_map(|(direction, valued)| if valued { self.degrees(direction) } else { [0.0, 0.0] });
        let values = Arc::new(Float64Array::from_iter_values(degrees));
        Ok(vec![Arc::new(FixedSizeListArray::try_new(item(), 2, values, None)?)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::ListArray;
    use arrow::datatypes::Float64Type;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, StandardNormal};

    fn read_pairs(pairs: Vec<Option<Vec<Option<f64>>>>) -> Encoded<Vec<[f64; 2]>> {
        let array: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Float64Type, _, _>(pairs));
        read(&Column::new("/at", &[array])).unwrap()
    }

    #[test]
    fn a_pair_is_a_position_missing_no_measurement_or_a_mistake() {
        let read = read_pairs(vec![
            Some(vec![Some(51.5), Some(-0.1)]),
            Some(vec![Some(1.0), None]),
            Some(vec![Some(f64::NAN), Some(0.0)]),
            Some(vec![Some(91.0), Some(0.0)]),
            Some(vec![Some(0.0), Some(-181.0)]),
            Some(vec![Some(1.0)]),
            Some(vec![Some(91.0), None]),
            Some(vec![Some(-90.0), Some(180.0)]),
        ]);
        assert_eq!((read.cells, read.nulls, read.others), (Some(vec![0, 7]), vec![1], vec![2, 3, 4, 5, 6]));
        let faulted: Vec<_> = read.faults.iter().map(|(cell, _)| *cell).collect();
        assert_eq!(faulted, vec![3, 4, 5, 6]);
    }

    #[test]
    fn a_direction_turns_into_degrees_across_the_date_line() {
        let centred = |axes: [f64; 3]| {
            let learned = Learned { axes: axes.map(|mean| Moments { count: 1, mean, var: 0.0 }), ..Learned::default() };
            Coordinates::bind(Settings {}, learned, &mut FieldBuilder::new(8)).unwrap()
        };
        let [latitude, longitude] = centred([-1.0, 0.0, 0.0]).degrees(&[0.0; 3]);
        assert!(latitude.abs() < 1e-9 && (longitude.abs() - 180.0).abs() < 1e-9);
        let [up, _] = centred([0.0, 0.0, 1.0]).degrees(&[0.0; 3]);
        assert!((up - 90.0).abs() < 1e-3);
    }

    /// `rows` places about Paris, `spread` degrees apart from it in each direction, and `east` kilometres on.
    fn places(rows: usize, seed: u64, spread: f64, east: f64) -> Vec<[f64; 2]> {
        let mut random = StdRng::seed_from_u64(seed);
        let mut normal = move || -> f64 { StandardNormal.sample(&mut random) };
        let across = east / (111.32 * 48.85_f64.to_radians().cos());
        (0..rows).map(|_| [48.85 + spread * normal(), 2.35 + spread * normal() + across]).collect()
    }

    /// What a profile learns of places.
    fn learned(places: &[[f64; 2]]) -> Learned {
        let pairs = places.iter().map(|&[latitude, longitude]| Some(vec![Some(latitude), Some(longitude)]));
        let array: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Float64Type, _, _>(pairs));
        let mut learned = Learned::default();
        Coordinates::learn(&Settings {}, &mut learned, &Column::new("/at", &[array])).unwrap();
        learned
    }

    fn drifted(reference: &Learned, current: &Learned) -> Drift {
        reference.drift(current).unwrap()
    }

    #[test]
    fn a_profile_of_places_tells_when_they_move_or_spread() {
        let reference = learned(&places(5000, 1, 0.1, 0.0));
        assert_eq!(drifted(&reference, &learned(&places(5000, 2, 0.1, 0.0))).score, 0.0);
        let east = drifted(&reference, &learned(&places(5000, 2, 0.1, 50.0)));
        assert!(east.score > 0.1 && east.score == east.measures["longitudes"], "{east:?}");
        assert!(drifted(&reference, &learned(&places(5000, 2, 0.2, 0.0))).score > 0.1);
    }

    #[test]
    fn profiles_of_parts_of_places_merge_into_the_profile_of_the_whole() {
        let all = places(6000, 3, 0.1, 0.0);
        let whole = learned(&all);
        let (first, second) = all.split_at(2000);
        for (one, other) in [(first, second), (second, first)] {
            let mut merged = learned(one);
            merged.merge(learned(other));
            assert_eq!(drifted(&whole, &merged).score, 0.0);
            assert_eq!(merged.axes[0].count, whole.axes[0].count);
        }
    }
}
