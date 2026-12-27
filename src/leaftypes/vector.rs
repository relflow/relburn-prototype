//! Vectors: a fixed number of coordinates, such as a precomputed embedding.
//!
//! Coordinates are read as float32, and nothing is fitted to them.

use anyhow::Result;
use arrow::array::{Array, ArrayRef, AsArray, FixedSizeListArray, Float32Array};
use arrow::datatypes::{DataType as Arrow, Field as ArrowField, Float32Type};
use burn::tensor::Tensor;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use super::contract::{self, FieldBuilder, Fingerprint, Head, Kind};
use super::helpers::drift::Drift;
use super::helpers::errors;
use super::helpers::moments::Moments;
use super::{Cell, Cells, Column, Encoded, Floats, LinearLayer, OnHost, Skipped, Sums, Written};
use crate::nn::ops;
use crate::settings::{JsonSchema, Validate};

/// A fixed number of numbers.
pub struct Vector;

/// A fixed number of numbers, such as a precomputed embedding. Predicts a ``value`` of as many.
///
/// It reads lists of numbers, every one ``size`` long and without a missing number. A vector with a
/// NaN or an infinity reads as a value that is not a measurement.
#[derive(Clone, Copy, Debug, Deserialize, JsonSchema, Validate)]
#[serde(deny_unknown_fields)]
#[garde(allow_unvalidated)]
pub struct Settings {
    /// The number of coordinates.
    #[garde(range(min = 1))]
    size: usize,
    /// How a predicted vector is scored: mean absolute or mean squared error over its coordinates.
    #[serde(default)]
    objective: VectorObjective,
}

/// How far a predicted vector is from the truth: mean absolute or mean squared error over its coordinates.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum VectorObjective {
    L1,
    #[default]
    L2,
}

impl Kind for Vector {
    type Settings = Settings;
    type Learned = Learned;
    type Field = Field;

    const WANTS: &'static str = "lists of numbers";

    fn accepts(column: &Arrow) -> bool {
        let number = |kind: &Arrow| kind.is_integer() || kind.is_floating() || *kind == Arrow::Null;
        match column {
            Arrow::List(item) | Arrow::LargeList(item) | Arrow::FixedSizeList(item, _) => number(item.data_type()),
            column => *column == Arrow::Null,
        }
    }

    fn arrow(_: &Settings) -> Arrow {
        Arrow::List(Arc::new(ArrowField::new("item", Arrow::Float64, true)))
    }

    fn learn(settings: &Settings, learned: &mut Learned, column: &Column) -> Result<Skipped> {
        let size = settings.size;
        let read = read(column, size)?;
        learned.coordinates.resize(size, Moments::default());
        for (at, moments) in learned.coordinates.iter_mut().enumerate() {
            let coordinate = read.content.values.iter().skip(at).step_by(size);
            moments.learn(&coordinate.map(|&value| value.into()).collect::<Vec<_>>());
        }
        Ok(Skipped::from(&read))
    }

    /// The model reads nothing of what a profile learned.
    fn bind(settings: Settings, _: Learned, builder: &mut FieldBuilder) -> Result<Field> {
        let size = settings.size;
        let vector = Arrow::FixedSizeList(item(), size as i32);
        builder.head.output = vec![ArrowField::new("value", vector, true)].into();
        Ok(Field {
            size,
            objective: settings.objective,
            project: builder.layers.linear("project", size, builder.width),
            value: builder.head.layers.linear("value", builder.width, size),
        })
    }
}

/// One coordinate of a predicted vector.
fn item() -> Arc<ArrowField> {
    Arc::new(ArrowField::new("item", Arrow::Float32, false))
}

/// How each coordinate of a field's vectors spreads. The model reads none of it.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Learned {
    coordinates: Vec<Moments>,
}

impl Fingerprint for Learned {
    fn merge(&mut self, other: Self) {
        self.coordinates.resize(self.coordinates.len().max(other.coordinates.len()), Moments::default());
        self.coordinates.iter_mut().zip(&other.coordinates).for_each(|(own, theirs)| own.merge(theirs));
    }

    /// How far the coordinate moved that moved most, as the Hellinger distance between normal spreads of its mean and
    /// variance.
    fn drift(&self, current: &Self) -> Option<Drift> {
        let sides = [self, current].map(|side| side.coordinates.first().map_or(0.0, |moments| moments.count as f64));
        if sides.contains(&0.0) {
            return None;
        }
        let pairs = self.coordinates.iter().zip(&current.coordinates);
        let distance = pairs.map(|(own, theirs)| hellinger(own, theirs)).fold(0.0, f64::max);
        // The square of one distance between two samples of the same normal spread is about a chi-square of two degrees
        // of freedom, times an eighth of this sum. This is what the largest of so many reaches once in a hundred times.
        let spread = sides.map(f64::recip).iter().sum::<f64>();
        let noise = (spread * (100.0 * self.coordinates.len() as f64).ln()).sqrt() / 2.0;
        Some(Drift::beyond(distance, noise, "hellinger"))
    }
}

/// The Hellinger distance between two normal spreads: 0 for the same, and 1 for two that do not overlap.
fn hellinger(one: &Moments, other: &Moments) -> f64 {
    let (variance, gap) = (one.var + other.var, one.mean - other.mean);
    if variance == 0.0 {
        return f64::from(gap != 0.0);
    }
    let overlap = (2.0 * (one.var * other.var).sqrt() / variance).sqrt() * (-gap * gap / (4.0 * variance)).exp();
    (1.0 - overlap).max(0.0).sqrt()
}

/// The coordinates of every cell whose vector is a measurement: `size` finite numbers. One that holds another number of
/// them, or a missing one, is a mistake.
fn read(column: &Column, size: usize) -> Result<Encoded<Floats>> {
    let mut values = Vec::with_capacity(column.cells() * size);
    let cell = |vector: ArrayRef| {
        let vector = vector.as_primitive::<Float32Type>();
        if vector.len() != size {
            return Cell::Mistake(format!("holds {} numbers, but the vector has {size}", vector.len()));
        }
        if vector.null_count() > 0 {
            return Cell::Mistake("holds a missing number. Fill it, or leave out the whole vector".into());
        }
        if vector.values().iter().any(|value| !value.is_finite()) {
            return Cell::Other;
        }
        values.extend(vector.values());
        Cell::Known(())
    };
    let read = Encoded::sort(column.lists(0, &Arrow::Float32)?.iter().flatten().map(cell));
    Ok(read.map(|_| Floats { width: size, values }))
}

crate::tensors! {
    /// The coordinates of each vector.
    pub struct Input { vector: Floats }

    /// The coordinates of each true vector.
    pub struct Truth { vector: Floats }
}

/// A vector field, ready to read and to predict.
pub struct Field {
    size: usize,
    objective: VectorObjective,
    /// Reads the coordinates.
    project: LinearLayer,
    /// The predicted coordinates.
    value: LinearLayer,
}

impl contract::Field for Field {
    type Input = Input;

    fn encode(&self, column: &Column, _: Option<&mut dyn RngCore>) -> Result<Encoded<Input<OnHost>>> {
        Ok(read(column, self.size)?.map(|vector| Input { vector }))
    }

    fn embed(&self, cells: &Cells, Input { vector }: Input) -> Result<Tensor<2>> {
        Ok(ops::gelu(cells.linear(&self.project, vector)?))
    }
}

impl Head for Field {
    type Truth = Truth;

    fn truth(&self, column: &Column) -> Result<Encoded<Truth<OnHost>>> {
        Ok(read(column, self.size)?.map(|vector| Truth { vector }))
    }

    fn decode(&self, cells: &Cells, pooled: Tensor<2>) -> Result<Tensor<2>> {
        cells.linear(&self.value, pooled)
    }

    fn loss(&self, Truth { vector }: Truth, value: Tensor<2>) -> Tensor<1> {
        let gap = value - vector;
        match self.objective {
            VectorObjective::L1 => gap.abs().mean(),
            VectorObjective::L2 => (gap.clone() * gap).mean(),
        }
    }

    /// Errors of every coordinate as decoded, also where a cell is likeliest to hold no value.
    fn tally(&self, Truth { vector }: Truth, value: Tensor<2>) -> Option<Tensor<1>> {
        Some(errors::tally(value - vector))
    }

    fn metrics(&self, sums: &Sums) -> Vec<(String, f64)> {
        errors::metrics(sums, sums.cells * self.size as f64, 1.0)
    }

    /// A cell likeliest to hold no value is written as zeros.
    fn write(&self, value: Floats, written: &Written) -> Result<Vec<ArrayRef>> {
        let mut values = value.values;
        for (cell, valued) in values.chunks_exact_mut(self.size).zip(written.valued()) {
            if !valued {
                cell.fill(0.0);
            }
        }
        let values = Arc::new(Float32Array::from(values));
        Ok(vec![Arc::new(FixedSizeListArray::try_new(item(), self.size as i32, values, None)?)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::ListArray;
    use arrow::datatypes::{Float64Type, Int64Type};
    use rand::{SeedableRng, rngs::StdRng};
    use rand_distr::{Distribution, StandardNormal};
    use serde_json::json;

    #[test]
    fn vectors_of_another_size_or_with_a_missing_number_are_mistakes() {
        let lists = ListArray::from_iter_primitive::<Int64Type, _, _>(vec![
            Some(vec![Some(1), Some(2), Some(3)]),
            Some(vec![Some(1), Some(2)]),
            Some(vec![Some(1), None, Some(3)]),
            Some(vec![Some(-4), Some(0), Some(4)]),
        ]);
        let read = read(&Column::new("/v", &[Arc::new(lists)]), 3).unwrap();
        assert_eq!((read.cells, read.content.values), (Some(vec![0, 3]), vec![1.0, 2.0, 3.0, -4.0, 0.0, 4.0]));
        let faulted: Vec<_> = read.faults.iter().map(|(cell, _)| *cell).collect();
        assert_eq!(faulted, vec![1, 2]);
    }

    #[test]
    fn a_vector_beyond_float32_is_not_a_measurement() {
        let lists = ListArray::from_iter_primitive::<Float64Type, _, _>(vec![
            Some(vec![Some(1.0), Some(1e39)]),
            Some(vec![Some(f64::NAN), Some(0.0)]),
            Some(vec![Some(0.5), Some(-0.5)]),
        ]);
        let read = read(&Column::new("/v", &[Arc::new(lists)]), 2).unwrap();
        assert_eq!((read.others, read.cells, read.content.values), (vec![0, 1], Some(vec![2]), vec![0.5, -0.5]));
    }

    #[test]
    fn a_cell_likeliest_without_a_value_is_written_as_zeros() {
        let field = Vector::bind(sized(2), Learned::default(), &mut FieldBuilder::new(8)).unwrap();
        let mut states = vec![0.9, 0.1, 0.0, 0.0, 0.0];
        states.extend([0.2, 0.0, 0.0, 0.8, 0.0]);
        let answer = Floats { width: 2, values: vec![1.0, 2.0, 3.0, 4.0] };
        let columns = Head::write(&field, answer, &Written { cells: 2, states }).unwrap();
        let written = columns[0].as_fixed_size_list().values().as_primitive::<Float32Type>().values().to_vec();
        assert_eq!(written, vec![1.0, 2.0, 0.0, 0.0]);
    }

    /// `rows` vectors of eight numbers, the one at `at` drawn from a normal spread of deviation `1 + at`.
    fn drawn(rows: usize, seed: u64) -> Vec<Vec<f64>> {
        let mut random = StdRng::seed_from_u64(seed);
        let mut normal = move || -> f64 { StandardNormal.sample(&mut random) };
        (0..rows).map(|_| (0..8).map(|at| (1.0 + at as f64) * normal()).collect()).collect()
    }

    fn sized(size: usize) -> Settings {
        crate::settings::parse::<Settings>(json!({ "size": size }).as_object().unwrap()).unwrap()
    }

    /// What a profile learns of vectors of eight numbers.
    fn learned(vectors: &[Vec<f64>]) -> Learned {
        let lists = vectors.iter().map(|vector| Some(vector.iter().copied().map(Some).collect::<Vec<_>>()));
        let lists: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Float64Type, _, _>(lists));
        let mut learned = Learned::default();
        Vector::learn(&sized(8), &mut learned, &Column::new("/v", &[lists])).unwrap();
        learned
    }

    fn score(reference: &Learned, current: &Learned) -> f64 {
        reference.drift(current).unwrap().score
    }

    #[test]
    fn a_profile_of_vectors_sees_them_move_and_finds_fresh_samples_alike() {
        let reference = learned(&drawn(5000, 1));
        assert_eq!(score(&reference, &learned(&drawn(5000, 2))), 0.0);
        // A standard deviation along the narrowest coordinate.
        let along: Vec<Vec<f64>> = drawn(5000, 2)
            .into_iter()
            .map(|mut vector| {
                vector[0] += 1.0;
                vector
            })
            .collect();
        assert!(score(&reference, &learned(&along)) > 0.1);
        let longer: Vec<Vec<f64>> =
            drawn(5000, 2).into_iter().map(|vector| vector.into_iter().map(|value| 1.3 * value).collect()).collect();
        assert!(score(&reference, &learned(&longer)) > 0.1);
    }

    #[test]
    fn profiles_of_parts_of_vectors_merge_into_the_profile_of_the_whole() {
        let vectors = drawn(4000, 3);
        let whole = learned(&vectors);
        let (first, second) = vectors.split_at(1500);
        for (one, other) in [(first, second), (second, first)] {
            let mut merged = learned(one);
            merged.merge(learned(other));
            assert_eq!(score(&whole, &merged), 0.0);
            assert_eq!(merged.coordinates[0].count, 4000);
        }
    }
}
