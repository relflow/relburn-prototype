//! Hashes: identities such as user ids, read through fixed hashes rather than a learned vocabulary.
//!
//! Each value is hashed four times, each time with a seed of its own, and every hash is read as sines and cosines at
//! fixed frequencies. The network learns nothing of the values. While training, every batch salts its hashes afresh, so
//! no value can be learned by heart. A hash cannot be predicted.
//!
//! A profile keeps a sample of the hashes, each with how often its value was read, which tells how the values repeat.
//! It keeps no value.

use anyhow::Result;
use arrow::array::AsArray;
use arrow::compute::cast;
use arrow::datatypes::DataType as Arrow;
use burn::tensor::{Tensor, TensorData};
use rand::rngs::StdRng;
use rand::{RngCore, SeedableRng};
use rand_distr::{Binomial, Distribution};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use xxhash_rust::xxh3::xxh3_64_with_seed;

use super::contract::{self, FieldBuilder, Fingerprint, Head, Kind};
use super::helpers::drift::{self, Drift};
use super::{Cells, Column, Encoded, Floats, NoTensors, OnHost, Skipped};
use crate::nn::ops;
use crate::settings::{JsonSchema, Validate};

/// How many hashes of each value are read.
const HASHES: usize = 4;
/// Hashes are read at frequencies from `2^LOWEST` to `2^HIGHEST` half turns.
const LOWEST: f32 = -8.0;
const HIGHEST: f32 = 4.0;
/// Hashes are read as fractions of this.
const SCALE: f32 = (1u64 << 63) as f32;
/// The seed of the hashes that a profile samples: the same in every profile, so that two compare.
const PROFILE: u64 = 0x5052_4F46_494C_4521;
/// Distinct values that a profile samples.
const SAMPLE: usize = 1024;

/// Values told apart only by being equal or not.
pub struct Hash;

/// An identity, such as a user id, told apart from others only by being equal or not.
///
/// It reads integers, text or bytes through fixed hashes, so it learns nothing of any one value
/// and new values need no room. While training, every batch hashes afresh, so no value is learned
/// by heart. A hash cannot be predicted.
#[derive(Deserialize, JsonSchema, Validate)]
#[serde(deny_unknown_fields)]
pub struct Settings {}

impl Kind for Hash {
    type Settings = Settings;
    type Learned = Learned;
    type Field = Field;

    const WANTS: &'static str = "integers, text or bytes";

    fn accepts(column: &Arrow) -> bool {
        match column {
            Arrow::Dictionary(_, value) => Self::accepts(value),
            Arrow::Null => true,
            column => column.is_integer() || column.is_string() || column.is_binary(),
        }
    }

    fn arrow(_: &Settings) -> Arrow {
        Arrow::Utf8
    }

    fn learn(_: &Settings, learned: &mut Learned, column: &Column) -> Result<Skipped> {
        let hashes = hashes(column, &[PROFILE])?;
        learned.values += hashes.len() as u64;
        learned.add(hashes.into_iter().map(|hash| (hash, 1)));
        Ok(Skipped::default())
    }

    /// The model reads nothing of what a profile learned.
    fn bind(_: Settings, _: Learned, builder: &mut FieldBuilder) -> Result<Field> {
        let width = builder.width;
        Ok(Field { width, frequencies: frequencies(width) })
    }
}

/// A sample of a field's distinct values, by their hashes, and how often each was read. The hashes kept are the
/// [`SAMPLE`] smallest: any value is as likely as another to be among them, and one that ends up there was counted from
/// the first time it was read.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Learned {
    /// Values read.
    values: u64,
    /// How often each sampled value was read.
    sample: BTreeMap<u64, u64>,
}

impl Learned {
    fn add(&mut self, counts: impl IntoIterator<Item = (u64, u64)>) {
        for (hash, count) in counts {
            *self.sample.entry(hash).or_default() += count;
        }
        while self.sample.len() > SAMPLE {
            self.sample.pop_last();
        }
    }

    /// How many of the sampled values would have been read once, two or three times, four to seven times and so on, had
    /// only `values` of the values been read, chosen at random.
    fn repeats(&self, values: u64) -> Vec<u64> {
        let (share, mut random) = (values as f64 / self.values as f64, StdRng::seed_from_u64(0));
        let mut bins = vec![0; 64];
        for &count in self.sample.values() {
            let kept = Binomial::new(count, share).expect("a share from 0 to 1").sample(&mut random);
            if let Some(bin) = kept.checked_ilog2() {
                bins[bin as usize] += 1;
            }
        }
        bins
    }

    /// The largest hash that the sample would hold, had its value been read.
    fn reach(&self) -> u64 {
        self.sample.keys().nth(SAMPLE - 1).copied().unwrap_or(u64::MAX)
    }

    /// The share of `current`'s values that were never read here, as the hashes within reach of both samples tell.
    fn unseen(&self, current: &Self) -> f64 {
        let within = current.sample.range(..=self.reach().min(current.reach()));
        let (new, seen): (Vec<_>, Vec<_>) = within.partition(|(hash, _)| !self.sample.contains_key(hash));
        let count = |values: Vec<(&u64, &u64)>| values.into_iter().map(|(_, count)| *count as f64).sum::<f64>();
        let (new, seen) = (count(new), count(seen));
        if new > 0.0 { new / (new + seen) } else { 0.0 }
    }
}

impl Fingerprint for Learned {
    fn merge(&mut self, other: Self) {
        self.values += other.values;
        self.add(other.sample);
    }

    /// How far the numbers of times that values repeat moved, both profiles cut to as many values, and the share of the
    /// current values that are `unseen` in the reference.
    fn drift(&self, current: &Self) -> Option<Drift> {
        let values = self.values.min(current.values);
        if values == 0 {
            return None;
        }
        let found = drift::counts(&self.repeats(values), &current.repeats(values));
        found.map(|found| found.with("unseen", self.unseen(current)))
    }
}

/// The hashes of every cell with each of some seeds, cell after cell. An integer hashes as its digits do, so an id is
/// the same value in a column of text and in one of integers of any size.
fn hashes(column: &Column, seeds: &[u64]) -> Result<Vec<u64>> {
    let mut values = column.sources[0].clone();
    if !values.data_type().is_binary() {
        values = cast(&values, &Arrow::Utf8)?;
    }
    let bytes = cast(&values, &Arrow::Binary)?;
    let cells = bytes.as_binary::<i32>().iter().flatten();
    Ok(cells.flat_map(|cell| seeds.iter().map(|&seed| xxh3_64_with_seed(cell, seed))).collect())
}

/// The [`HASHES`] hashes of every cell, which are others in every training batch.
fn salted(column: &Column) -> Result<Vec<u64>> {
    let seeds: [u64; HASHES] = std::array::from_fn(|hash| column.salt.wrapping_add(hash as u64));
    hashes(column, &seeds)
}

/// A hash as a fraction in `[-1, 1)`.
fn fraction(hash: u64) -> f32 {
    hash.cast_signed() as f32 / SCALE
}

/// The angles per unit of a hash that it is read at, `⌈width / 2⌉` of them, evenly spaced by their exponents.
fn frequencies(width: usize) -> Vec<f32> {
    let count = width.div_ceil(2);
    let step = (HIGHEST - LOWEST) / (count.max(2) - 1) as f32;
    (0..count).map(|at| (LOWEST + step * at as f32).exp2() * std::f32::consts::PI).collect()
}

crate::tensors! {
    /// Every hash of each value as a fraction in `[-1, 1)`.
    pub struct Input { hashes: Floats }
}

/// A hash field, ready to read.
pub struct Field {
    width: usize,
    frequencies: Vec<f32>,
}

impl contract::Field for Field {
    type Input = Input;

    fn encode(&self, column: &Column, _: Option<&mut dyn RngCore>) -> Result<Encoded<Input<OnHost>>> {
        let values = salted(column)?.into_iter().map(fraction).collect();
        Ok(Encoded::new(Input { hashes: Floats { width: HASHES, values } }))
    }

    /// The sum over a cell's hashes of a sine and a cosine at every frequency, side by side, cut to the width.
    fn embed(&self, cells: &Cells, Input { hashes }: Input) -> Result<Tensor<2>> {
        let (rows, count) = (hashes.dims()[0], self.frequencies.len());
        if rows == 0 {
            return Ok(ops::zeros(0, self.width, cells.device()));
        }
        let frequencies =
            Tensor::<3>::from_data(TensorData::new(self.frequencies.clone(), [1, 1, count]), cells.device());
        let angles = hashes.reshape([rows, HASHES, 1]) * frequencies;
        let waves: Tensor<4> = Tensor::stack(vec![angles.clone().sin(), angles.cos()], 3);
        let waves: Tensor<3> = waves.flatten(2, 3);
        Ok(waves.narrow(2, 0, self.width).sum_dim(1).reshape([rows, self.width]))
    }
}

impl Head for Field {
    const PREDICTS: bool = false;

    type Truth = NoTensors;
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, BinaryArray, DictionaryArray, Int32Array, Int64Array, LargeStringArray, StringArray};
    use arrow::datatypes::Int32Type;
    use rand::Rng;
    use std::sync::Arc;

    fn read(values: ArrayRef) -> Vec<u64> {
        hashes(&Column::new("/id", &[values]), &[7]).unwrap()
    }

    #[test]
    fn equal_ids_hash_alike_however_a_column_holds_them() {
        let text = read(Arc::new(StringArray::from(vec!["12", "-3", "12"])));
        assert_eq!((text[0], text.len()), (text[2], 3));
        assert_ne!(text[0], text[1]);
        assert_eq!(read(Arc::new(LargeStringArray::from(vec!["12", "-3", "12"]))), text);
        assert_eq!(read(Arc::new(Int64Array::from(vec![12, -3, 12]))), text);
        assert_eq!(read(Arc::new(Int32Array::from(vec![12, -3, 12]))), text);
        assert_eq!(read(Arc::new(BinaryArray::from(vec![&b"12"[..], b"-3", b"12"]))), text);
        let words: DictionaryArray<Int32Type> = vec!["12", "-3", "12"].into_iter().collect();
        assert_eq!(read(Arc::new(words)), text);
        // Bytes need be no text.
        assert_eq!(read(Arc::new(BinaryArray::from(vec![&b"\xff\x00"[..]]))).len(), 1);
    }

    #[test]
    fn hashes_are_read_at_evenly_spaced_frequencies() {
        assert_eq!((frequencies(8).len(), frequencies(7).len(), frequencies(1).len()), (4, 4, 1));
        assert!((frequencies(8)[3] - 16.0 * std::f32::consts::PI).abs() < 1e-4);
    }

    /// What a profile learns of `rows` values drawn from `distinct` ones, numbered from `first`, a thousand at a time.
    fn learned(rows: usize, distinct: u64, first: u64, seed: u64) -> Learned {
        let mut random = StdRng::seed_from_u64(seed);
        let hash = |value: u64| xxh3_64_with_seed(&(first + value).to_le_bytes(), 0);
        let values: Vec<u64> = (0..rows).map(|_| hash(random.random_range(0..distinct))).collect();
        let mut learned = Learned { values: rows as u64, ..Learned::default() };
        values.chunks(1000).for_each(|batch| learned.add(batch.iter().map(|&hash| (hash, 1))));
        learned
    }

    #[test]
    fn a_sample_counts_its_values_exactly_and_merges_into_the_sample_of_the_whole() {
        let mut half = learned(50_000, 20_000, 0, 1);
        let other = learned(50_000, 20_000, 0, 2);
        let mut both = half.sample.clone();
        other.sample.iter().for_each(|(hash, count)| *both.entry(*hash).or_default() += count);
        half.merge(other);
        assert_eq!((half.values, half.sample.len()), (100_000, SAMPLE));
        assert!(half.sample.iter().all(|(hash, count)| both[hash] == *count));
        // Each value is read about five times.
        let mean = half.sample.values().sum::<u64>() as f64 / SAMPLE as f64;
        assert!((mean - 5.0).abs() < 0.3, "{mean}");
    }

    #[test]
    fn repeats_compare_across_sizes_and_tell_when_values_repeat_more() {
        let moved = |one: &Learned, other: &Learned| one.drift(other).unwrap();
        let (small, large) = (learned(20_000, 50_000, 0, 4), learned(200_000, 50_000, 0, 5));
        assert!(moved(&small, &large).score < 0.1 && moved(&large, &small).score < 0.1);
        assert_eq!(moved(&large, &large).score, 0.0);
        let fewer = learned(200_000, 5_000, 0, 6);
        assert!(moved(&large, &fewer).score > 0.3, "a tenth as many distinct values");
        // Other values altogether repeat alike, and none was seen before.
        let other = moved(&large, &learned(200_000, 50_000, 1 << 40, 7));
        assert!(other.score < 0.1 && other.measures["unseen"] == 1.0, "{other:?}");
        assert!(moved(&large, &small).measures["unseen"] < 0.05);
    }
}
