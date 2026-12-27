//! How numbers spread, summed up in a fixed size however many there are: a t-digest, from which any percentile is read.
//! A profile keeps one for every field of numbers, for the lengths of every branch's lists and of texts, and for the
//! latitudes and longitudes of positions, so that two profiles can be compared.

use serde::{Deserialize, Serialize};
use tdigest::TDigest;

/// Centroids a digest keeps at most, about 40 bytes each in JSON.
pub const SIZE: usize = 200;
/// A digest adds its numbers up, so it leaves out any so large that their sum could pass what a float64 holds.
const LARGEST: f64 = 1e200;

/// How some numbers spread. Digests of the parts of some data merge into the digest of it all, up to their accuracy: a
/// centroid holds at most about one in a hundred of the numbers, and far fewer near the extremes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Digest(TDigest);

impl Default for Digest {
    fn default() -> Self {
        Self(TDigest::new_with_size(SIZE))
    }
}

impl Digest {
    /// Add numbers, leaving out those that are not finite.
    pub fn update(&mut self, values: &[f64]) {
        self.0.extend(values.iter().copied().filter(|value| value.abs() < LARGEST));
        self.0.flush();
    }

    /// Fold in a digest of other numbers, as if this one had read them too.
    pub fn merge(&mut self, other: &Digest) {
        self.0 = TDigest::merge_digests(vec![self.0.clone(), other.0.clone()]);
    }

    /// How many numbers it has read.
    pub fn count(&self) -> u64 {
        self.0.count() as u64
    }

    /// The smallest and the largest number, if it has read any.
    pub fn range(&self) -> Option<(f64, f64)> {
        self.0.min().zip(self.0.max())
    }

    /// The number at each percentile from 0 to 1, or `None` if it has read none.
    pub fn quantile(&self, ranks: &[f64]) -> Vec<Option<f64>> {
        self.0.quantiles(ranks)
    }

    /// The largest gap between the shares of two digests' numbers at or below any value: the Kolmogorov-Smirnov
    /// statistic, from 0 for the same spread to 1 for two that do not overlap. It is read at a thousand percentiles.
    pub fn ks(&self, other: &Digest) -> f64 {
        const RANKS: usize = 1000;
        let ranks: Vec<f64> = (0..RANKS).map(|at| (at as f64 + 0.5) / RANKS as f64).collect();
        let [own, theirs] =
            [self, other].map(|digest| digest.quantile(&ranks).into_iter().flatten().collect::<Vec<_>>());
        let share = |values: &[f64], value: f64| values.partition_point(|&own| own <= value) as f64 / RANKS as f64;
        own.iter().chain(&theirs).map(|&at| (share(&own, at) - share(&theirs, at)).abs()).fold(0.0, f64::max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};
    use rand_distr::{Distribution, Normal};

    fn digest(values: &[f64]) -> Digest {
        let mut digest = Digest::default();
        values.chunks(1000).for_each(|batch| digest.update(batch));
        digest
    }

    fn normal(count: usize, mean: f64, deviation: f64, seed: u64) -> Vec<f64> {
        let normal = Normal::new(mean, deviation).unwrap();
        normal.sample_iter(StdRng::seed_from_u64(seed)).take(count).collect()
    }

    #[test]
    fn a_digest_leaves_out_what_is_no_number_and_survives_json() {
        let read = digest(&[1.0, f64::NAN, 5.0, f64::INFINITY, f64::MAX, -3.0]);
        assert_eq!((read.count(), read.range()), (3, Some((-3.0, 5.0))));
        assert_eq!(read.quantile(&[0.0, 0.5, 1.0]), [Some(-3.0), Some(1.0), Some(5.0)]);
        assert_eq!(serde_json::from_value::<Digest>(serde_json::to_value(&read).unwrap()).unwrap(), read);
        assert_eq!((Digest::default().range(), Digest::default().quantile(&[0.5])), (None, vec![None]));
    }

    #[test]
    fn digests_of_parts_merge_into_the_digest_of_the_whole_in_either_order() {
        let (left, right) = (normal(30_000, 0.0, 1.0, 1), normal(10_000, 3.0, 0.5, 2));
        let whole = digest(&[left.clone(), right.clone()].concat());
        for (one, other) in [(&left, &right), (&right, &left)] {
            let mut merged = digest(one);
            merged.merge(&digest(other));
            assert_eq!((merged.count(), merged.range()), (40_000, whole.range()));
            assert!(merged.ks(&whole) < 0.01, "{}", merged.ks(&whole));
        }
    }

    #[test]
    fn the_gap_between_spreads_tells_how_far_they_moved() {
        let reference = digest(&normal(50_000, 0.0, 1.0, 3));
        let ks = |mean, deviation| reference.ks(&digest(&normal(50_000, mean, deviation, 4)));
        assert_eq!(reference.ks(&reference), 0.0);
        assert!(ks(0.0, 1.0) < 0.02, "{}", ks(0.0, 1.0));
        // Half a deviation moves the middle by Φ(0.25) - Φ(-0.25), and twice as wide a spread gives most at ±1.1.
        assert!((ks(0.5, 1.0) - 0.197).abs() < 0.02, "{}", ks(0.5, 1.0));
        assert!((ks(0.0, 2.0) - 0.155).abs() < 0.02, "{}", ks(0.0, 2.0));
        // Numbers of a few values compare value by value.
        let few = |ones: usize| digest(&[vec![0.0; 10_000 - ones], vec![1.0; ones]].concat());
        assert!((few(2_500).ks(&few(7_500)) - 0.5).abs() < 0.02, "{}", few(2_500).ks(&few(7_500)));
        assert_eq!(few(0).ks(&few(10_000)), 1.0);
    }
}
