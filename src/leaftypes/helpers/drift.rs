//! How far data moved between two profiles: what a type's [`drift`](crate::leaftypes::Fingerprint::drift) returns, and
//! the two measures that types share.
//!
//! A score runs from 0, the same, to 1, nothing in common, so that fields of different types can be ranked side by
//! side. Numbers score by the Kolmogorov-Smirnov statistic ([`numbers`]), and anything counted, such as labels, by the
//! Jensen-Shannon distance ([`counts`]).
//!
//! Two samples of the same data are never quite alike, the less so the fewer rows they hold and the more labels they
//! spread over: two thousand rows of a thousand labels, drawn twice, are about 0.47 apart. So each measure comes with
//! its `noise`, what sampling alone gives at most, about ninety-nine times in a hundred, and a score is what is left
//! beyond it. Two samples of the same data almost always score nothing, and so does a move too small to tell from
//! sampling.

use itertools::{EitherOrBoth, Itertools};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::leaftypes::helpers::digest::{Digest, SIZE};

/// How far a field's values moved from one profile to another.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Drift {
    /// From 0, the same, to 1, nothing in common.
    pub score: f64,
    /// The measures behind the score, by name.
    pub measures: BTreeMap<String, f64>,
}

impl Drift {
    /// A `distance`, named for the measure it is, that scores by what is left of it beyond the `noise` of sampling,
    /// with how many times the noise it is.
    pub fn beyond(distance: f64, noise: f64, name: &str) -> Self {
        Self { score: (distance - noise).max(0.0), measures: BTreeMap::new() }
            .with(name, distance)
            .with("noise", noise)
            .with("times_noise", distance / noise)
    }

    /// The drift of the part of a field's values that moved most, with the score of each part by its name.
    pub fn most<'a>(parts: impl IntoIterator<Item = (&'a str, Option<Drift>)>) -> Option<Self> {
        let scores = parts.into_iter().filter_map(|(name, part)| Some((name.to_string(), part?.score)));
        let measures: BTreeMap<String, f64> = scores.collect();
        let score = measures.values().copied().reduce(f64::max)?;
        Some(Self { score, measures })
    }

    /// Add a measure.
    pub fn with(mut self, name: &str, value: f64) -> Self {
        self.measures.insert(name.to_string(), value);
        self
    }
}

/// How far numbers moved, given their digests: the Kolmogorov-Smirnov statistic, `ks`. None if either read none.
pub fn numbers(reference: &Digest, current: &Digest) -> Option<Drift> {
    let (before, after) = (reference.count() as f64, current.count() as f64);
    if before == 0.0 || after == 0.0 {
        return None;
    }
    // The 99% point of Kolmogorov's distribution, and the share of the numbers that one centroid may hold.
    let noise = 1.63 * (1.0 / before + 1.0 / after).sqrt() + 2.0 / SIZE as f64;
    Some(Drift::beyond(reference.ks(current), noise, "ks"))
}

/// How far counts moved over the same places, such as how often a field held each label: the Jensen-Shannon distance,
/// `js`, and the share of the current count that is `unseen`, on places where the reference counted nothing. None if
/// either counted nothing.
pub fn counts(reference: &[u64], current: &[u64]) -> Option<Drift> {
    let (before, after) = (reference.iter().sum::<u64>() as f64, current.iter().sum::<u64>() as f64);
    if before == 0.0 || after == 0.0 {
        return None;
    }
    let pairs = reference.iter().copied().zip_longest(current.iter().copied()).map(EitherOrBoth::or_default);
    let shares: Vec<(f64, f64)> = pairs.map(|(own, theirs)| (own as f64 / before, theirs as f64 / after)).collect();
    // The entropy of the mean spread, less the mean of the two spreads' entropies, in bits.
    let entropy = |share: fn(&(f64, f64)) -> f64| {
        shares.iter().map(share).filter(|&share| share > 0.0).map(|share| -share * share.log2()).sum::<f64>()
    };
    let mean = entropy(|(own, theirs)| (own + theirs) / 2.0);
    let divergence = (mean - (entropy(|(own, _)| *own) + entropy(|(_, theirs)| *theirs)) / 2.0).max(0.0);
    // Sampling alone gives each place at most a quarter of this sum on average, and the root of the places allows for
    // its luck. In simulations of 2 to 30,000 places, evenly filled and not, two samples of one spread passed this at
    // most once in a hundred times.
    let places = shares.iter().filter(|(own, theirs)| own + theirs > 0.0).count() as f64;
    let noise = (places + 2.5 * places.sqrt()) / 4.0 * (1.0 / before + 1.0 / after);
    let unseen = shares.iter().filter(|(own, _)| *own == 0.0).map(|(_, theirs)| theirs).sum();
    let drift = Drift { score: (divergence - noise).max(0.0).sqrt(), measures: BTreeMap::new() };
    let (js, noise) = (divergence.sqrt(), noise.min(1.0).sqrt());
    Some(drift.with("js", js).with("noise", noise).with("times_noise", js / noise).with("unseen", unseen))
}

/// Add up counts over the same places.
pub fn add(counts: &mut Vec<u64>, more: &[u64]) {
    counts.resize(counts.len().max(more.len()), 0);
    counts.iter_mut().zip(more).for_each(|(count, more)| *count += more);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::distr::{Distribution, weighted::WeightedIndex};
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn a_small_move_beyond_chance_is_several_times_the_noise() {
        let times = |before: [u64; 2], after: [u64; 2]| counts(&before, &after).unwrap().measures["times_noise"];
        // Missing at 9% instead of 5%, gone from 0.4%, and three rows gone.
        assert!(times([9_500, 500], [9_100, 900]) > 2.0);
        assert!(times([9_960, 40], [10_000, 0]) > 2.0);
        assert!(times([9_997, 3], [10_000, 0]) < 1.0);
        // One missing among a thousand, against ten in a million.
        assert!(times([999_990, 10], [999, 1]) < 1.0);
    }

    #[test]
    fn counts_with_the_same_shares_have_not_moved_and_shares_apart_have_moved_the_most() {
        let js = |own: &[u64], theirs: &[u64]| counts(own, theirs).unwrap().measures["js"];
        assert_eq!(js(&[1, 3], &[10, 30]), 0.0);
        assert_eq!(js(&[1, 0], &[0, 5]), 1.0);
        // Half of it moved to a place the reference held none of: a divergence of about 0.3113 bits.
        assert!((js(&[1], &[1, 1]) - 0.5579).abs() < 1e-3);
        assert_eq!(counts(&[1000, 0], &[500, 500]).unwrap().measures["unseen"], 0.5);
        assert!(counts(&[1000, 0], &[0, 1000]).unwrap().score > 0.99);
        assert_eq!((counts(&[], &[1]), counts(&[1], &[0])), (None, None));
    }

    #[test]
    fn the_part_that_moved_most_scores() {
        let part = |score| Some(Drift { score, ..Drift::default() });
        let found = Drift::most([("labels", part(0.25)), ("none", None), ("lengths", part(0.5))]).unwrap();
        assert_eq!((found.score, found.measures["labels"], found.measures.len()), (0.5, 0.25, 2));
        assert_eq!(Drift::most([("none", None)]), None);
    }

    /// Two samples of `size` and `other` values from one spread of `labels` places: all alike with a `power` of 0, and
    /// the later ones rarer above it.
    fn twins(labels: usize, power: f64, size: usize, other: usize, seed: u64) -> (Vec<u64>, Vec<u64>) {
        let pick = WeightedIndex::new((1..=labels).map(|rank| (rank as f64).powf(-power))).unwrap();
        let mut random = StdRng::seed_from_u64(seed);
        let mut draw = |size: usize| {
            let mut counts = vec![0; labels];
            (0..size).for_each(|_| counts[pick.sample(&mut random)] += 1);
            counts
        };
        (draw(size), draw(other))
    }

    #[test]
    fn sampling_alone_scores_near_nothing_however_many_labels_share_the_values() {
        for (labels, power, size, other) in [
            (2, 1.1, 200, 200),
            (10, 1.1, 2000, 500),
            (100, 0.0, 20_000, 200),
            (1000, 1.1, 2000, 2000),
            (10_000, 0.0, 2000, 2000),
            (30_000, 1.1, 20_000, 5000),
        ] {
            let scores = (0..32).map(|seed| {
                let (one, other) = twins(labels, power, size, other, seed);
                counts(&one, &other).unwrap().score
            });
            let alarms = scores.filter(|&score| score > 0.0).count();
            assert!(alarms <= 2, "{labels} labels, {size} and {other} values: {alarms} of 32 score");
        }
        // A third of the values moved to labels the reference never held, a distance of about 0.44.
        let (one, mut other) = twins(1000, 1.1, 2000, 2000, 9);
        other.extend(other.clone().iter().map(|count| count / 2));
        let moved = counts(&one, &other).unwrap();
        assert!((0.25..0.44).contains(&moved.score), "{moved:?}");
    }
}
