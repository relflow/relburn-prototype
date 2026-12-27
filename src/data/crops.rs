//! Two overlapping windows of each list, for a branch to learn by telling their records apart (`rf.contrast`).
//!
//! They are drawn with the batch, so that every forward pass of it reads the same ones, and are laid out as lists of
//! their own: the tokens each window holds, for the branch's mixer to read, and which tokens of the two windows of a
//! list are the same record, for the loss to compare.

use rand::Rng;
use std::sync::Arc;

use crate::data::mask::DrawKey;
use crate::schema::policy::{Contrast, fitting};
use crate::tensors::{Bounds, Crops};

/// The windows of one list.
struct Windows {
    /// The positions at which they begin.
    first: usize,
    second: usize,
    /// The token at each position of the list, where one is.
    tokens: Vec<Option<i64>>,
}

impl Crops {
    /// Draw the windows of a batch's lists, which `bounds` and `steps` lay out as a branch of one token for each
    /// record does. `None` where no list has a record that both of its windows hold.
    pub fn draw(task: &Contrast, address: &str, key: &DrawKey, bounds: &Bounds, steps: &[u32]) -> Option<Self> {
        let mut rng = key.rng(("contrast", address));
        let starts: Vec<f64> = bounds.runs().map(|_| rng.random()).collect();
        let width = task.width.unwrap_or_else(|| fitting(None, task.overlap));
        // How many positions after the first window the second begins, in a list that is long enough.
        let gap = width - (task.overlap * width as f64).ceil() as usize;
        let lists = bounds.runs().zip(starts).map(|(own, start)| {
            let length = steps[own.clone()].last().map_or(0, |&last| last as usize + 1);
            let mut tokens = vec![None; length];
            own.for_each(|token| tokens[steps[token] as usize] = Some(token as i64));
            let room = length.saturating_sub(width + gap) + 1;
            let first = (start * room as f64) as usize;
            Windows { first, second: first + length.saturating_sub(width).min(gap), tokens }
        });
        let lists: Vec<Windows> = lists.collect();

        let (mut take, mut kept, mut positions, mut ends) = (Vec::new(), Vec::new(), Vec::new(), vec![0]);
        // Cut a window, and say which token of all windows is at each of its positions, where one is.
        let mut cut = |begin: usize, tokens: &[Option<i64>]| -> Vec<Option<i64>> {
            let before = take.len();
            let taken = (begin..begin + width).map(|position| {
                let hidden = rng.random::<f64>() < task.mask;
                take.push(tokens.get(position).copied().flatten()?);
                kept.push(if hidden { 0.0 } else { 1.0 });
                positions.push(position as u32);
                Some(take.len() as i64 - 1)
            });
            let taken = taken.collect();
            if take.len() > before {
                ends.push(take.len() as u32);
            }
            taken
        };
        let firsts: Vec<_> = lists.iter().map(|list| cut(list.first, &list.tokens)).collect();
        let seconds: Vec<_> = lists.iter().map(|list| cut(list.second, &list.tokens)).collect();

        // The second window of a list begins some positions after the first, and shares the rest of it.
        let shares = lists.iter().zip(firsts.iter().zip(&seconds)).map(|(list, (first, second))| {
            let rest = &first[list.second - list.first..];
            rest.iter().zip(second).map(|(one, two)| one.zip(*two)).collect::<Vec<_>>()
        });
        let shares: Vec<_> = shares.filter(|share| share.iter().any(Option::is_some)).collect();
        let shared = shares.iter().map(Vec::len).max()?;
        let every = shares.iter().flat_map(|share| (0..shared).map(|position| share.get(position).copied().flatten()));
        let every: Vec<Option<(i64, i64)>> = every.collect();
        let none = take.len() as i64;
        let (first, second): (Vec<i64>, Vec<i64>) = every.iter().map(|pair| pair.unwrap_or((none, none))).unzip();
        Some(Self {
            take: Arc::new(take),
            kept,
            bounds: ends.into(),
            steps: Arc::new(positions),
            lists: shares.len(),
            shared,
            first: Arc::new(first),
            second: Arc::new(second),
            both: every.iter().map(Option::is_some).collect(),
            scales: 1 + (usize::BITS - (width - 1).leading_zeros()) as usize,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::rules::Split;

    #[test]
    fn windows_are_as_wide_as_two_fit() {
        // relflow's `Contrast.fitting`, whose tests hold these.
        let cases =
            [(Some(6), 0.5, 4), (Some(12), 0.5, 8), (Some(12), 0.25, 6), (Some(400), 0.5, 128), (None, 0.5, 128)];
        for (records, overlap, width) in cases {
            assert_eq!(fitting(records, overlap), width, "{records:?} at {overlap}");
        }
    }

    #[test]
    fn windows_repeat_for_a_batch_and_differ_between_batches_and_passes() {
        let task = Contrast { width: Some(8), ..Contrast::default() };
        let (bounds, steps) = (Bounds::even(2, 40), (0..80).map(|at| at % 40).collect::<Vec<u32>>());
        let draw = |split, epoch, ordinal| {
            Crops::draw(&task, "/s", &DrawKey { seed: 3, split, epoch, ordinal }, &bounds, &steps).unwrap()
        };
        assert_eq!(draw(Split::Train, 1, 2), draw(Split::Train, 1, 2));
        assert_ne!(draw(Split::Train, 1, 2), draw(Split::Train, 1, 3));
        assert_ne!(draw(Split::Train, 1, 2), draw(Split::Train, 2, 2));
        assert_eq!(draw(Split::Validate, 1, 2), draw(Split::Validate, 5, 2), "a validation pass repeats its own");
        let one = draw(Split::Train, 0, 0);
        // Two windows of 8 that share 4 positions.
        assert_eq!((one.lists, one.shared, one.take.len()), (2, 4, 32));
        assert_eq!(one.bounds, Bounds::even(4, 8));
        // Where both windows of a list hold a record, it is the same one.
        for at in (0..one.lists * one.shared).filter(|&at| one.both[at]) {
            let (first, second) = (one.first[at] as usize, one.second[at] as usize);
            assert_eq!((one.take[first], one.steps[first]), (one.take[second], one.steps[second]));
            assert!(first < 16 && second >= 16, "one of each window");
        }
        let hidden = (0..200).map(|ordinal| draw(Split::Train, 0, ordinal).kept.iter().sum::<f32>()).sum::<f32>();
        assert!((hidden / 6400.0 - 0.5).abs() < 0.03, "{hidden}");
    }
}
