//! Runs laid end to end, never padded: the tokens of each list, the records of each row, the cells of each field.

use std::ops::Range;
use std::sync::Arc;

/// Where each of several runs of items starts, and where the last one ends: run `i` is `bounds[i]..bounds[i + 1]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Bounds(Arc<Vec<u32>>);

impl Bounds {
    /// One run of all the items.
    pub fn one(items: usize) -> Self {
        Self::from(vec![0, items as u32])
    }

    /// `count` runs of `size` items each.
    pub fn even(count: usize, size: usize) -> Self {
        Self::from((0..=count).map(|run| (run * size) as u32).collect::<Vec<_>>())
    }

    /// Runs of these many items each.
    pub fn from_lengths(lengths: impl IntoIterator<Item = usize>) -> Self {
        let ends = lengths.into_iter().scan(0, |end, length| {
            *end += length as u32;
            Some(*end)
        });
        Self::from([0].into_iter().chain(ends).collect::<Vec<_>>())
    }

    /// How many runs there are.
    pub fn len(&self) -> usize {
        self.0.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// How many items they hold together.
    pub fn total(&self) -> usize {
        self.0[self.len()] as usize
    }

    /// The items of one run.
    pub fn run(&self, at: usize) -> Range<usize> {
        self.0[at] as usize..self.0[at + 1] as usize
    }

    /// The items of each run, in order.
    pub fn runs(&self) -> impl ExactSizeIterator<Item = Range<usize>> + Clone {
        self.0.windows(2).map(|ends| ends[0] as usize..ends[1] as usize)
    }

    /// The run of each item, in order.
    pub fn run_ids(&self) -> impl Iterator<Item = usize> {
        self.runs().enumerate().flat_map(|(at, run)| run.map(move |_| at))
    }

    /// Blocks of up to `size` items, each within one run: the run, the first item and how many there are.
    pub fn blocks(&self, size: usize) -> Vec<(usize, usize, usize)> {
        let of = |(at, run): (usize, Range<usize>)| {
            let end = run.end;
            run.step_by(size).map(move |first| (at, first, size.min(end - first)))
        };
        self.runs().enumerate().flat_map(of).collect()
    }

    /// What each run holds where its items are runs themselves, which `items` bounds.
    pub fn through(&self, items: &Self) -> Self {
        Self::from(self.0.iter().map(|&item| items.0[item as usize]).collect::<Vec<_>>())
    }

    /// Add the runs of `more` after these.
    pub fn append(&mut self, more: &Self) {
        let base = self.0[self.len()];
        Arc::make_mut(&mut self.0).extend(more.0[1..].iter().map(|end| base + end));
    }
}

/// From where each run starts, and where the last one ends. The first starts at 0.
impl From<Vec<u32>> for Bounds {
    fn from(starts: Vec<u32>) -> Self {
        debug_assert!(starts.first() == Some(&0) && starts.is_sorted(), "runs lie end to end from 0: {starts:?}");
        Self(Arc::new(starts))
    }
}

/// No runs.
impl Default for Bounds {
    fn default() -> Self {
        Self::from(vec![0])
    }
}

#[cfg(test)]
mod tests {
    use super::Bounds;

    #[test]
    fn runs_lie_end_to_end() {
        let bounds = Bounds::from(vec![0, 3, 3, 8]);
        assert_eq!((bounds.len(), bounds.total(), bounds.run(2)), (3, 8, 3..8));
        assert_eq!(bounds.runs().collect::<Vec<_>>(), [0..3, 3..3, 3..8]);
        assert_eq!(bounds.run_ids().collect::<Vec<_>>(), [0, 0, 0, 2, 2, 2, 2, 2]);
        assert_eq!(bounds.blocks(2), [(0, 0, 2), (0, 2, 1), (2, 3, 2), (2, 5, 2), (2, 7, 1)]);
        assert_eq!((Bounds::one(4), Bounds::even(2, 3)), (vec![0, 4].into(), vec![0, 3, 6].into()));
        assert_eq!(Bounds::from_lengths([3, 0, 5]), bounds);
        assert!(Bounds::default().is_empty() && Bounds::default().total() == 0);
    }

    #[test]
    fn runs_join_and_nest() {
        let mut bounds = Bounds::from(vec![0, 2]);
        bounds.append(&vec![0, 0, 3].into());
        assert_eq!(bounds, vec![0, 2, 2, 5].into());
        // Two rows, of one list and of two: the first holds two records and the second three.
        assert_eq!(Bounds::from(vec![0, 1, 3]).through(&bounds), vec![0, 2, 5].into());
    }
}
