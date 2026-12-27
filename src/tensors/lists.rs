//! How the records and lists of a batch lie in it, where the network reads them.

use std::sync::Arc;

use super::Bounds;

/// The position of each row in its list, which rotary attention turns it by: counted, or read from an index.
pub type Positions = Arc<Vec<f32>>;

/// The tokens of a branch laid out in a dense grid, a row of slots for each record, in field order: its input
/// leaves, then each child's summary tokens where they fall.
#[derive(Clone, Debug)]
pub struct Crossing {
    /// Slots of a record.
    pub slots: usize,
    pub records: usize,
    /// Cell of each token, counted record by record. The others are empty.
    pub tokens: Arc<Vec<i64>>,
}

/// Two windows of each list of one branch in one batch.
#[derive(Clone, Debug, PartialEq)]
pub struct Crops {
    /// Token of the branch behind each token of a window: the first windows of every list, then the second ones.
    pub take: Arc<Vec<i64>>,
    /// 0 for a token its window hides, and 1 for the others.
    pub kept: Vec<f32>,
    /// Tokens of each window that holds any.
    pub bounds: Bounds,
    /// Position of each token in its list.
    pub steps: Arc<Vec<u32>>,
    /// Lists whose windows share a record, and the most positions the two windows of one share.
    pub lists: usize,
    pub shared: usize,
    /// For each of those lists and each position shared: the token of the first window there and that of the second, or
    /// the number of tokens where there is none.
    pub first: Arc<Vec<i64>>,
    pub second: Arc<Vec<i64>>,
    /// Whether there is one.
    pub both: Vec<bool>,
    /// How many times the positions of a whole window can be halved, plus one: the scales of time the loss compares at.
    pub scales: usize,
}
