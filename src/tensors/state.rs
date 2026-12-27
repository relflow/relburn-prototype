//! What a cell holds, as the row of the state embedding it reads, and how much each state or class weighs in a loss.

pub const VALUED: usize = 0;
pub const NULL: usize = 1;
/// A position past the last record of a list. Lists are read as they are, so no batch holds one: only a profile counts
/// them, up to the room a branch has.
pub const PADDED: usize = 2;
/// A value the encoder is not shown, so that the model learns to say what it was.
pub const MASKED: usize = 3;
/// A value that means nothing to its type, such as NaN for a number.
pub const OTHER: usize = 4;
/// Distinct states: the rows of the state embedding.
pub const COUNT: usize = 5;

/// Loss weight of each class: rarer classes weigh more, and the average cell weighs one. A class
/// never seen counts as seen once.
///
/// A model taught with these weights says how likely each class is times its weight. So whoever reads a chance off its
/// logits first takes the logarithm of the class's weight off each.
pub fn balance(counts: &[u64]) -> Vec<f64> {
    let counts: Vec<f64> = counts.iter().map(|&count| count.max(1) as f64).collect();
    let total: f64 = counts.iter().sum();
    let roots: f64 = counts.iter().map(|count| count.sqrt()).sum();
    counts.iter().map(|count| total / roots / count.sqrt()).collect()
}
