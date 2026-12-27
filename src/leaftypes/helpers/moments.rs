//! The count, mean and variance of a stream of values, folded in batch by batch. Fields of numbers measure their values
//! with it, Vector its coordinates, and Coordinates the axes of its unit vectors.

use serde::{Deserialize, Serialize};

/// Count, mean and population variance of a stream of values.
///
/// It saves as `{"count", "mean", "var"}`. With nothing learned the variance is 1, so that a field
/// without values standardizes as it is.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Moments {
    pub count: u64,
    pub mean: f64,
    pub var: f64,
}

impl Default for Moments {
    fn default() -> Self {
        Self { count: 0, mean: 0.0, var: 1.0 }
    }
}

impl Moments {
    /// The moments of a batch's finite values: NaN and the infinities are left out, and a batch with no finite value
    /// has count, mean and variance 0.
    pub fn of(values: &[f64]) -> Self {
        let finite = || values.iter().filter(|value| value.is_finite());
        let count = finite().count() as f64;
        let mean = finite().sum::<f64>() / count.max(1.0);
        let var = finite().map(|value| (value - mean).powi(2)).sum::<f64>() / count.max(1.0);
        Self { count: count as u64, mean, var }
    }

    /// Fold in a batch's moments by Chan's merge. A batch with no values changes nothing.
    pub fn merge(&mut self, batch: &Moments) {
        if batch.count == 0 {
            return;
        }
        let (old, new) = (self.count as f64, batch.count as f64);
        let share = new / (old + new);
        let gap = batch.mean - self.mean;
        self.var = (1.0 - share) * self.var + share * batch.var + gap * gap * share * (1.0 - share);
        self.mean += gap * share;
        self.count += batch.count;
    }

    /// Fold in a batch of values: its finite ones.
    pub fn learn(&mut self, values: &[f64]) {
        self.merge(&Self::of(values));
    }

    /// Standard deviation, kept above zero so that a constant field standardizes to 0.
    pub fn scale(&self) -> f64 {
        self.var.sqrt().max(1e-12 * (self.mean.abs() + 1.0))
    }

    /// How many standard deviations `value` lies from the mean.
    pub fn standardize(&self, value: f64) -> f64 {
        (value - self.mean) / self.scale()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// relflow 0.7's moments of fixed batches, and its running moments after each, written by
    /// tests/python/test_statistics.py.
    const ONLINE: &str = include_str!("../../../tests/fixtures/online.json");

    /// A value as the fixture writes it: a number, or NaN or an infinity as text.
    fn value(written: &Value) -> f64 {
        written.as_f64().unwrap_or_else(|| written.as_str().unwrap().parse().unwrap())
    }

    #[test]
    fn moments_fold_in_as_relflows_do() {
        let fixture: Value = serde_json::from_str(ONLINE).unwrap();
        let mut compared = 0;
        for case in fixture["moments"].as_array().unwrap() {
            let mut running = Moments::default();
            for (at, step) in case["steps"].as_array().unwrap().iter().enumerate() {
                let values: Vec<f64> = step["values"].as_array().unwrap().iter().map(value).collect();
                let batch = Moments::of(&values);
                running.merge(&batch);
                for (ours, theirs) in [(batch, &step["batch"]), (running, &step["running"])] {
                    let (mean, var) = (theirs["mean"].as_f64().unwrap(), theirs["var"].as_f64().unwrap());
                    // Rounding differs from relflow's lerp. Far from zero, the mean's last bit moves the
                    // variance by about the mean's magnitude times the spread.
                    let spread = var.sqrt();
                    let near = (ours.mean - mean).abs() <= 1e-12 * (mean.abs() + spread)
                        && (ours.var - var).abs() <= 1e-12 * (var + mean.abs() * spread);
                    assert_eq!(ours.count, theirs["count"].as_u64().unwrap(), "{}, batch {at}", case["case"]);
                    assert!(near, "{}, batch {at}: {ours:?} against relflow's {theirs}", case["case"]);
                    compared += 1;
                }
            }
        }
        assert_eq!(compared, 102);
    }

    #[test]
    fn a_first_batch_gives_its_own_moments() {
        let values = [3.5, -1.25, f64::NAN, 8.0, 0.5];
        let mut running = Moments::default();
        running.learn(&values);
        assert_eq!(running, Moments::of(&values));
        assert_eq!(running.count, 4);
    }

    #[test]
    fn moments_agree_however_values_are_split() {
        let values: Vec<f64> = (0..1000).map(|at| ((at * 7919) % 1013) as f64 / 7.0 + 1e6).collect();
        let mut whole = Moments::default();
        whole.learn(&values);
        let mut parts = Moments::default();
        values.chunks(37).for_each(|chunk| parts.learn(chunk));
        assert!((whole.mean - parts.mean).abs() < 1e-8);
        assert!((whole.var - parts.var).abs() / whole.var < 1e-9);
        let mean = values.iter().sum::<f64>() / 1000.0;
        let var = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / 1000.0;
        assert!((whole.mean - mean).abs() < 1e-8 && (whole.var - var).abs() / var < 1e-9);
    }
}
