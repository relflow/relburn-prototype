//! Jacobian descent: several objectives weighed so that no step works against any of them.
//!
//! `jacobian=True` weighs each objective's loss by UPGrad before the optimizer steps (Quinton and Rey, "Jacobian Descent
//! for Multi-Objective Optimization"). Every objective's gradient is projected onto the cone of directions that improve
//! all objectives, and the projections are added up. Only the Gramian of the gradients, their inner products, is needed
//! to find the weights. The step is the gradient of the weighed sum of the losses, so the optimizer is the usual one.

use anyhow::{Result, ensure};
use ndarray::{Array1, Array2};

/// What the diagonal of a Gramian gains once its trace is 1, so that every projection has one answer. A Gramian with a
/// trace below it counts as zero.
const RIDGE: f32 = 1e-4;

/// The most times a projection goes over its weights.
const SWEEPS: usize = 10_000;

/// UPGrad's weight of each objective, given the Gramian of their gradients: 1 for each where they agree.
pub fn weights(gramian: &Array2<f32>) -> Result<Array1<f64>> {
    ensure!(
        gramian.iter().all(|value| value.is_finite()),
        "Jacobian objective gradients are not finite; check loss scales and training precision"
    );
    let (count, trace) = (gramian.nrows(), gramian.diag().sum());
    let scale = if trace < RIDGE { 0.0 } else { 1.0 / f64::from(trace) };
    let mut scaled = gramian.mapv(|value| f64::from(value) * scale);
    scaled.diag_mut().map_inplace(|value| *value += f64::from(RIDGE));
    Ok((0..count).fold(Array1::zeros(count), |sum, objective| sum + project(&scaled, objective)))
}

/// The projection of one objective's gradient, as weights of all the gradients: of those that are nowhere below 0, and
/// not below 1 at the objective itself, the ones that make the shortest sum, `w'Gw`.
fn project(gramian: &Array2<f64>, objective: usize) -> Array1<f64> {
    let least = Array1::from_shape_fn(gramian.nrows(), |at| if at == objective { 1.0 } else { 0.0 });
    let mut weights = least.clone();
    // Each weight in turn takes its best value given the others, until none moves.
    for _ in 0..SWEEPS {
        let mut moved = 0.0f64;
        for at in 0..weights.len() {
            let best = weights[at] - gramian.row(at).dot(&weights) / gramian[[at, at]];
            let next = best.max(least[at]);
            moved = moved.max((next - weights[at]).abs());
            weights[at] = next;
        }
        if moved < 1e-9 {
            break;
        }
    }
    weights
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn gradients_that_agree_keep_their_plain_sum() {
        let gradients = array![[1.0f32, 0.0], [2.0, 0.0]];
        let found = weights(&gradients.dot(&gradients.t())).unwrap();
        assert!(found.iter().all(|weight| (weight - 1.0).abs() < 1e-3), "{found}");
        let none = weights(&Array2::zeros((2, 2))).unwrap();
        assert!(none.iter().all(|weight| (weight - 1.0).abs() < 1e-9), "{none}");
    }

    #[test]
    fn gradients_that_conflict_are_weighed_so_that_neither_gets_worse() {
        let gradients = array![[1.0f32, 0.0], [-0.8, 0.6]];
        let found = weights(&gradients.dot(&gradients.t())).unwrap();
        let step = found.mapv(|weight| weight as f32).dot(&gradients);
        assert!(gradients.dot(&step).iter().all(|&along| along >= -1e-3), "{found}");
        assert!(found.iter().all(|&weight| weight >= 1.0), "{found}");
    }

    /// Gramians, and what `UPGradWeighting` of TorchJD 0.18.2 makes of them. The last has two objectives nearly opposed.
    #[test]
    fn weights_are_those_of_torchjd() {
        let cases = [
            (array![[2.151_261_6, -1.468_622], [-1.468_622, 14.670_519]], array![1.682_146_1, 1.100_095_5]),
            (
                array![
                    [6.042_638, -12.333_801, -1.614_468_8, 9.543_143],
                    [-12.333_801, 47.219_54, 1.335_508_3, -41.287_903],
                    [-1.614_468_8, 1.335_508_3, 56.747_56, 13.612_229],
                    [9.543_143, -41.287_903, 13.612_229, 132.910_84]
                ],
                array![3.619_681_6, 2.344_078_5, 1.019_773_5, 1.195_345_4],
            ),
            (
                array![
                    [4.682_021, -4.707_06, 0.245_292_66],
                    [-4.707_06, 4.748_047, -0.381_521_7],
                    [0.245_292_66, -0.381_521_7, 21.875_326]
                ],
                array![8.090_946, 8.101_578, 1.012_251],
            ),
        ];
        for (gramian, want) in cases {
            let found = weights(&gramian).unwrap();
            let close = found.iter().zip(&want).all(|(found, want): (&f64, &f64)| (found - want).abs() < 1e-4 * want);
            assert!(close, "{found} for {want}");
        }
    }
}
