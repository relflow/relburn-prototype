//! Values that a number piles up at, told apart from the rest of them: `hurdle=` of Number and Ordinal.
//!
//! Many numbers hold one value far more often than any other: the refund that was not paid, the event nobody joined, a
//! share of none or of all. A regression answers something between that value and the rest, which is seldom true. With
//! a hurdle a head also learns, by cross-entropy, how likely each such value is, and how likely none of them.
//!
//! A cell at the hurdle is in a state of its own, with no number to learn, so the number is that of the cells that
//! clear it. The answer is one for the whole:
//! - A median is the value itself once that is at least as likely as not. With a chance `p` of zero below a half it is
//!   not the median of the amounts, but their quantile at `(1/2 - p) / (1 - p)`. So each cell teaches its number at
//!   that [`level`](Hurdle::level), by the chances the head gives it as it learns.
//! - A mean is the mean of the values and the number, each by its chance ([`blend`](Hurdle::blend)).

use anyhow::{Result, ensure};
use burn::tensor::{Int, Tensor, activation};

use super::classes::softmax;

/// How likely one of the values must be to be the answer.
const LIKELY: f32 = 0.5;

/// The values a number piles up at: one, or several.
#[derive(Clone, Debug, PartialEq)]
pub struct Hurdle(Vec<f64>);

/// Which side of the hurdle a prediction is decided to be on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Side {
    /// At one of its values.
    At(f64),
    /// At none of them.
    Clear,
}

impl Hurdle {
    /// A hurdle at `values`.
    ///
    /// # Errors
    /// If there is none, or if one is not finite or comes twice.
    pub fn new(values: Vec<f64>) -> Result<Self> {
        ensure!(!values.is_empty(), "hurdle must name a value, or several. Leave it out for none");
        for (at, value) in values.iter().enumerate() {
            ensure!(value.is_finite(), "hurdle must name finite values, got {value}");
            ensure!(!values[..at].contains(value), "hurdle must name each value once");
        }
        Ok(Self(values))
    }

    pub fn values(&self) -> &[f64] {
        &self.0
    }

    /// Scores a head gives a cell: one for each value, and one for none of them.
    pub fn width(&self) -> usize {
        self.0.len() + 1
    }

    /// The score that is a number's own: its value's place, or the last for none. A value counts as a float32 column
    /// holds it, too.
    pub fn side(&self, number: f64) -> i64 {
        let at = |&value: &f64| number == value || number == f64::from(value as f32);
        self.0.iter().position(at).unwrap_or(self.0.len()) as i64
    }

    /// Whether a number is one of the values.
    pub fn holds(&self, number: f64) -> bool {
        self.side(number) < self.0.len() as i64
    }

    /// What each cell counts for in the mean over those that clear the hurdle, by the sides they are on.
    pub fn shares(&self, sides: Tensor<1, Int>) -> Tensor<2> {
        let clear = sides.equal_elem(self.0.len() as i64).float().unsqueeze_dim(1);
        clear.clone() / clear.sum().clamp_min(1.0).unsqueeze_dim(1)
    }

    /// Which quantile of what clears the hurdle is the median of the whole, as a level from 0 to 1, for cells that a
    /// head answers with `numbers` and gives these `scores`.
    pub fn level(&self, numbers: Tensor<2>, scores: Tensor<2>) -> Tensor<2> {
        let [cells, _] = scores.dims();
        let chances = activation::softmax(scores, 1);
        let chance = |place: usize| chances.clone().slice([0..cells, place..place + 1]);
        let clear = chance(self.0.len());
        // A half of the whole lies below its median: the values below it by their chances, and of the amounts the rest.
        let values = self.0.iter().enumerate();
        let rest = values.fold(clear.zeros_like() + LIKELY, |rest, (place, &value)| {
            rest - chance(place).mask_fill(numbers.clone().lower_equal_elem(value), 0.0)
        });
        (rest / clear.clamp_min(f32::MIN_POSITIVE)).clamp(0.0, 1.0)
    }

    /// `numbers`, or the value that each is decided to be at, on a device: the first of two as likely as not.
    pub fn decide(&self, numbers: Tensor<2>, scores: Tensor<2>) -> Tensor<2> {
        let [cells, _] = scores.dims();
        let chances = activation::softmax(scores, 1);
        let at = |place: usize| chances.clone().slice([0..cells, place..place + 1]).greater_equal_elem(LIKELY);
        let values = self.0.iter().enumerate().rev();
        values.fold(numbers, |numbers, (place, &value)| numbers.mask_fill(at(place), value))
    }

    /// The mean of the whole, on a device, where `numbers` are the means of what clears the hurdle.
    pub fn blend(&self, numbers: Tensor<2>, scores: Tensor<2>) -> Tensor<2> {
        let [cells, _] = scores.dims();
        let chances = activation::softmax(scores, 1).cast(numbers.dtype());
        let chance = |place: usize| chances.clone().slice([0..cells, place..place + 1]);
        let values = self.0.iter().enumerate();
        values.fold(numbers * chance(self.0.len()), |sum, (place, &value)| sum + chance(place) * value)
    }

    /// The side each cell is decided to be on, and its chance to be at none of the values, from a head's scores back on
    /// the host.
    pub fn read(&self, scores: &[f32]) -> Vec<(Side, f32)> {
        let cell = |chances: Vec<f32>| {
            let side = (0..self.0.len()).find(|&place| chances[place] >= LIKELY);
            (side.map_or(Side::Clear, |place| Side::At(self.0[place])), chances[self.0.len()])
        };
        self.chances(scores).map(cell).collect()
    }

    /// [`blend`](Hurdle::blend), back on the host.
    pub fn blended(&self, numbers: &[f64], scores: &[f32]) -> Vec<f64> {
        let cell = |(number, chances): (&f64, Vec<f32>)| {
            self.0.iter().chain([number]).zip(chances).map(|(value, chance)| value * f64::from(chance)).sum()
        };
        numbers.iter().zip(self.chances(scores)).map(cell).collect()
    }

    /// Each cell's chances to be at one of the values, and last at none, from a head's scores.
    fn chances(&self, scores: &[f32]) -> impl Iterator<Item = Vec<f32>> {
        scores.chunks_exact(self.width()).map(softmax)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    #[test]
    fn a_hurdle_names_finite_values_once() {
        for (values, said) in [
            (vec![], "must name a value"),
            (vec![f64::NAN], "finite"),
            (vec![0.0, f64::INFINITY], "finite"),
            (vec![1.0, 0.0, 1.0], "each value once"),
        ] {
            let error = Hurdle::new(values).unwrap_err().to_string();
            assert!(error.contains(said), "{error}");
        }
    }

    #[test]
    fn a_number_is_at_a_value_as_its_column_holds_it() {
        let hurdle = Hurdle::new(vec![0.0, 0.1]).unwrap();
        let sides = [0.0, -0.0, 0.1, f64::from(0.1f32), 0.100001, -3.0].map(|number| hurdle.side(number));
        assert_eq!(sides, [0, 0, 1, 1, 2, 2]);
    }

    #[test]
    fn the_likelier_side_answers_alike_on_a_device_and_on_the_host() {
        let hurdle = Hurdle::new(vec![0.0, 1.0]).unwrap();
        // Chances of zero, of one and of neither: a zero, a one, two that zero wins at a half, and two that clear both.
        let chances: [[f32; 3]; 6] = [
            [0.7, 0.2, 0.1],
            [0.1, 0.6, 0.3],
            [0.5, 0.25, 0.25],
            [0.5, 0.5, 1e-30],
            [0.4, 0.4, 0.2],
            [0.05, 0.05, 0.9],
        ];
        let scores: Vec<f32> = chances.iter().flatten().map(|chance| chance.ln() + 3.0).collect();
        let read = hurdle.read(&scores);
        let sides: Vec<Side> = read.iter().map(|(side, _)| *side).collect();
        let (zero, one) = (Side::At(0.0), Side::At(1.0));
        assert_eq!(sides, [zero, one, zero, zero, Side::Clear, Side::Clear]);
        assert!(read.iter().zip(&chances).all(|((_, clear), chance)| (clear - chance[2]).abs() < 1e-6));
        let device = Device::flex();
        let numbers = Tensor::<1>::from_floats([7.0; 6], &device).reshape([6, 1]);
        let scores = Tensor::<1>::from_floats(scores.as_slice(), &device).reshape([6, 3]);
        let decided = hurdle.decide(numbers, scores).into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(decided, [0.0, 1.0, 0.0, 0.0, 7.0, 7.0]);
    }

    /// Numbers beyond a hurdle at zero and at ten, answered with 4, or below or above them both.
    #[test]
    fn a_number_is_learned_at_the_level_that_is_the_median_of_the_whole() {
        let hurdle = Hurdle::new(vec![0.0, 10.0]).unwrap();
        let cases: [(f32, [f32; 3], f32); 6] = [
            // Three tenths of the whole are zeros, so its median has two of the six tenths between below it.
            (4.0, [0.3, 0.1, 0.6], 1.0 / 3.0),
            (4.0, [1e-9, 1e-9, 1.0], 0.5),
            // Nothing between is the median where a half are zeros, or tens.
            (4.0, [0.6, 0.1, 0.3], 0.0),
            (4.0, [0.1, 0.6, 0.3], 1.0),
            // Below both nothing takes from the half, and above them both do.
            (-4.0, [0.2, 0.2, 0.6], 5.0 / 6.0),
            (40.0, [0.2, 0.2, 0.6], 1.0 / 6.0),
        ];
        let device = Device::flex();
        let numbers = cases.map(|(number, ..)| number);
        let numbers = Tensor::<1>::from_floats(numbers, &device).reshape([6, 1]);
        let scores: Vec<f32> = cases.iter().flat_map(|(_, chances, _)| chances.map(f32::ln)).collect();
        let scores = Tensor::<1>::from_floats(scores.as_slice(), &device).reshape([6, 3]);
        let levels = hurdle.level(numbers, scores).into_data().try_to_vec::<f32>().unwrap();
        for (found, (number, chances, level)) in levels.iter().zip(cases) {
            assert!((found - level).abs() < 1e-5, "{number} {chances:?}: {found} for {level}");
        }
    }

    #[test]
    fn the_mean_of_the_whole_is_alike_on_a_device_and_on_the_host() {
        let hurdle = Hurdle::new(vec![0.0, 1.0]).unwrap();
        let chances: [f32; 6] = [0.5, 0.2, 0.3, 0.0, 0.1, 0.9];
        let scores = chances.map(|chance| chance.max(1e-30).ln() - 2.0);
        let device = Device::flex();
        let numbers = Tensor::<1>::from_floats([7.0, -5.0], &device).reshape([2, 1]);
        let there = hurdle.blend(numbers, Tensor::<1>::from_floats(scores, &device).reshape([2, 3]));
        let there = there.into_data().try_to_vec::<f32>().unwrap();
        for ((here, there), mean) in hurdle.blended(&[7.0, -5.0], &scores).into_iter().zip(there).zip([2.3, -4.4]) {
            assert!((here - mean).abs() < 1e-5 && (f64::from(there) - mean).abs() < 1e-5, "{here} {there} {mean}");
        }
    }
}
