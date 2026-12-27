//! What the layers compute with beside Burn's own operations. It is made of those, so that every device computes it and
//! autodiff gives its gradient. What takes more has a module of its own, such as [`attention`](crate::nn::attention).
//!
//! **No operation reads or makes a tensor without rows.** On a card Burn merges operations into one kernel where their
//! shapes are alike, a single row counting as any number of them (burn-cubecl-fusion 0.22.1). So an operation on one row
//! can join one on none, and then neither is computed, without an error. Whoever may have no rows says what comes of it:
//! [`zeros`] where rows are asked for, and a row of them that stands in where a target has no records.

use burn::tensor::{DType, Device, Distribution, IndexingUpdateOp, Int, Tensor, TensorData, activation};

use crate::nn::cpu;
use crate::nn::gradient::{own_gradient, plain};
use crate::nn::product::rows_by_weight;
use crate::tensors::Bounds;

/// Added under the root of every RMS norm.
pub const EPSILON: f32 = 1e-5;

/// Indices as a tensor.
pub fn index(values: Vec<i64>, device: &Device) -> Tensor<1, Int> {
    let count = values.len();
    Tensor::from_data(TensorData::new(values, [count]), (device, DType::I64))
}

/// Host floats as a `[rows, width]` tensor.
pub fn floats(values: Vec<f32>, width: usize, device: &Device) -> Tensor<2> {
    let rows = values.len() / width.max(1);
    Tensor::from_data(TensorData::new(values, [rows, width]), device)
}

/// Rows of zeros, or none at all. They are handed to the device, where Burn's own zeros are an operation on it.
pub fn zeros(rows: usize, width: usize, device: &Device) -> Tensor<2> {
    floats(vec![0.0; rows * width], width, device)
}

/// Rows of `x`, in any order and any number of times.
pub fn take(x: Tensor<2>, rows: &[i64]) -> Tensor<2> {
    if rows.is_empty() {
        return zeros(0, x.dims()[1], &x.device());
    }
    let rows = index(rows.to_vec(), &x.device());
    #[cfg(feature = "gpu")]
    if x.device() != Device::flex() {
        return crate::nn::rows::take(x, rows);
    }
    x.select(0, rows)
}

/// `count` rows, each the sum of the rows of `x` that `rows` sends to it, or zeros where there is none.
pub fn scatter(x: Tensor<2>, rows: &[i64], count: usize) -> Tensor<2> {
    let ([given, width], device) = (x.dims(), x.device());
    if given == 0 {
        return zeros(count, width, &device);
    }
    let (sums, rows) = (Tensor::zeros([count, width], &device), index(rows.to_vec(), &device));
    if device == Device::flex() {
        return sums.select_assign(0, rows, x, IndexingUpdateOp::Add);
    }
    // `select_assign` gives each column of a card one thread, which walks every row. This has a thread for each value.
    sums.scatter(0, rows.unsqueeze_dim::<2>(1).expand([given, width]), x, IndexingUpdateOp::Add)
}

/// The sum of each list's rows of `x`.
pub fn sum_lists(x: Tensor<2>, lists: &Bounds) -> Tensor<2> {
    let run_ids: Vec<i64> = lists.run_ids().map(|list| list as i64).collect();
    scatter(x, &run_ids, lists.len())
}

/// The mean of each list's rows of `x`, zeros for an empty one.
pub fn mean_lists(x: Tensor<2>, lists: &Bounds) -> Tensor<2> {
    let sizes = lists.runs().map(|list| list.len().max(1) as f32).collect();
    let sizes = floats(sizes, 1, &x.device());
    sum_lists(x, lists) / sizes
}

/// `x @ weight + bias`, the bias `[1, outputs]`.
pub fn linear(x: Tensor<2>, weight: Tensor<2>, bias: Option<Tensor<2>>) -> Tensor<2> {
    let y = matmul(x, weight, MOST_ROWS, rows_by_weight);
    match bias {
        Some(bias) => y + bias,
        None => y,
    }
}

/// `x @ weight + bias`, where each field has weights of its own: `[fields, inputs, outputs]`, and `[fields, 1, outputs]`
/// for the bias. The rows of `x` are the cells of one field after another, as `fields` bounds them. They are multiplied as
/// one batch, in which the fields with fewer cells are padded.
pub fn linear_by_field(x: Tensor<2>, weight: Tensor<3>, bias: Option<Tensor<3>>, fields: &Bounds) -> Tensor<2> {
    let [count, inputs, outputs] = weight.dims();
    let most = fields.runs().map(|cells| cells.len()).max().unwrap_or(0);
    if most == 0 {
        return zeros(0, outputs, &x.device());
    }
    let padded = (count * most != x.dims()[0]).then(|| {
        let starts = (0..count).map(|field| (field * most) as i64);
        fields.runs().zip(starts).flat_map(|(cells, start)| start..start + cells.len() as i64).collect::<Vec<_>>()
    });
    let x = match &padded {
        Some(rows) => scatter(x, rows, count * most),
        None => x,
    };
    let y = matmul(x.reshape([count, most, inputs]), weight, MOST_ROWS, Tensor::matmul);
    let y = match bias {
        Some(bias) => y + bias,
        None => y,
    };
    let y = y.reshape([count * most, outputs]);
    match &padded {
        Some(rows) => take(y, rows),
        None => y,
    }
}

/// The most rows that one matrix product takes. Among the kernels Burn chooses from on a card, the fastest for a small
/// product can be one that fails on more than 65,535 blocks of 32 rows, and Burn then takes it for a large one too
/// (cubek-matmul 0.3.1, on a Tesla T4).
const MOST_ROWS: usize = 1 << 20;

/// `x @ weight` as `multiply` computes it, at most `most` rows of `x` at a time.
fn matmul<const D: usize>(
    x: Tensor<D>,
    weight: Tensor<D>,
    most: usize,
    multiply: fn(Tensor<D>, Tensor<D>) -> Tensor<D>,
) -> Tensor<D> {
    if x.dims()[D - 2] <= most {
        return multiply(x, weight);
    }
    let pieces = x.split(most, D - 2).into_iter().map(|piece| multiply(piece, weight.clone()));
    Tensor::cat(pieces.collect(), D - 2)
}

/// GELU in its tanh form, which is `x * sigmoid(2u)` for `u = √(2/π) (x + 0.044715 x³)`.
pub fn gelu<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    if cpu::predicts(&x) {
        return cpu::gelu(x);
    }
    const TWICE: f32 = 2.0 * 0.797_884_6;
    let at = plain(&x);
    let square = at.clone().square();
    let sigmoid = ((at.clone() * (square.clone() * (-0.044_715 * TWICE) - TWICE)).exp() + 1.0).recip();
    let y = at * sigmoid.clone();
    if !x.device().is_autodiff() {
        return y;
    }
    // One tensor to keep. Of Burn's own GELU autodiff keeps three as large.
    let slope = sigmoid.clone() + y.clone() * (-sigmoid + 1.0) * (square * (3.0 * 0.044_715 * TWICE) + TWICE);
    own_gradient([x], y, |grad| [grad * slope])
}

/// Softmax over the last dimension.
pub fn softmax<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    if cpu::predicts(&x) { cpu::softmax(x) } else { activation::softmax(x, D - 1) }
}

/// `x` over its last dimension divided by its root mean square, times `gain`, which broadcasts.
pub fn rms_norm<const D: usize>(x: Tensor<D>, gain: Tensor<D>) -> Tensor<D> {
    if cpu::predicts(&x) {
        return cpu::rms_norm(x, gain);
    }
    let (rows, scale) = (plain(&x), plain(&gain));
    let size = (rows.clone().square().mean_dim(D - 1) + EPSILON).sqrt();
    let y = rows.clone() / size.clone() * scale.clone();
    own_gradient([x, gain], y, move |grad| {
        // Divided anew for each of the two: Burn merges a product with its sum only where something comes before them.
        let unit = || rows.clone() / size.clone();
        // Summed along whatever the gain broadcasts.
        let along = |sum: Tensor<D>, dim| if scale.dims()[dim] == 1 { sum.sum_dim(dim) } else { sum };
        let of_gain = (0..D).fold(grad.clone() * unit(), along);
        // A step of `x` moves the norm by what of it does not lie along `x`.
        let pull = grad * scale.clone();
        let share = (pull.clone() * unit()).mean_dim(D - 1) / size.clone();
        [(pull - rows.clone() * share) / size, of_gain]
    })
}

/// Zero each value with chance `rate`, and scale the others by `1 / (1 - rate)`, which keeps their expected sum. Only
/// training records gradients, and `x` stays as it is without them.
pub fn dropout(x: Tensor<2>, rate: f32) -> Tensor<2> {
    if rate == 0.0 || !x.device().is_autodiff() {
        return x;
    }
    let draws = Tensor::<2>::random(x.dims(), Distribution::Uniform(0.0, 1.0), &x.device());
    // The gradient keeps the mask, which has a byte a value here, where a mask of floats to multiply by has four.
    x.mask_fill(draws.lower_elem(rate), 0.0) / (1.0 - rate)
}

/// How rotary attention turns the heads of each row, made once for all the layers that read the same rows.
///
/// A head is `dim / 2` points, whose two coordinates are its halves. Turned by an angle, `(a, b)` is `(a, b) cos + (b, a)
/// (-sin, sin)`. So these are cosines and sines for both halves, `[rows, 1, 2, dim / 2]`, of angles that are negative for
/// the first: a sine changes its sign with its angle, and a cosine does not.
#[derive(Clone, Debug)]
pub struct Turns {
    cos: Tensor<4>,
    sin: Tensor<4>,
}

impl Turns {
    /// For heads `dim` wide of rows at `positions`. The first of the `dim / 2` angles is one radian a position, and the
    /// last nearly none.
    pub fn new(positions: &[f32], dim: usize, device: &Device) -> Self {
        let half = dim / 2;
        let pace = |point: usize| 10_000f64.powf(-(point as f64) / half as f64) as f32;
        let paces: Vec<f32> = (0..half).map(|point| -pace(point)).chain((0..half).map(pace)).collect();
        let positions = TensorData::new(positions.to_vec(), [positions.len(), 1, 1, 1]);
        let angles = Tensor::<4>::from_data(positions, device);
        let angles = angles * Tensor::from_data(TensorData::new(paces, [1, 1, 2, half]), device);
        Self { cos: angles.clone().cos(), sin: angles.sin() }
    }

    /// Turn heads `[rows, heads, dim]`.
    pub fn turn(&self, x: Tensor<3>) -> Tensor<3> {
        if cpu::predicts(&x) {
            return cpu::turn(x, self.cos.clone(), self.sin.clone());
        }
        let [rows, heads, dim] = x.dims();
        let points = x.reshape([rows, heads, 2, dim / 2]);
        // Not by cutting the halves apart: the gradient of each cut is a tensor of zeros to write it into, on a card
        // three kernels of their own.
        let other = points.clone().flip([2]);
        (points * self.cos.clone() + other * self.sin.clone()).reshape([rows, heads, dim])
    }
}

/// Sines and cosines of every value at `octaves` doubling frequencies.
pub fn waves(x: Tensor<2>, octaves: usize) -> Tensor<2> {
    let [rows, width] = x.dims();
    let frequencies = (0..octaves).map(|at| 2f32.powi(at as i32 - 8) * std::f32::consts::PI).collect();
    let frequencies = floats(frequencies, octaves, &x.device()).unsqueeze_dim::<3>(0);
    let angles = x.unsqueeze_dim::<3>(2) * frequencies;
    Tensor::cat(vec![angles.clone().sin(), angles.cos()], 2).reshape([rows, width * 2 * octaves])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A product and its gradients, whole on the CPU and at most `most` rows at a time on `device`: the same but for
    /// `rough` of the largest value.
    fn agrees(device: &Device, rows: usize, most: usize, rough: f32) {
        let random = |shape: [usize; 3]| {
            Tensor::<3>::random(shape, Distribution::Uniform(-1.0, 1.0), &Device::flex()).into_data()
        };
        let data = [random([2, rows, 3]), random([2, 3, 4]), random([2, rows, 4])];
        let run = |device: &Device, most: usize| {
            let [x, weight, pull] = data.clone().map(|data| Tensor::<3>::from_data(data, device).require_grad());
            let y = matmul(x.clone(), weight.clone(), most, Tensor::matmul);
            let grads = (y.clone() * pull).sum().backward();
            let found = [y.inner(), x.grad(&grads).unwrap(), weight.grad(&grads).unwrap()];
            found.map(|tensor| tensor.into_data().try_into_vec::<f32>().unwrap())
        };
        for (pieces, whole) in run(device, most).iter().zip(run(&Device::flex().autodiff(), rows)) {
            assert_eq!(pieces.len(), whole.len());
            let scale = whole.iter().fold(1.0f32, |most, value| most.max(value.abs()));
            let far = pieces.iter().zip(&whole).fold(0.0f32, |most, (a, b)| most.max((a - b).abs()));
            assert!(far <= rough * scale, "{far} apart, at scale {scale}");
        }
    }

    fn read<const D: usize>(x: Tensor<D>) -> Vec<f32> {
        x.into_data().try_into_vec::<f32>().unwrap()
    }

    /// Rows taken and rows sent, which are each other's gradients.
    fn takes_and_sends_rows(device: &Device) {
        let x = floats(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, device).require_grad();
        assert_eq!(read(take(x.clone(), &[2, 0, 2])), [5.0, 6.0, 1.0, 2.0, 5.0, 6.0]);
        assert_eq!(read(scatter(x.clone(), &[3, 0, 3], 4)), [3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 6.0, 8.0]);
        let pull = |values: Vec<f32>| floats(values, 2, &device.clone().inner());
        let grad =
            |y: Tensor<2>, pull: Tensor<2>| read(x.grad(&(y * Tensor::from_inner(pull)).sum().backward()).unwrap());
        let found = grad(take(x.clone(), &[2, 0, 2]), pull(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        assert_eq!(found, [3.0, 4.0, 0.0, 0.0, 6.0, 8.0]);
        let found = grad(scatter(x.clone(), &[1, 0, 1], 2), pull(vec![1.0, 2.0, 3.0, 4.0]));
        assert_eq!(found, [3.0, 4.0, 1.0, 2.0, 3.0, 4.0]);
        // A batch may have no rows at all.
        assert_eq!(take(x.clone(), &[]).dims(), [0, 2]);
        assert_eq!(read(scatter(take(x, &[]), &[], 2)), [0.0; 4]);
    }

    /// The share it says is zeroed, the rest scaled up, and the gradient the same mask.
    fn drops_a_quarter(device: &Device) {
        let x = Tensor::<2>::ones([400, 50], device).require_grad();
        let y = dropout(x.clone(), 0.25);
        let grad = read(x.grad(&y.clone().sum().backward()).unwrap());
        let y = read(y);
        let zeros = y.iter().filter(|&&value| value == 0.0).count() as f64 / y.len() as f64;
        assert!((zeros - 0.25).abs() < 0.02, "{zeros} zeroed");
        assert!(y.iter().all(|&value| value == 0.0 || (value - 1.0 / 0.75).abs() < 1e-6));
        assert_eq!(y, grad);
        let x = x.inner();
        assert_eq!(read(dropout(x.clone(), 0.25)), read(x), "only training drops any");
    }

    #[test]
    fn the_cpu_takes_rows_and_drops_values() {
        takes_and_sends_rows(&Device::flex().autodiff());
        drops_a_quarter(&Device::flex().autodiff());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_card_takes_rows_and_drops_values() {
        takes_and_sends_rows(&Device::cuda(0).autodiff());
        drops_a_quarter(&Device::cuda(0).autodiff());
    }

    /// Values and gradients of what tells the graph its slope, against autodiff through Burn's own operations.
    fn slopes_are_right(device: &Device, rough: f32) {
        let random = |shape: [usize; 3]| {
            Tensor::<3>::random(shape, Distribution::Uniform(-6.0, 6.0), &Device::flex()).into_data()
        };
        let data = [random([50, 4, 16]), random([1, 4, 16]), random([50, 4, 16])];
        let run = |device: &Device, function: fn(Tensor<3>, Tensor<3>) -> Tensor<3>| {
            let [x, gain, pull] = data.clone().map(|data| Tensor::<3>::from_data(data, device).require_grad());
            let y = function(x.clone(), gain.clone());
            let grads = (y.clone() * pull).sum().backward();
            let found = [y.inner(), x.grad(&grads).unwrap(), gain.grad(&grads).unwrap()];
            found.map(|tensor| tensor.into_data().try_into_vec::<f32>().unwrap())
        };
        let ours = run(device, |x, gain| rms_norm(gelu(x), gain));
        let burns = run(&Device::flex().autodiff(), |x, gain| {
            let bent = activation::gelu_approximate(x);
            let size = (bent.clone().square().mean_dim(2) + EPSILON).sqrt();
            bent / size * gain
        });
        for ((ours, burns), what) in ours.iter().zip(&burns).zip(["values", "x", "gain"]) {
            let scale = burns.iter().fold(1.0f32, |most, value| most.max(value.abs()));
            let far = ours.iter().zip(burns).fold(0.0f32, |most, (a, b)| most.max((a - b).abs()));
            assert!(ours.len() == burns.len() && far <= rough * scale, "{what}: {far} apart, at scale {scale}");
        }
    }

    #[test]
    fn the_cpu_bends_and_norms_as_burn_does() {
        slopes_are_right(&Device::flex().autodiff(), 1e-5);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_card_bends_and_norms_as_burn_does() {
        slopes_are_right(&Device::cuda(0).autodiff(), 1e-4);
    }

    /// Two rows of a head of three points, whose first coordinates come before the second ones, against the formula.
    fn turns_each_point_by_its_angle(device: &Device) {
        let (positions, head) = ([0.0, 2.5], [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let x = floats([head, head].concat(), 6, device).reshape([2, 1, 6]);
        let got = read(Turns::new(&positions, 6, device).turn(x));
        for (row, position) in positions.iter().enumerate() {
            for point in 0..3 {
                let (sin, cos) = (position * 10_000f32.powf(-(point as f32) / 3.0)).sin_cos();
                let (a, b) = (head[point], head[point + 3]);
                for (at, want) in [(point, a * cos - b * sin), (point + 3, a * sin + b * cos)] {
                    assert!((got[row * 6 + at] - want).abs() < 1e-5, "{} for {want}", got[row * 6 + at]);
                }
            }
        }
    }

    #[test]
    fn the_cpu_turns_each_point_by_its_angle() {
        turns_each_point_by_its_angle(&Device::flex());
        turns_each_point_by_its_angle(&Device::flex().autodiff());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_card_turns_each_point_by_its_angle() {
        turns_each_point_by_its_angle(&Device::cuda(0));
    }

    #[test]
    fn each_field_is_multiplied_by_its_own_weights_however_many_cells_it_has() {
        let device = Device::flex();
        let random = |shape: [usize; 3]| Tensor::<3>::random(shape, Distribution::Uniform(-1.0, 1.0), &device);
        for fields in [vec![0, 5, 10, 15], vec![0, 1, 2, 3], vec![0, 0, 70, 71], vec![0, 0, 0, 0]] {
            let fields = Bounds::from(fields);
            let (x, weight) = (random([1, fields.total(), 6]).squeeze_dim::<2>(0), random([3, 6, 10]));
            let bias = random([3, 1, 10]);
            let whole = linear_by_field(x.clone(), weight.clone(), Some(bias.clone()), &fields);
            assert_eq!(whole.dims(), [fields.total(), 10]);
            for (field, cells) in fields.runs().enumerate().filter(|(_, cells)| !cells.is_empty()) {
                let weight = weight.clone().slice(field..field + 1).squeeze_dim::<2>(0);
                let bias = bias.clone().slice(field..field + 1).squeeze_dim::<2>(0);
                let alone = read(linear(x.clone().slice([cells.clone()]), weight, Some(bias)));
                let own = read(whole.clone().slice([cells]));
                assert!(own.iter().zip(&alone).all(|(a, b)| (a - b).abs() < 1e-5), "{own:?} {alone:?}");
            }
        }
    }

    #[test]
    fn a_product_in_pieces_is_the_whole_one() {
        agrees(&Device::flex().autodiff(), 11, 4, 1e-6);
    }

    /// Newer cards multiply in TF32, whose numbers have a mantissa of 10 bits: a sum over a million rows is 0.4% off.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_card_multiplies_more_rows_than_its_kernels_take() {
        agrees(&Device::cuda(0).autodiff(), 2 * MOST_ROWS + 77, MOST_ROWS, 1e-2);
    }
}
