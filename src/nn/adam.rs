//! AdamW with gradient clipping and a running average of the weights.

use anyhow::{Result, ensure};
use burn::tensor::{Device, Gradients, Int, Tensor};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ops::Range;

use crate::nn::weights::{self, Spec, Values, WeightPart, Weights};
use crate::nn::{ops, read};
use crate::settings::{JsonSchema, Validate, above_zero, below_one};
use crate::tensors::Bounds;

/// Settings of the optimizer: AdamW, the clipping before it and the average after it.
#[derive(Clone, Copy, Debug, Deserialize, JsonSchema, Validate)]
#[serde(default)]
pub struct AdamSettings {
    /// Step size of AdamW.
    #[garde(range(min = 0.0))]
    pub learning_rate: f64,
    /// Decay of linear weights.
    #[garde(range(min = 0.0))]
    pub weight_decay: f64,
    /// Largest norm of all gradients together. 0 leaves them as they are.
    #[garde(range(min = 0.0))]
    pub clip: f64,
    /// How slowly the running average of the weights forgets. Predictions use the average.
    #[garde(range(min = 0.0), custom(below_one))]
    pub average: f64,
    /// How slowly AdamW's two moments forget.
    #[garde(inner(range(min = 0.0), custom(below_one)))]
    pub betas: [f64; 2],
    /// What AdamW adds to the root of its second moment.
    #[garde(custom(above_zero))]
    pub eps: f64,
}

impl Default for AdamSettings {
    fn default() -> Self {
        Self { learning_rate: 1.5e-4, weight_decay: 0.01, betas: [0.9, 0.95], eps: 1e-8, clip: 0.25, average: 0.995 }
    }
}

/// Which weights decay.
///
/// Linear weight matrices decay. Biases follow `decay_bias` and other weights of one dimension follow `decay_1d`.
/// Embedding tables, queries and gains never decay, nor does a weight whose name holds one of `no_decay`
/// outside the addresses of fields.
#[derive(Clone, Debug, PartialEq, Deserialize, JsonSchema, Validate)]
#[serde(default)]
#[garde(allow_unvalidated)]
pub struct DecayRules {
    /// Decay biases too.
    pub decay_bias: bool,
    /// Decay other weights of one dimension, such as gains, too.
    pub decay_1d: bool,
    /// Weights whose names hold any of these never decay.
    pub no_decay: Vec<String>,
}

impl Default for DecayRules {
    fn default() -> Self {
        Self { decay_bias: false, decay_1d: false, no_decay: vec!["norm".into()] }
    }
}

impl DecayRules {
    /// Whether each weight decays.
    pub fn decays(&self, specs: &[Spec]) -> Vec<bool> {
        let exempt: Vec<String> =
            self.no_decay.iter().filter(|part| !part.is_empty()).map(|part| part.to_lowercase()).collect();
        specs
            .iter()
            .map(|spec| {
                // Every part of a weight plays the same role for another field, so the first one speaks for all.
                let Some(part) = spec.parts.first() else { return spec.decay };
                let name = part.name.to_lowercase();
                // A field called "normal" must not exempt its layers.
                let path: Vec<&str> = name.split('.').filter(|piece| !piece.starts_with('/')).collect();
                let path = path.join(".");
                if exempt.iter().any(|part| path.contains(part.as_str())) {
                    false
                } else if name.rsplit('.').next() == Some("bias") {
                    self.decay_bias
                } else if part.shape.len() <= 1 {
                    self.decay_1d
                } else {
                    spec.decay
                }
            })
            .collect()
    }
}

/// The gradient of every weight, on one device. `None` where a weight got none.
pub type Grads = Vec<Option<Tensor<1>>>;

/// What an optimizer remembers, to carry it across a pause in training. A checkpoint holds the moments and the average as
/// tensors, apart from the rest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptimizerState {
    /// Steps taken, which the running average counts.
    pub updates: i32,
    /// Steps of each weight. A weight without a gradient sits a step out.
    pub counts: Vec<i32>,
    #[serde(skip)]
    pub first: Values,
    #[serde(skip)]
    pub second: Values,
    /// The running average of the weights.
    #[serde(skip)]
    pub mean: Values,
}

/// AdamW, with the gradients clipped before it and a running average of the weights after it.
///
/// The values of all weights lie end to end in one tensor, and so do their moments and averages. So a step is a few
/// operations on a card, however many weights there are.
pub struct Adam {
    settings: AdamSettings,
    updates: i32,
    counts: Vec<i32>,
    decays: Vec<bool>,
    first: Tensor<1>,
    second: Tensor<1>,
    /// The running average.
    mean: Tensor<1>,
    /// Which values are whose.
    weights: Bounds,
    /// The weight each value belongs to.
    weight_ids: Tensor<1, Int>,
    /// Values of weights that grew, whose running average starts over from the weights after the next step.
    fresh: Vec<Range<usize>>,
}

/// The values of all weights end to end.
fn laid(values: &Values, device: &Device) -> Tensor<1> {
    Tensor::from_floats(values.concat().as_slice(), device)
}

impl Adam {
    /// An optimizer whose average starts at `values`. `decays` says which weights decay.
    pub fn new(settings: AdamSettings, decays: Vec<bool>, values: &Values, weights: &Weights) -> Self {
        let zeros: Values = values.iter().map(|values| vec![0.0; values.len()]).collect();
        let counts = vec![0; values.len()];
        let start = OptimizerState { updates: 0, counts, first: zeros.clone(), second: zeros, mean: values.clone() };
        Self::from(settings, decays, start, &weights.device.clone().inner())
    }

    fn from(settings: AdamSettings, decays: Vec<bool>, state: OptimizerState, device: &Device) -> Self {
        let OptimizerState { updates, counts, first, second, mean } = state;
        let weights = Bounds::from_lengths(mean.iter().map(Vec::len));
        let weight_ids = ops::index(weights.run_ids().map(|weight| weight as i64).collect(), device);
        let [first, second, mean] = [first, second, mean].map(|values| laid(&values, device));
        Self { settings, updates, counts, decays, first, second, mean, weights, weight_ids, fresh: Vec::new() }
    }

    pub fn rule(&self) -> AdamSettings {
        self.settings
    }

    /// Move every weight that got a gradient.
    pub fn step(&mut self, weights: &mut Weights, mut grads: Gradients) {
        let grads = weights.grads(&mut grads);
        self.apply(weights, grads);
    }

    /// Move every weight that has a gradient in `grads`, which is on the device of `weights`.
    pub fn apply(&mut self, weights: &mut Weights, grads: Grads) {
        let AdamSettings { learning_rate: rate, weight_decay, betas: [beta1, beta2], eps, average, .. } = self.settings;
        self.updates += 1;
        let blend = 1.0 - average.min((self.updates - 1) as f64 / self.updates as f64);
        let moves: Vec<bool> = grads.iter().map(Option::is_some).collect();
        if !moves.contains(&true) {
            // Only the average moves, towards weights that stay as they are.
            return weights.change(|weights| self.averaged(weights, blend));
        }
        self.counts.iter_mut().zip(&moves).for_each(|(count, &moves)| *count += i32::from(moves));

        // A number for each weight that moves, and `still` for one that sits the step out, laid along their values.
        let (counts, decays, weight_ids) = (&self.counts, &self.decays, &self.weight_ids);
        let along = |still: f64, number: &dyn Fn(usize) -> f64| {
            let each = moves.iter().enumerate().map(|(at, &moves)| if moves { number(at) } else { still } as f32);
            Tensor::<1>::from_floats(&*each.collect::<Vec<_>>(), &weight_ids.device()).select(0, weight_ids.clone())
        };
        let (keep1, keep2) = (along(1.0, &|_| beta1), along(1.0, &|_| beta2));
        // Moments are corrected by the steps their weight took, not by all there were.
        let pace = along(0.0, &|at| rate / (1.0 - beta1.powi(counts[at])));
        let correct = along(1.0, &|at| 1.0 / (1.0 - beta2.powi(counts[at])));
        let kept = along(1.0, &|at| if decays[at] { 1.0 - rate * weight_decay } else { 1.0 });

        let grad = self.clipped(grads);
        self.first = self.first.clone() * keep1.clone() + grad.clone() * (-keep1 + 1.0);
        self.second = self.second.clone() * keep2.clone() + grad.square() * (-keep2 + 1.0);
        let step = self.first.clone() * pace / ((self.second.clone() * correct).sqrt() + eps);
        weights.change(|weights| {
            let values = join(weights) * kept - step;
            self.mean = self.mean.clone() + (values.clone() - self.mean.clone()) * blend;
            self.weights.runs().map(|run| values.clone().slice(run)).collect()
        });
    }

    /// Move the average alone.
    fn averaged(&mut self, weights: Vec<Tensor<1>>, blend: f64) -> Vec<Tensor<1>> {
        if self.weights.total() > 0 {
            let values = join(weights.clone());
            self.mean = self.mean.clone() + (values - self.mean.clone()) * blend;
        }
        weights
    }

    /// The gradients end to end, brought under the limit on their norm together. The norm stays on the device, as
    /// reading it would wait for the device on every step.
    fn clipped(&self, grads: Grads) -> Tensor<1> {
        // Zeros stand for the gradient of a weight that got none. They are a value the device holds: with
        // `Tensor::zeros`, which Burn's fusion writes as a literal, the join loses the failure of its other parts, as
        // when a card runs out of memory.
        let zero = Tensor::<1>::from_floats([0.0], &self.weight_ids.device());
        let each = grads.into_iter().zip(self.weights.runs());
        let each = each.map(|(grad, run)| grad.unwrap_or_else(|| zero.clone().expand([run.len()])));
        let grad = join(each.collect());
        let limit = self.settings.clip;
        if !(limit > 0.0 && limit.is_finite()) {
            return grad;
        }
        let norm = grad.clone().square().sum().sqrt();
        grad * (norm + 1e-6).recip().mul_scalar(limit).clamp_max(1.0)
    }

    /// Follow weights that grew from `before` to `specs`, as a vocabulary's tables grow when it makes room. The moments
    /// of new values start at zero, and each weight keeps its step count. The running average of every part that grew
    /// starts over from the weights after the next step.
    ///
    /// # Errors
    /// If the weights are not the same ones, or one shrank.
    pub fn regrow(&mut self, before: &[Spec], specs: &[Spec]) -> Result<()> {
        ensure!(before.len() == specs.len(), "a network that grew has other weights than before");
        let mut state = self.moments()?;
        for values in [&mut state.first, &mut state.second, &mut state.mean] {
            *values = weights::regrow(before, values, specs, |_: &WeightPart, size| Ok(vec![0.0; size]))?;
        }
        *self = Self::from(self.settings, self.decays.clone(), state, &self.weight_ids.device());
        let shapes: HashMap<&str, &[usize]> =
            before.iter().flat_map(|spec| &spec.parts).map(|part| (part.name.as_str(), &part.shape[..])).collect();
        let mut start = 0;
        for part in specs.iter().flat_map(|spec| &spec.parts) {
            let end = start + part.shape.iter().product::<usize>();
            if shapes.get(part.name.as_str()) != Some(&&part.shape[..]) {
                self.fresh.push(start..end);
            }
            start = end;
        }
        Ok(())
    }

    /// Start the running average of the parts that grew over from the weights as they are, once a step has moved them.
    ///
    /// # Errors
    /// If the device failed in the step behind the weights, as when the card ran out of memory.
    pub fn restart(&mut self, weights: &Weights) -> Result<()> {
        if !self.fresh.is_empty() {
            let values = laid(&weights.values()?, &self.weight_ids.device());
            for part in std::mem::take(&mut self.fresh) {
                self.mean = self.mean.clone().slice_assign(part.clone(), values.clone().slice(part));
            }
        }
        Ok(())
    }

    /// The running average of the weights.
    ///
    /// # Errors
    /// If the device failed in the steps behind it, as when the card ran out of memory.
    pub fn average(&self) -> Result<Values> {
        self.split(&self.mean)
    }

    fn split(&self, tensor: &Tensor<1>) -> Result<Values> {
        let values = read::values(tensor.clone())?;
        Ok(self.weights.runs().map(|run| values[run].to_vec()).collect())
    }

    /// Everything this optimizer remembers.
    ///
    /// # Errors
    /// As [`Adam::average`].
    pub fn moments(&self) -> Result<OptimizerState> {
        let (first, second) = (self.split(&self.first)?, self.split(&self.second)?);
        Ok(OptimizerState { updates: self.updates, counts: self.counts.clone(), first, second, mean: self.average()? })
    }

    /// Remember what another optimizer of the same weights did.
    pub fn restore(&mut self, state: OptimizerState) -> Result<()> {
        let fits = |values: &Values| values.iter().map(Vec::len).eq(self.weights.runs().map(|run| run.len()));
        ensure!(
            state.counts.len() == self.counts.len() && [&state.first, &state.second, &state.mean].into_iter().all(fits),
            "the optimizer's state is for other weights. Resume a run of the same model"
        );
        *self = Self::from(self.settings, self.decays.clone(), state, &self.weight_ids.device());
        Ok(())
    }
}

/// `tensors` end to end, joined in groups of about the square root of their number. Burn's `cat` checks every input for
/// every value it writes, so one `cat` of hundreds of weights would take a sixth of a step.
fn join(tensors: Vec<Tensor<1>>) -> Tensor<1> {
    let size = tensors.len().isqrt().max(1);
    let groups = tensors.chunks(size).map(|group| Tensor::cat(group.to_vec(), 0));
    Tensor::cat(groups.collect(), 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::weights::{Builder, Id, start};
    use crate::tensors::Init;

    fn specs() -> (Builder, Id<2>, Id<1>, Id<1>) {
        let mut builder = Builder::default();
        let a = builder.add::<2>("a", [5, 4], Init::Normal(1.0), true);
        let b = builder.add::<1>("b", [7], Init::Normal(1.0), false);
        let idle = builder.add::<1>("idle", [2], Init::Constant(1.0), true);
        (builder, a, b, idle)
    }

    /// One weight of each rank, pulled toward 3 for `steps` steps.
    fn run(device: &Device, steps: usize) -> (Values, Values) {
        let (builder, a, b, idle) = specs();
        let values = start(&builder.specs, 3);
        let mut weights = Weights::new(&values, device);
        let decays = builder.specs.iter().map(|spec| spec.decay).collect();
        let mut adam =
            Adam::new(AdamSettings { learning_rate: 0.05, ..AdamSettings::default() }, decays, &values, &weights);
        for _ in 0..steps {
            let loss = (weights.get(a) - 3.0).square().sum() + (weights.get(b) - 3.0).square().sum();
            adam.step(&mut weights, loss.backward());
        }
        assert_eq!(weights.get(a).dims(), [5, 4]);
        assert_eq!(weights.get(idle).into_data().try_to_vec::<f32>().unwrap(), vec![1.0, 1.0]);
        assert_eq!(adam.moments().unwrap().counts, vec![steps as i32, steps as i32, 0]);
        (weights.values().unwrap(), adam.average().unwrap())
    }

    /// What torch's AdamW made of the same weights and gradients in six steps, with and without clipping.
    #[test]
    fn weights_and_moments_move_as_torch_moves_them() {
        #[derive(Deserialize)]
        struct Case {
            clip: f64,
            values: Values,
            first: Values,
            second: Values,
        }
        #[derive(Deserialize)]
        struct Fixture {
            learning_rate: f64,
            weight_decay: f64,
            betas: [f64; 2],
            eps: f64,
            decays: Vec<bool>,
            values: Values,
            grads: Vec<Values>,
            cases: Vec<Case>,
        }
        let read: Fixture = serde_json::from_str(include_str!("../../tests/fixtures/adamw.json")).unwrap();
        let Fixture { learning_rate, weight_decay, betas, eps, .. } = read;
        let device = Device::flex();
        for Case { clip, values, first, second } in read.cases {
            let settings = AdamSettings { learning_rate, weight_decay, betas, eps, clip, average: 0.0 };
            let mut weights = Weights::new(&read.values, &device.clone().autodiff());
            let mut adam = Adam::new(settings, read.decays.clone(), &read.values, &weights);
            for grads in &read.grads {
                let grads = grads.iter().map(|grad| Some(Tensor::from_floats(grad.as_slice(), &device)));
                adam.apply(&mut weights, grads.collect());
            }
            let moments = adam.moments().unwrap();
            for (what, ours, theirs) in [
                ("weights", weights.values().unwrap(), values),
                ("first moments", moments.first, first),
                ("second moments", moments.second, second),
            ] {
                let pairs = ours.concat().into_iter().zip(theirs.concat());
                let near = |(one, two): (f32, f32)| (one - two).abs() <= 2e-6 * two.abs() + 1e-7;
                assert!(pairs.clone().all(near), "{what} at clip {clip}: {:?}", pairs.collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn weights_move_to_where_the_loss_falls_and_their_average_trails_them() {
        let device = Device::flex().autodiff();
        let ((early, _), (late, average)) = (run(&device, 1), run(&device, 40));
        let far = |values: &Values| values[..2].concat().iter().map(|value| (value - 3.0).abs()).sum::<f32>();
        assert!(far(&late) < 0.6 * far(&early), "{} {}", far(&late), far(&early));
        assert!(far(&average) > far(&late));
    }

    /// A card moves weights as the CPU does, but for the order in which it sums the clipping norm.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_card_moves_weights_as_the_cpu_does() {
        let on = |device: Device| run(&device.autodiff(), 40);
        let ((cpu, average), (card, other)) = (on(Device::flex()), on(Device::cuda(0)));
        let pairs = cpu.concat().into_iter().zip(card.concat()).chain(average.concat().into_iter().zip(other.concat()));
        for (left, right) in pairs {
            assert!((left - right).abs() < 1e-5, "{left} {right}");
        }
    }

    /// A step the card refused leaves weights, moments and an average that read as its failure, where Burn's own reads
    /// panic: with a gradient for every weight, and with a weight that got none. A fit reads its weights first of all
    /// after a step that grew a vocabulary, so this is where a fit too heavy for the card says so. One buffer of half the
    /// card is more than CubeCL allocates at once, however empty the card is, so the step fills nothing. The buffer is of
    /// random numbers, which need it: zeros are folded into the kernel that reads them, and take no memory.
    #[cfg(feature = "cuda")]
    #[test]
    fn weights_behind_a_step_the_card_refused_read_as_out_of_memory() {
        use crate::nn::read::OutOfMemory;
        use burn::tensor::Distribution;
        let device = Device::cuda(0).autodiff();
        let card = crate::nn::gpu::held(&Device::cuda(0)).expect("a card states its memory").capacity as usize;
        let half = card / 2 / size_of::<f32>();
        let (builder, a, b, idle) = specs();
        let values = start(&builder.specs, 3);
        let fresh = || {
            let weights = Weights::new(&values, &device);
            let decays = builder.specs.iter().map(|spec| spec.decay).collect();
            let adam = Adam::new(AdamSettings::default(), decays, &values, &weights);
            (weights, adam)
        };
        for every in [true, false] {
            let (mut weights, mut adam) = fresh();
            let refused = Tensor::<1>::random([half], Distribution::Default, &device).sum();
            let reached = weights.get(a).sum() + weights.get(b).sum();
            let reached = if every { reached + weights.get(idle).sum() } else { reached };
            adam.step(&mut weights, (reached * refused).backward());
            let read = [
                ("every weight", weights.values().err()),
                ("the first weight", weights.value(0).err()),
                ("the last weight", weights.value(2).err()),
                ("the average", adam.average().err()),
                ("the moments", adam.moments().err()),
            ];
            for (what, error) in read {
                let error = error.unwrap_or_else(|| panic!("{what} read back after a step the card refused"));
                assert!(error.downcast_ref::<OutOfMemory>().is_some(), "{what}: {error:#}");
            }
        }
        // The card carries on: the same weights, placed again, take a step and read back.
        let (mut weights, mut adam) = fresh();
        let loss = (weights.get(a) - 3.0).square().sum();
        adam.step(&mut weights, loss.backward());
        assert_ne!(weights.values().unwrap(), values);
    }

    #[test]
    fn groups_pick_weights_as_relflow_does() {
        let mut builder = Builder::default();
        builder.within("/normal", |builder| {
            builder.within("up", |builder| {
                builder.add::<2>("weight", [2, 2], Init::Constant(0.0), true);
                builder.add::<1>("bias", [2], Init::Constant(0.0), false);
            });
            builder.add::<1>("feed_norm", [2], Init::Constant(1.0), false);
            builder.add::<2>("queries", [2, 2], Init::Constant(0.0), false);
            builder.add::<1>("key_gain", [2], Init::Constant(1.0), false);
        });
        let decays = |groups: DecayRules| groups.decays(&builder.specs);
        assert_eq!(decays(DecayRules::default()), vec![true, false, false, false, false]);
        let all = DecayRules { decay_bias: true, decay_1d: true, ..DecayRules::default() };
        assert_eq!(decays(all), vec![true, true, false, false, true]);
        let none = DecayRules { no_decay: vec!["up".into()], ..DecayRules::default() };
        assert_eq!(decays(none), vec![false, false, false, false, false]);
    }

    #[test]
    fn moments_survive_a_restore() {
        let (builder, a, _, _) = specs();
        let values = start(&builder.specs, 3);
        let mut weights = Weights::new(&values, &Device::flex().autodiff());
        let decays = vec![true, false, true];
        let mut adam = Adam::new(AdamSettings::default(), decays.clone(), &values, &weights);
        let grads = (weights.get(a) - 3.0).square().sum().backward();
        adam.step(&mut weights, grads);
        let mut other = Adam::new(AdamSettings::default(), decays, &values, &weights);
        other.restore(adam.moments().unwrap()).unwrap();
        assert_eq!(other.moments().unwrap(), adam.moments().unwrap());
    }

    #[test]
    fn a_weight_that_grows_keeps_its_moments_and_its_new_values_start_with_none() {
        let table = |rows: usize| {
            let mut builder = Builder::default();
            let a = builder.add::<2>("a", [rows, 2], Init::Normal(1.0), false);
            let b = builder.add::<1>("b", [3], Init::Normal(1.0), true);
            (builder.specs, a, b)
        };
        let (before, a, b) = table(2);
        let values = start(&before, 3);
        let mut weights = Weights::new(&values, &Device::flex().autodiff());
        let mut adam = Adam::new(
            AdamSettings { learning_rate: 0.05, ..AdamSettings::default() },
            vec![false, true],
            &values,
            &weights,
        );
        let pull = |weights: &Weights, a: Id<2>, b: Id<1>| {
            (weights.get(a) - 3.0).square().sum() + (weights.get(b) - 3.0).square().sum()
        };
        for _ in 0..3 {
            let grads = pull(&weights, a, b).backward();
            adam.step(&mut weights, grads);
        }
        let old = adam.moments().unwrap();
        let (after, a, b) = table(4);
        adam.regrow(&before, &after).unwrap();
        let new = adam.moments().unwrap();
        assert_eq!((new.updates, new.counts.clone()), (3, vec![3, 3]), "steps are kept");
        for (old, new) in [(&old.first, &new.first), (&old.second, &new.second), (&old.mean, &new.mean)] {
            assert_eq!(&new[0][..4], &old[0][..], "the first two rows keep what they had");
            assert_eq!(&new[0][4..], &[0.0; 4], "the new rows start at zero");
            assert_eq!(new[1], old[1], "a weight that did not grow keeps all it had");
        }
        let held = weights.values().unwrap();
        let grown = weights::regrow(&before, &held, &after, |_, size| Ok(vec![1.0; size])).unwrap();
        let device = weights.device.clone();
        weights = Weights::new(&grown, &device);
        let grads = pull(&weights, a, b).backward();
        adam.step(&mut weights, grads);
        adam.restart(&weights).unwrap();
        // The running average of the weight that grew starts over from where the step left it.
        let (average, now) = (adam.average().unwrap(), weights.values().unwrap());
        assert_eq!(average[0], now[0]);
        assert_ne!(average[1], now[1]);
    }
}
