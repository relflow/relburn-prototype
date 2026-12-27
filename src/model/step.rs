//! What a step makes of its batches: their losses, and one gradient for each weight.
//!
//! Every device takes a share of the batches, one at a time, and adds up their gradients. The step's gradient is their
//! sum over the batches of a whole step. Under Jacobian descent the objectives' losses are weighed first
//! ([`jacobian`]), so that no step works against any of them.

use anyhow::{Context, Result};
use burn::tensor::{Device, Tensor};
use itertools::Itertools;
use ndarray::{Array1, Array2};
use std::collections::BTreeMap;

use crate::data::encode::Batch;
use crate::model::jacobian;
use crate::model::network::{Loss, Network};
use crate::nn::adam::Grads;
use crate::nn::read;
use crate::nn::stream::DeviceStream;
use crate::nn::weights::{self, Weights};

/// Losses by the place of their objective in [`Schema::objectives`](crate::schema::Schema::objectives) and their key,
/// such as `loss.state`. An objective that was not asked for has none.
pub type ObjectiveLosses = BTreeMap<(usize, &'static str), Tensor<1>>;

/// What a step comes to.
pub struct Step {
    /// The mean gradient over the batches of a whole step.
    pub grads: Grads,
    /// The mean loss over the rows of the batches that asked for any objective, and how many rows those are. `None`
    /// where no batch did.
    pub loss: Option<(Tensor<1>, usize)>,
    /// The mean of each objective's losses over the batches that have it.
    pub objectives: ObjectiveLosses,
}

/// What one batch cost, without gradients.
struct BatchLoss {
    total: Tensor<1>,
    rows: usize,
    objectives: ObjectiveLosses,
}

/// The gradients of one batch and what it cost, or nothing for a batch that asks nothing of any objective.
type Scores = Option<(Grads, BatchLoss)>;

impl BatchLoss {
    fn new(loss: &Loss, rows: usize) -> Self {
        let scored = loss.each.iter().enumerate().filter_map(|(at, scored)| Some((at, scored.as_ref()?)));
        let losses = scored.flat_map(|(at, scored)| scored.losses.iter().map(move |(key, loss)| ((at, *key), loss)));
        let objectives = losses.map(|(key, loss)| (key, loss.clone().inner())).collect();
        Self { total: loss.total.clone().inner(), rows, objectives }
    }
}

/// Run the batches of a step, each device every n-th of them. A whole step has `size` batches; there may be fewer at the
/// end of an epoch. `streams` has a stream of work for every device after the first.
pub fn run(
    network: &Network,
    weights: &[&Weights],
    streams: &[DeviceStream],
    batches: Vec<Batch>,
    size: usize,
    weigh: bool,
) -> Result<Step> {
    let mut sums: Vec<Option<Grads>> = vec![None; weights.len()];
    let mut costs = Vec::with_capacity(batches.len());
    for round in &batches.into_iter().chunks(weights.len()) {
        let round = round.collect();
        let scores = match weigh {
            true => weighed(network, weights, streams, round)?,
            false => side_by_side(network, weights, streams, round)?,
        };
        for (sum, scores) in sums.iter_mut().zip(scores) {
            let Some((grads, cost)) = scores else { continue };
            *sum = Some(add(sum.take(), grads));
            costs.push(cost);
        }
    }
    let main = weights[0].device.clone().inner();
    let mut grads = None;
    for sum in sums.into_iter().flatten() {
        let moved = sum.into_iter().map(|grad| grad.map(|grad| weights::moved(grad, &main)).transpose());
        grads = Some(add(grads, moved.collect::<Result<_>>()?));
    }
    let grads = grads.unwrap_or_else(|| vec![None; weights[0].len()]);
    let share = |grad: Tensor<1>| if size == 1 { grad } else { grad / size as f32 };
    let (loss, objectives) = mean(costs, &main)?;
    Ok(Step { grads: grads.into_iter().map(|grad| grad.map(share)).collect(), loss, objectives })
}

/// The mean loss over the rows of some batches, with how many those are, and the mean of each objective's losses over
/// the batches that have it.
fn mean(costs: Vec<BatchLoss>, main: &Device) -> Result<(Option<(Tensor<1>, usize)>, ObjectiveLosses)> {
    let rows: usize = costs.iter().map(|cost| cost.rows).sum();
    let (mut losses, mut objectives) = (Vec::new(), BTreeMap::<_, Vec<_>>::new());
    for cost in costs {
        // The loss of a lone batch stays as it is, to the last digit, as its share is 1.
        losses.push(weights::moved(cost.total, main)? * (cost.rows as f32 / rows as f32));
        for (key, loss) in cost.objectives {
            objectives.entry(key).or_default().push(weights::moved(loss, main)?);
        }
    }
    let loss = losses.into_iter().reduce(|sum, loss| sum + loss);
    let objectives = objectives.into_iter().map(|(key, losses)| (key, Tensor::cat(losses, 0).mean()));
    Ok((loss.map(|loss| (loss, rows)), objectives.collect()))
}

/// Score one batch on each device at the same time.
fn side_by_side(
    network: &Network,
    weights: &[&Weights],
    streams: &[DeviceStream],
    batches: Vec<Batch>,
) -> Result<Vec<Scores>> {
    let score = |weights: &Weights, batch: Batch| -> Result<Scores> {
        let rows = batch.rows;
        let loss = network.loss(weights, batch)?;
        let asked = loss.each.iter().any(Option::is_some);
        Ok(asked.then(|| (weights.grads(&mut loss.total.backward()), BatchLoss::new(&loss, rows))))
    };
    let mut batches = batches.into_iter();
    let Some(own) = batches.next() else { return Ok(Vec::new()) };
    std::thread::scope(|scope| {
        let others = weights[1..].iter().zip(streams).zip(batches);
        let others: Vec<_> = others
            .map(|((weights, stream), batch)| scope.spawn(move || stream.run(|| score(weights, batch))))
            .collect();
        let first = score(weights[0], own);
        let others =
            others.into_iter().map(|other| other.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)));
        std::iter::once(first).chain(others).collect()
    })
}

/// [`side_by_side`] under Jacobian descent. The devices agree on one weighing for the batches they take together, by
/// what each objective's gradient adds up to over the devices.
///
/// Burn cannot keep a graph for a second backward pass, so each objective's gradient comes from a forward pass of its
/// own, and that of the weighed losses from one more. The devices take their turns one after another.
fn weighed(
    network: &Network,
    weights: &[&Weights],
    streams: &[DeviceStream],
    batches: Vec<Batch>,
) -> Result<Vec<Scores>> {
    let asked: Vec<Vec<bool>> = batches.iter().map(asks).collect();
    let count = asked.first().map_or(0, Vec::len);
    let objectives: Vec<usize> = (0..count).filter(|&objective| asked.iter().any(|asked| asked[objective])).collect();
    if objectives.len() < 2 {
        return side_by_side(network, weights, streams, batches);
    }
    let size = network.specs.iter().map(|spec| spec.shape.iter().product::<usize>()).sum();
    // The objectives' gradients, one a row.
    let mut gradients = Array2::<f32>::zeros((objectives.len(), size));
    for (mut gradient, &objective) in gradients.rows_mut().into_iter().zip(&objectives) {
        for ((weights, batch), asked) in weights.iter().zip(&batches).zip(&asked) {
            if asked[objective] {
                let scored = network.loss(weights, batch.clone())?.each.swap_remove(objective);
                let loss = scored.context("an objective of Jacobian descent lost its loss between passes")?.total();
                gradient += &row(network, weights.grads(&mut loss.backward()))?;
            }
        }
    }
    let shares = jacobian::weights(&gradients.dot(&gradients.t()))?;
    let score = |(weights, batch): (&&Weights, Batch)| -> Result<Scores> {
        let rows = batch.rows;
        let loss = network.loss(weights, batch)?;
        let own = |(&objective, &share): (&usize, &f64)| Some(loss.each[objective].as_ref()?.total() * share);
        let weighed = objectives.iter().zip(&shares).filter_map(own).reduce(|sum, loss| sum + loss);
        Ok(weighed.map(|weighed| (weights.grads(&mut weighed.backward()), BatchLoss::new(&loss, rows))))
    };
    weights.iter().zip(batches).map(score).collect()
}

/// Which objectives a batch asks for, in the order of [`Schema::objectives`](crate::schema::Schema::objectives).
fn asks(batch: &Batch) -> Vec<bool> {
    let targets = batch.truths.iter().map(|truth| !truth.states.is_empty());
    targets.chain(batch.crops.iter().map(Option::is_some)).collect()
}

/// A gradient of all the weights as one row of numbers on the host, zeros where a weight got none.
fn row(network: &Network, grads: Grads) -> Result<Array1<f32>> {
    let mut row = Vec::new();
    for (spec, grad) in network.specs.iter().zip(grads) {
        match grad {
            Some(grad) => row.extend(read::values(grad)?),
            None => row.resize(row.len() + spec.shape.iter().product::<usize>(), 0.0),
        }
    }
    Ok(row.into())
}

/// Add the gradients of one batch to those of others.
fn add(sum: Option<Grads>, more: Grads) -> Grads {
    let Some(sum) = sum else { return more };
    let add = |(sum, more)| match (sum, more) {
        (Some(sum), Some(more)) => Some(sum + more),
        (sum, more) => sum.or(more),
    };
    sum.into_iter().zip(more).map(add).collect()
}
