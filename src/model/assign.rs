//! Labels of a group field pinned to a group, and what its labels lean to.
//!
//! Pinning a label sets its row of the field's table to 1 at the group and 0 elsewhere. Those are logits, so the label
//! then reads as that group, and training goes on from there. A label the field has not admitted is admitted first,
//! after those it has, uncounted, and the field makes room for it as training does. An override pins labels until it
//! ends, and then puts the model back that was there before.
//!
//! A predicted group field reads no labels, so it has no table: pinning one of its labels only admits it.

use anyhow::{Context, Result, ensure};
use burn::tensor::Tensor;
use serde_json::Value;
use std::sync::Arc;
use xxhash_rust::xxh3::xxh3_64;

use crate::leaftypes::group::{self, Assignments, TABLE};
use crate::leaftypes::helpers::labels::Label;
use crate::model::admit::{regrow, snapshot};
use crate::model::network::Network;
use crate::model::{Model, Ready};
use crate::nn::weights::{self, Weights};

/// What a model refuses while a Group override lasts, which Python raises as a `RuntimeError`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Overridden {
    /// Pinning labels, or overriding again.
    #[error("Group assignments cannot change while the model is active: group assignment overrides")]
    Assign,
    /// Training or saving the model, or rebuilding it for a new declaration.
    #[error("cannot train, save or rebuild a model while Group assignment overrides are active")]
    Save,
}

/// The name of the table of the group field at `address`.
fn table(address: &str) -> String {
    format!("{address}.embed.{TABLE}")
}

/// How the labels of each group field spread over its groups in these weights, by the field's leaf, which training
/// reports after every step. A field that reads no labels, or has learned none, has nothing to spread.
pub(crate) fn spreads(network: &Network, weights: &Weights) -> Result<Vec<(usize, &'static str, Tensor<1>)>> {
    let encoder = &network.encoder;
    let mut found = Vec::new();
    for (leaf, field) in encoder.schema.leaves.iter().enumerate() {
        let labels = encoder.codecs[leaf].vocabulary().map_or(0, |vocabulary| vocabulary.len());
        if field.kind == "group" && field.input && labels > 0 {
            let table = weights.table(&network.specs, &table(&field.address))?;
            found.extend(group::spread(table.narrow(0, 0, labels)).map(|(key, value)| (leaf, key, value)));
        }
    }
    Ok(found)
}

impl Model {
    /// What the group field at `address` learned: see [`group::assignments`].
    pub fn assignments(&self, address: &str) -> Result<Assignments> {
        let leaf = self.group(address)?;
        // A target is never read, so what its labels would lean to is never trained.
        let field = &self.schema.leaves[leaf];
        ensure!(!field.predict, "'{address}' is predicted, so it reads no labels and learns no groups");
        let ready = self.ready()?;
        let (labels, groups) = (ready.network.encoder.vocabulary(leaf)?.labels(), group::groups(&field.options)?);
        let (weight, range, _) = weights::locate(&ready.network.specs, &table(address))?;
        let leanings = &ready.values[weight][range][..labels.len() * groups];
        group::assignments(labels, leanings, groups)
    }

    /// Pin the label `token` of the group field at `address` to `group`, and give the label's place among those the
    /// field admitted. Training goes on from there. `token` is a label as statistics write it: a boolean, number or
    /// text, or bytes as `{"bytes": hex}`. A label the field has not admitted is admitted.
    ///
    /// # Errors
    /// If a Group override lasts ([`Overridden::Assign`]), there is no group field at `address`, the
    /// group is not below the field's number of groups, `token` is no label, or the model has seen no
    /// data yet. Nothing changes then.
    pub fn assign(&mut self, address: &str, token: &Value, group: usize) -> Result<usize> {
        ensure!(self.overriding.is_none(), Overridden::Assign);
        let leaf = self.group(address)?;
        Ok(self.pin(leaf, &[(token.clone(), group)])?[0])
    }

    /// Pin labels of the group field at `address` to groups until [`end_override`](Self::end_override). `assignments`
    /// pairs each label, as [`assign`](Self::assign) takes it, with its group. Until then the model refuses to pin
    /// labels, to override again and to be saved or changed.
    ///
    /// # Errors
    /// As [`assign`](Self::assign) refuses.
    pub fn begin_override(&mut self, address: &str, assignments: &[(Value, usize)]) -> Result<()> {
        ensure!(self.overriding.is_none(), Overridden::Assign);
        let (leaf, before) = (self.group(address)?, self.ready()?.clone());
        self.pin(leaf, assignments)?;
        self.overriding = Some(before);
        Ok(())
    }

    /// End the Group override: the model is again what it was before.
    pub fn end_override(&mut self) -> Result<()> {
        self.ready = Some(self.overriding.take().context("no Group override is active")?);
        Ok(())
    }

    /// The leaf of the group field at `address`.
    fn group(&self, address: &str) -> Result<usize> {
        let leaves = &self.schema.leaves;
        let leaf = leaves.iter().position(|leaf| leaf.address == address);
        let leaf = leaf.with_context(|| format!("no field at address '{address}'"))?;
        let kind = &leaves[leaf].kind;
        ensure!(kind == "group", "address '{address}' is not a Group field (got {kind})");
        Ok(leaf)
    }

    /// Pin each label to its group in order, admitting those the field lacks, and give their places. Nothing changes if
    /// any is refused.
    fn pin(&mut self, leaf: usize, assignments: &[(Value, usize)]) -> Result<Vec<usize>> {
        let field = &self.schema.leaves[leaf];
        let groups = group::groups(&field.options)?;
        let rows = assignments.iter().map(|&(_, group)| group::pinned(groups, group)).collect::<Result<Vec<_>>>()?;
        let labels = assignments.iter().map(|(token, _)| Label::read(token)).collect::<Result<Vec<_>>>()?;
        let ready = self.ready()?;
        let encoder = snapshot(&ready.network.encoder)?;
        let vocabulary = encoder.vocabulary(leaf)?;
        let places: Vec<usize> = labels.iter().map(|label| vocabulary.insert(label) as usize).collect();
        // New rows are drawn from the address and the room, so that the same pins give the same model.
        let seed = xxh3_64(format!("{}:{}", field.address, vocabulary.capacity()).as_bytes());
        let network = Arc::new(Network::new(snapshot(&encoder)?)?);
        let mut values = regrow(&ready.network.specs, &ready.values, &network, seed)?;
        if field.input {
            let (weight, range, _) = weights::locate(&network.specs, &table(&field.address))?;
            for (place, row) in places.iter().zip(rows) {
                values[weight][range.start + place * groups..][..groups].copy_from_slice(&row);
            }
        }
        self.ready = Some(Ready { network, values });
        Ok(places)
    }
}
