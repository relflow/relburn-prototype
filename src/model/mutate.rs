//! Changing a model that has learned: what it reads and predicts, and what it learns again.
//!
//! A change hands over a whole new declaration. Nodes that stay keep their statistics, matched by address, and their
//! weights, matched by name and shape. New and reset nodes start as at the start of training: their weights are drawn,
//! and the data is measured for them when training next begins.
//!
//! The network reads only active leaves. What the others learned is kept aside: their statistics, and their input
//! weights.
//!
//! A table that fields share is the model's. It keeps its rows, and the labels they are of, through every change for
//! as long as a declared leaf would read it, so that a node added finds what the others know. It starts over once
//! every leaf that shares it is reset.
//!
//! A node's own part of its branch's `Cross` weights stays with it wherever its slot moves, and waits aside with the
//! node's other weights while it sleeps.

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::data::encode::{BatchEncoder, SharedLabels};
use crate::data::load::{self, SampleSize, Source};
use crate::data::profile::{MeasuredLeaf, MeasuredLists, Profile, StateCounts};
use crate::leaftypes;
use crate::model::network::Network;
use crate::model::{Model, Ready};
use crate::nn::weights::{self, Named};
use crate::schema::{Declaration, Node, Schema};
use crate::settings::Options;

/// What a model keeps of the nodes its network does not read.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeptNodes {
    /// What was measured of each inactive leaf, by address.
    pub leaves: BTreeMap<String, MeasuredLeaf>,
    /// What was measured of the lists of each branch whose leaves are all inactive.
    pub branches: BTreeMap<String, MeasuredLists>,
    /// Weights the network does not use, by name, with their shapes: those of inactive leaves and of
    /// branches that hold no active leaf, the input weights of targets, and a table that only such leaves
    /// share. A saved model holds them as tensors.
    #[serde(skip)]
    pub weights: Named,
}

/// A new declaration for a model, and the nodes to learn again.
#[derive(Clone, Debug)]
pub struct Change {
    /// The whole declaration the model is to have.
    pub declared: Declaration,
    /// Addresses of leaves and branches whose weights are drawn again and whose statistics are
    /// forgotten until training measures them.
    pub reset: BTreeSet<String>,
    /// Decides the weights of new and reset nodes.
    pub seed: u64,
}

/// Every declared node beneath the root, by address.
fn nodes(declared: &Declaration) -> BTreeMap<String, &Node> {
    fn walk<'a>(fields: &'a [Node], above: &str, found: &mut BTreeMap<String, &'a Node>) {
        for field in fields {
            let address = format!("{above}/{}", field.name());
            if let Node::Branch { fields, .. } = field {
                walk(fields, &address, found);
            }
            found.insert(address, field);
        }
    }
    let mut found = BTreeMap::new();
    walk(&declared.fields, "", &mut found);
    found
}

/// The node a weight belongs to: its name up to the first dot. Addresses hold no dots.
fn owner(name: &str) -> &str {
    name.split_once('.').map_or(name, |(owner, _)| owner)
}

/// The branch and the node of a node's part of a `Cross` weight, from its name: `{branch}.cross.{node}#{token}.{part}`.
fn crossed(name: &str) -> Option<(&str, &str)> {
    let (branch, slot) = name.split_once(".cross.")?;
    Some((branch, slot.rsplit_once('#')?.0))
}

/// Whether a weight the network no longer uses is kept aside: the input weights of a leaf, whatever its role, every
/// weight of a branch that holds no active leaf, and a node's part of its branch's `Cross` while both are declared.
fn aside(name: &str, nodes: &BTreeMap<String, &Node>) -> bool {
    if let Some((branch, node)) = crossed(name) {
        return (branch == "/" || nodes.contains_key(branch)) && nodes.get(node).is_some_and(|node| node.is_held());
    }
    let address = owner(name);
    match nodes.get(address) {
        Some(Node::Leaf { .. }) => {
            let rest = &name[address.len()..];
            rest == ".state" || rest.starts_with(".embed.")
        }
        Some(node @ Node::Branch { .. }) => !node.read(),
        Some(Node::Index { .. }) | None => false,
    }
}

/// The tables that declared leaves share, each with the leaves that would read it, whether the network does now or
/// not.
fn shares(declared: &Declaration) -> Result<BTreeMap<String, BTreeSet<String>>> {
    let mut found: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (address, node) in nodes(declared) {
        let Node::Leaf { kind, options, .. } = node else { continue };
        let codec =
            leaftypes::find(kind, &address)?.bind(options, &unmeasured(kind, options, &address)?, declared.width)?;
        for table in codec.layers().shares() {
            found.entry(table.to_string()).or_default().insert(address.clone());
        }
    }
    Ok(found)
}

/// Check what the network will not read, as it checks what it reads: every inactive leaf's type,
/// options and columns.
pub fn check(declared: &Declaration) -> Result<()> {
    for (address, node) in nodes(declared) {
        if let Node::Leaf { kind: name, options, source, active: false, .. } = node {
            let kind = leaftypes::find(name, &address)?;
            kind.check(options).with_context(|| format!("{name} '{address}'"))?;
            kind.sources(options, source.len().max(1))
                .with_context(|| format!("{name} '{address}' cannot read its columns"))?;
        }
    }
    Ok(())
}

/// What a leaf knows before any data: its type's measure of nothing.
fn unmeasured(kind: &str, options: &Options, address: &str) -> Result<Value> {
    leaftypes::find(kind, address)?.learner(options)?.finish()
}

impl Ready {
    /// A network on `encoder`, which takes its weights out of `known`, and draws from `seed` those that are not there or
    /// have another shape. A table keeps its rows as it grows with the labels of the fields that share it. Gives the
    /// names of the weights drawn too.
    pub(crate) fn new(encoder: BatchEncoder, known: &mut Named, seed: u64) -> Result<(Self, Vec<String>)> {
        let network = Arc::new(Network::new(Arc::new(encoder))?);
        let (mut values, mut drawn) = (weights::start(&network.specs, seed), Vec::new());
        for (weight, range, part) in weights::ranges(&network.specs) {
            let table = network.encoder.lexicon(&part.name).is_some();
            let fits = |shape: &[usize]| {
                shape == part.shape || table && shape[0] < part.shape[0] && shape[1..] == part.shape[1..]
            };
            match known.remove(&part.name).filter(|(shape, _)| fits(shape)) {
                Some((_, held)) => values[weight][range][..held.len()].copy_from_slice(&held),
                None => drawn.push(part.name.clone()),
            }
        }
        Ok((Self { network, values }, drawn))
    }
}

impl Model {
    /// Read `schema` with a network on this profile of it, which takes what it needs out of `kept`: see [`Ready::new`].
    pub(crate) fn build(
        &mut self,
        schema: Arc<Schema>,
        profile: Profile,
        shared: SharedLabels,
        mut kept: KeptNodes,
        seed: u64,
    ) -> Result<Vec<String>> {
        let encoder = BatchEncoder::on(schema.clone(), Arc::new(profile), shared)?;
        let (ready, drawn) = Ready::new(encoder, &mut kept.weights, seed)?;
        (self.schema, self.ready, self.kept) = (schema, Some(ready), kept);
        Ok(drawn)
    }

    /// Take a new declaration, keeping what still fits of what the model learned.
    ///
    /// # Errors
    /// If the declaration is not a valid model, a reset names no leaf or branch, or a Group override
    /// lasts. The model is then left as it was.
    pub fn change(&mut self, change: Change) -> Result<()> {
        self.steady()?;
        let Change { declared, reset, seed } = change;
        let schema = Model::new(declared)?.schema;
        let nodes = nodes(&schema.declared);
        for address in &reset {
            let learns = address == "/" || nodes.get(address).is_some_and(|node| node.is_held());
            ensure!(learns, "there is no leaf or branch '{address}' to reset");
        }
        let Some(Ready { network, .. }) = &self.ready else {
            // Nothing was learned, so the declaration is all there is.
            self.schema = schema;
            return Ok(());
        };
        // What is known of each node that stays what it was, by address.
        let mut kept = KeptNodes { weights: self.weights()?, ..self.kept.clone() };
        let old = network.encoder.learned();
        kept.leaves.extend(old.fields.iter().map(|leaf| (leaf.address.clone(), leaf.clone())));
        kept.branches.extend(old.lists.iter().map(|lists| (lists.address.clone(), lists.clone())));
        kept.leaves.retain(|address, leaf| {
            let same = matches!(nodes.get(address), Some(Node::Leaf { kind, .. }) if *kind == leaf.kind);
            same && !reset.contains(address)
        });
        kept.branches.retain(|address, _| {
            let same = address == "/" || matches!(nodes.get(address), Some(Node::Branch { .. }));
            same && !reset.contains(address)
        });
        // The network takes what it reads, and starts afresh what nothing is known of.
        let mut fields = Vec::with_capacity(schema.leaves.len());
        for leaf in &schema.leaves {
            let (address, kind, options) = (leaf.address.clone(), leaf.kind.clone(), leaf.options.clone());
            let (states, learned) = match kept.leaves.remove(&address) {
                Some(MeasuredLeaf { states, learned, .. }) => (states, learned),
                None => (StateCounts::default(), unmeasured(&kind, &options, &address)?),
            };
            fields.push(MeasuredLeaf { address, kind, options, branch: leaf.branch, states, learned });
        }
        let lists = schema.branches.iter().map(|branch| {
            let measured = kept.branches.remove(&branch.address);
            let measured = measured.unwrap_or_else(|| MeasuredLists::new(&branch.address, branch.length));
            MeasuredLists { length: branch.length, ..measured }
        });
        let mut profile = Profile { fields, lists: lists.collect(), ..old };
        profile.pad();
        // A shared table starts over once every leaf that would read it does.
        let shares = shares(&schema.declared)?;
        let over = |table: &str| shares.get(table).is_some_and(|leaves| leaves.is_subset(&reset));
        let mut shared = network.encoder.shared();
        shared.retain(|table, _| shares.contains_key(table) && !over(table));
        kept.weights.retain(|name, _| !reset.contains(owner(name)) && !over(name));
        self.build(schema.clone(), profile, shared, kept, seed)?;
        self.kept.weights.retain(|name, _| shares.contains_key(name) || aside(name, &nodes));
        Ok(())
    }

    /// Measure the active leaves and branches no data has measured yet, on the source training is
    /// about to read. A branch that holds one of them, or a new branch, may then hold longer lists:
    /// its most tokens become the larger of what it had and what is measured now.
    pub fn measure(&mut self, source: &Source, take: SampleSize, seed: u64) -> Result<()> {
        let encoder = &self.ready()?.network.encoder;
        let (new_leaves, new_branches) = encoder.profile.unread();
        if new_leaves.is_empty() && new_branches.is_empty() {
            return Ok(());
        }
        let found = load::profile(&self.schema, source, take, seed)?;
        let (mut profile, shared) = (encoder.learned(), encoder.shared());
        for (leaf, found) in found.fields.into_iter().enumerate().filter(|(leaf, _)| new_leaves.contains(leaf)) {
            profile.fields[leaf] = found;
        }
        for (branch, found) in found.lists.into_iter().enumerate() {
            let (node, lists) = (&self.schema.branches[branch], &mut profile.lists[branch]);
            let holds = node.leaves.iter().any(|leaf| new_leaves.contains(leaf))
                || node.children.iter().any(|(child, _)| new_branches.contains(child));
            if new_branches.contains(&branch) {
                *lists = found;
            } else if holds {
                lists.tokens = lists.tokens.max(found.tokens);
            }
        }
        profile.pad();
        let kept = KeptNodes { weights: self.weights()?, ..self.kept.clone() };
        self.build(self.schema.clone(), profile, shared, kept, seed).map(drop)
    }

    /// What the model keeps of nodes its network does not read.
    pub fn kept(&self) -> &KeptNodes {
        &self.kept
    }
}
