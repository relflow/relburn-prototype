//! The typed record a model is built from: a root with leaves and branches, branches nesting freely.
//!
//! A schema names data types without knowing any of them. Each is looked up when a model is built.

use anyhow::{Context, Result, ensure};
use itertools::Itertools;
use serde::{Deserialize, Serialize};
use std::fmt;

pub mod policy;
pub mod rules;

use crate::query::{Atom, Path, Query, StepKind};
use crate::settings::{Invalid, JsonSchema, Options, Validate, below_one, check};
use policy::Policy;
use rules::Rule;

/// Which records a branch keeps when a list is longer than its `length`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Overflow {
    #[default]
    Tail,
    Head,
    Error,
    /// A full window at a place drawn for each list while training, and the tail otherwise.
    Random,
}

/// How the records of a list read each other.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Mixer {
    /// Attention over the whole list.
    #[default]
    Transformer,
    /// Dilated convolutions over records in their order, one token each.
    Convolution,
}

/// How a list becomes the tokens its parent reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Reducer {
    /// Learned queries that read it, one for each output.
    #[default]
    Attention,
    /// The mean of it, which is one output.
    Mean,
}

/// How a model's own record or a branch computes: the settings of an ``rf.Branch``, each with a value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema, Validate)]
#[serde(default, deny_unknown_fields)]
#[garde(allow_unvalidated)]
pub struct BranchShape {
    /// How many times the records of a list read each other. 0 is no mixer: they stay apart, and ``None`` the mixer's
    /// own number: one of a transformer, and of a convolution as many as see the whole list.
    pub layers: Option<usize>,
    /// How many tokens a list becomes, for its parent to read.
    #[garde(range(min = 1), custom(one_mean(self.reducer)))]
    pub outputs: usize,
    /// Heads of the attention that does either.
    #[garde(range(min = 1))]
    pub heads: usize,
    /// Hidden width of the feed-forward, as a multiple of the model's width.
    #[garde(range(min = 1))]
    pub expand: usize,
    /// Share of values zeroed while training, in what each layer of the branch adds.
    #[garde(range(min = 0.0), custom(below_one))]
    pub dropout: f64,
    /// How records read each other: ``"transformer"``, attention over the whole list, or ``"convolution"``, dilated
    /// convolutions over records in their order.
    pub mixer: Mixer,
    /// How a list becomes tokens: ``"attention"``, learned queries that read it, one for each output, or ``"mean"``,
    /// the mean of it, which is one output.
    pub reducer: Reducer,
    /// Whether every field of every record is a token of its own that the others read. ``False`` pools each record into
    /// one token first. ``None`` is ``True``, unless another setting reads the records of a list as steps.
    pub fieldwise: Option<bool>,
    /// Whether a record reads only those before it in its list, never a later one.
    pub causal: bool,
}

/// Refuse several outputs of the mean of a list, which is one.
fn one_mean(reducer: Reducer) -> impl FnOnce(&usize, &()) -> garde::Result {
    move |outputs, _| match reducer == Reducer::Mean && *outputs != 1 {
        true => Err(Invalid::new(format!("must be 1 for reducer='mean', got {outputs}"))),
        false => Ok(()),
    }
}

/// Layers for a list of any length, which see 253 records.
const OPEN: usize = 6;

/// The fewest layers whose reach, from end to end, is a list of up to `records`, or of any length.
pub fn covering(records: Option<usize>) -> usize {
    let sees = |layers: usize| 1 + 4 * ((1usize << layers) - 1);
    let enough = |records: usize| (1..usize::BITS as usize - 3).find(|&layers| sees(layers) >= records);
    records.and_then(enough).unwrap_or(OPEN)
}

impl BranchShape {
    /// The mixer, if there is one.
    pub fn mixes(&self) -> Option<Mixer> {
        (self.layers != Some(0)).then_some(self.mixer)
    }

    /// The setting that reads the records of a list as steps, one token for each, if one does.
    fn stepped(&self) -> Option<&'static str> {
        let convolved = self.mixes() == Some(Mixer::Convolution);
        if convolved { Some("mixer='convolution'") } else { self.causal.then_some("causal=True") }
    }
}

impl Default for BranchShape {
    fn default() -> Self {
        Self {
            layers: Some(1),
            outputs: 1,
            heads: 4,
            expand: 8,
            dropout: 0.0,
            mixer: Mixer::Transformer,
            reducer: Reducer::Attention,
            fieldwise: None,
            causal: false,
        }
    }
}

/// One declared node: a leaf or a nested branch. This is the serialized form.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "node", rename_all = "lowercase", deny_unknown_fields)]
pub enum Node {
    Leaf {
        name: String,
        /// Registered data type.
        #[serde(rename = "type")]
        kind: String,
        /// A target: hidden from the encoder and predicted.
        #[serde(default)]
        predict: bool,
        /// What to read instead of the column named like the field, as [queries](crate::query): `../` climbs to
        /// the parent record, `.` enters a struct, and a bracket reads an element, a slice or a map's key.
        #[serde(default)]
        source: Vec<String>,
        #[serde(default)]
        options: Options,
        /// Whether the model reads or predicts it. An inactive leaf keeps what it learned, unread.
        #[serde(default = "yes", skip_serializing_if = "is_yes")]
        active: bool,
        /// Whether a value may be missing. `false` makes a null a mistake, as a wrong value is: it fails
        /// training, and only its own row when predicting.
        #[serde(default = "yes", skip_serializing_if = "is_yes")]
        nullable: bool,
        /// Notes for people. The model never reads them.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        /// What it hides, reconstructs, drops and writes out.
        #[serde(default, skip_serializing_if = "Policy::is_plain")]
        policy: Policy,
    },
    /// Where the records of a list sit for its rotary attention: at their value of a column, such as
    /// a date, rather than their order. It is never embedded or predicted.
    Index {
        name: String,
        /// What to read instead of the column named like the field, in the same record.
        #[serde(default)]
        source: Option<String>,
        /// Unit of one position for dates and times. Days if `None`. Integers count their own units.
        #[serde(default)]
        granularity: Option<Granularity>,
        /// Notes for people. The model never reads them.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
    },
    Branch {
        name: String,
        fields: Vec<Node>,
        /// The list to read in the parent's record instead of the one named like the branch, such as `events[-5:]`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<String>,
        /// Most records to keep. `None` keeps all.
        #[serde(default)]
        length: Option<usize>,
        #[serde(default)]
        overflow: Overflow,
        #[serde(default)]
        shape: BranchShape,
        /// Notes for people. The model never reads them.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        /// What it hides, reconstructs, drops and writes out, for every leaf beneath it.
        #[serde(default, skip_serializing_if = "Policy::is_plain")]
        policy: Policy,
    },
}

fn yes() -> bool {
    true
}

fn is_yes(value: &bool) -> bool {
    *value
}

impl Node {
    /// An input leaf with no options.
    pub fn leaf(name: &str, kind: &str) -> Self {
        let (name, kind) = (name.into(), kind.into());
        let (source, options, policy) = (Vec::new(), Options::new(), Policy::default());
        Node::Leaf {
            name,
            kind,
            predict: false,
            source,
            options,
            active: true,
            nullable: true,
            description: None,
            policy,
        }
    }

    /// A target leaf with no options.
    pub fn target(name: &str, kind: &str) -> Self {
        let mut field = Self::leaf(name, kind);
        if let Node::Leaf { predict, .. } = &mut field {
            *predict = true;
        }
        field
    }

    /// A branch with the default shape.
    pub fn branch(name: &str, length: Option<usize>, fields: Vec<Node>) -> Self {
        let (overflow, shape, policy) = (Overflow::Tail, BranchShape::default(), Policy::default());
        Node::Branch { name: name.into(), fields, source: None, length, overflow, shape, description: None, policy }
    }

    /// An index of the records of a branch, read from the column named like it.
    pub fn index(name: &str, granularity: Option<Granularity>) -> Self {
        Node::Index { name: name.into(), source: None, granularity, description: None }
    }

    pub fn name(&self) -> &str {
        match self {
            Node::Leaf { name, .. } | Node::Index { name, .. } | Node::Branch { name, .. } => name,
        }
    }

    /// Notes for people.
    pub fn description(&self) -> Option<&str> {
        match self {
            Node::Leaf { description, .. } | Node::Index { description, .. } | Node::Branch { description, .. } => {
                description.as_deref()
            }
        }
    }

    /// Whether it holds records' values, as leaves and branches do and an index does not.
    pub fn is_held(&self) -> bool {
        !matches!(self, Node::Index { .. })
    }

    /// Whether the model reads anything of it: an active leaf, or a branch that holds one.
    pub fn read(&self) -> bool {
        match self {
            Node::Leaf { active, .. } => *active,
            Node::Index { .. } => false,
            Node::Branch { fields, .. } => fields.iter().any(Node::read),
        }
    }
}

/// The unit one position of an index stands for, when it reads dates or times.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Granularity {
    Seconds,
    Minutes,
    Hours,
    Days,
    Weeks,
}

impl Granularity {
    pub fn seconds(self) -> f64 {
        match self {
            Granularity::Seconds => 1.0,
            Granularity::Minutes => 60.0,
            Granularity::Hours => 3_600.0,
            Granularity::Days => 86_400.0,
            Granularity::Weeks => 604_800.0,
        }
    }
}

/// The index of a branch: where its records sit.
#[derive(Clone, Debug)]
pub struct Index {
    pub name: String,
    pub address: String,
    /// Where the branch's records hold it.
    pub path: Path,
    pub granularity: Option<Granularity>,
}

/// A whole model as declared. This is what a saved model stores.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Declaration {
    pub name: String,
    /// Width of every token.
    pub width: usize,
    /// The object of each row to read instead of the row itself, such as `payload`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    pub fields: Vec<Node>,
    /// Shape of the root.
    #[serde(default)]
    pub shape: BranchShape,
    /// Heads and feed-forward of the target decoders.
    #[serde(default)]
    pub decoder: Decoder,
    /// What the root hides, reconstructs and writes out, for every leaf.
    #[serde(default, skip_serializing_if = "Policy::is_plain")]
    pub policy: Policy,
}

/// How the decoders of targets compute.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema, Validate)]
#[serde(default, deny_unknown_fields)]
pub struct Decoder {
    /// Heads of the attention that asks for a target.
    #[garde(range(min = 1))]
    pub heads: usize,
    /// Hidden width of its feed-forward, as a multiple of the model's width.
    #[garde(range(min = 1))]
    pub expand: usize,
}

impl Default for Decoder {
    fn default() -> Self {
        Self { heads: 4, expand: 8 }
    }
}

/// Where a leaf reads a value: at a path in the record of the branch this many levels up.
#[derive(Clone, Debug, PartialEq)]
pub struct LeafSource {
    pub up: usize,
    pub path: Path,
}

/// A typed value at one address.
#[derive(Clone, Debug)]
pub struct Leaf {
    pub name: String,
    pub address: String,
    pub branch: usize,
    pub kind: String,
    pub predict: bool,
    pub options: Options,
    /// Whether a value may be missing. Where it may not, a null is a mistake, as a wrong value is.
    pub nullable: bool,
    pub sources: Vec<LeafSource>,
    /// Whether it also reads its column in the record before each one in its list, as its type's
    /// [`previous`](crate::leaftypes::Kind::previous) says.
    pub previous: bool,
    /// Rotary position of this leaf among its branch's slots.
    pub slot: usize,
    /// Place of this leaf among its branch's fields.
    pub order: usize,
    pub policy: Policy,
    /// Whether the encoder reads it: neither a target nor always taken out.
    pub input: bool,
    /// Whether it has a decoder and a loss: a target, or reached by a task.
    pub scored: bool,
    /// Whether predictions write it: a target, or reached by a task that does not choose at random.
    pub decoded: bool,
}

/// A list of records. Branch 0 is the root, which holds one record per row.
#[derive(Clone, Debug)]
pub struct Branch {
    pub name: String,
    pub address: String,
    pub parent: Option<usize>,
    /// Where the parent's record holds the list of its records, and a row the root's. A root without one reads the
    /// row itself.
    pub source: Option<Path>,
    pub depth: usize,
    pub length: Option<usize>,
    /// How many more records a list may hold, for a forecast to tell the last of.
    pub horizon: usize,
    pub overflow: Overflow,
    pub shape: BranchShape,
    /// Whether a record is one token of its list, rather than one for each field.
    pub rowwise: bool,
    /// Leaves in field order, as indices into [`Schema::leaves`].
    pub leaves: Vec<usize>,
    /// Child branches in field order, each with its first slot.
    pub children: Vec<(usize, usize)>,
    /// Place of this branch among its parent's fields.
    pub order: usize,
    /// Slots in this branch: one per leaf, targets included, and one per child summary token.
    pub slots: usize,
    /// Summary tokens handed to the parent.
    pub outputs: usize,
    /// Where the records sit, if not at their position in the list.
    pub index: Option<Index>,
    pub policy: Policy,
}

/// A validated record type, flattened so that parents come before their children.
#[derive(Clone, Debug)]
pub struct Schema {
    pub declared: Declaration,
    pub branches: Vec<Branch>,
    pub leaves: Vec<Leaf>,
    /// Every hide and task, compiled.
    pub rules: Vec<Rule>,
}

/// Whether fields of a data type can be answers, as the types say, which are in a module above this one. A type there is
/// not is refused where types are looked up, so it may be yes here.
pub type Predicts<'a> = &'a dyn Fn(&str) -> bool;

/// What a branch is declared with, beside its name and its fields.
struct Given {
    length: Option<usize>,
    overflow: Overflow,
    shape: BranchShape,
    policy: Policy,
}

/// Lists with no `length` that hold a field the model reads, by address. While serving, untrusted rows decide how many
/// records their batches hold, which this warns of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unbounded(pub Vec<String>);

impl fmt::Display for Unbounded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let named: Vec<String> = self.0.iter().map(|address| format!("'{address}'")).collect();
        write!(
            f,
            "Unbounded branches {} allow untrusted records to determine batch widths and exhaust memory or compute, \
             causing denial of service. Configure finite length limits and request-size limits before public serving.",
            named.join(", ")
        )
    }
}

impl Schema {
    /// The lists with no `length` that hold a field the model reads, if there are any.
    pub fn unbounded(&self) -> Option<Unbounded> {
        // The root holds one record per row, which the batch size bounds.
        let open = self.branches.iter().skip(1).filter(|branch| branch.length.is_none());
        let found: Vec<String> = open.map(|branch| branch.address.clone()).collect();
        (!found.is_empty()).then_some(Unbounded(found))
    }

    /// Check a declaration and lay it out.
    pub fn new(declared: Declaration, predicts: Predicts) -> Result<Self> {
        ensure!(declared.width >= 4, "model '{}' has width={}. Use at least 4", declared.name, declared.width);
        let mut schema = Self { branches: Vec::new(), leaves: Vec::new(), declared, rules: Vec::new() };
        let (mut fields, shape) = (schema.declared.fields.clone(), schema.declared.shape.clone());
        ensure!(
            !shape.causal,
            "causal=True keeps the records of a list from reading later ones, and the model's own record is one. \
             Give it to a branch"
        );
        let policy = schema.declared.policy.clone();
        let root = Given { length: Some(1), overflow: Overflow::Error, shape, policy };
        schema.push(None, "", root)?;
        schema.declared.shape = schema.branches[0].shape.clone();
        schema.branches[0].source =
            schema.declared.source.as_deref().map(|written| single(written, "the model")).transpose()?;
        schema.grow(0, &mut fields)?;
        // With what was left to be settled, so that a saved model keeps it.
        schema.declared.fields = fields;
        rules::bind(&mut schema, predicts)?;
        schema.ordered()?;
        ensure!(
            schema.leaves.iter().any(|leaf| leaf.input),
            "model '{}' has no inputs: every leaf is a target. Declare at least one leaf without predict=True",
            schema.declared.name
        );
        let heads = schema.declared.decoder.heads;
        check_heads("the decoder", schema.declared.width, heads)?;
        Ok(schema)
    }

    fn push(&mut self, parent: Option<usize>, name: &str, given: Given) -> Result<usize> {
        let Given { length, overflow, mut shape, mut policy } = given;
        let address = match parent {
            None => "/".to_string(),
            Some(0) => format!("/{name}"),
            Some(parent) => format!("{}/{name}", self.branches[parent].address),
        };
        ensure!(length != Some(0), "branch '{address}' has length=0. Use a positive length, or None for no limit");
        ensure!(
            overflow != Overflow::Error || length.is_some(),
            "branch '{address}' has overflow='error' but no length. Give it a length to enforce"
        );
        ensure!(
            overflow != Overflow::Random || length.is_some(),
            "branch '{address}' has overflow='random' but no length. Give it a length to draw windows of"
        );
        check(&shape).with_context(|| format!("branch '{address}'"))?;
        check_heads(&format!("branch '{address}'"), self.declared.width, shape.heads)?;
        let horizon = policy.forecast().map_or(0, |task| task.horizon);
        let records = length.map(|length| length + horizon);
        policy.settle(records);
        let contrasts = policy.contrast().map(|_| "a contrast(...)");
        if let Some(reader) = shape.stepped().or(contrasts) {
            ensure!(
                shape.fieldwise != Some(true),
                "branch '{address}' has {reader}, which reads one token for each record, and fieldwise=True, which \
                 makes one of each field. Leave out one of them"
            );
            shape.fieldwise = Some(false);
        }
        shape.layers.get_or_insert(if shape.mixer == Mixer::Convolution { covering(records) } else { 1 });
        self.branches.push(Branch {
            name: name.into(),
            depth: parent.map_or(0, |parent| self.branches[parent].depth + 1),
            address,
            parent,
            source: None,
            length,
            horizon,
            overflow,
            outputs: shape.outputs,
            rowwise: shape.fieldwise == Some(false),
            shape,
            leaves: Vec::new(),
            children: Vec::new(),
            order: 0,
            slots: 0,
            index: None,
            policy,
        });
        Ok(self.branches.len() - 1)
    }

    /// Refuse a target below a causal list: its decoder would read the whole list, later records too.
    fn ordered(&self) -> Result<()> {
        for leaf in self.targets().map(|leaf| &self.leaves[leaf]) {
            let path = self.path(leaf.branch);
            if let Some(&above) = path[..path.len() - 1].iter().find(|&&branch| self.branches[branch].shape.causal) {
                anyhow::bail!(
                    "target '{}' sits below the causal branch '{}', and its decoder would read every record of it, \
                     later ones too. Move it into that branch, or drop causal=True",
                    leaf.address,
                    self.branches[above].address
                );
            }
        }
        Ok(())
    }

    fn grow(&mut self, branch: usize, fields: &mut [Node]) -> Result<()> {
        let place = self.branches[branch].address.clone();
        let held = fields.iter().any(Node::is_held);
        ensure!(held, "branch '{place}' has no fields. Declare at least one leaf in it");
        let mut seen = hashbrown::HashSet::new();
        for (order, field) in fields.iter_mut().enumerate() {
            let name = field.name().to_string();
            ensure!(
                !name.is_empty() && !name.contains(['/', '.']),
                "branch '{place}' has a field named '{name}'. Names must be non-empty and free of '/' and '.'. \
                 Rename it, and use source= to read the original column"
            );
            ensure!(!seen.contains(&name), "branch '{place}' declares '{name}' twice. Rename one of them");
            seen.insert(name);
            let read = field.read();
            match field {
                // A branch whose leaves are all inactive takes no place, as an inactive leaf takes none.
                Node::Branch { fields, .. } if !read && fields.iter().any(Node::is_held) => {}
                Node::Branch { name, fields, source, length, overflow, shape, policy, .. } => {
                    let (own, told) = (shape.clone(), policy.clone());
                    let given = Given { length: *length, overflow: *overflow, shape: own, policy: told };
                    let child = self.push(Some(branch), name, given)?;
                    let node = &mut self.branches[child];
                    let written =
                        source.as_deref().map(|written| single(written, &format!("branch '{}'", node.address)));
                    node.source = Some(written.transpose()?.unwrap_or_else(|| Path::named(name)));
                    node.order = order;
                    shape.clone_from(&node.shape);
                    policy.clone_from(&node.policy);
                    let slot = self.branches[branch].slots;
                    self.branches[branch].children.push((child, slot));
                    self.branches[branch].slots += self.branches[child].outputs;
                    self.grow(child, fields)?;
                }
                Node::Index { name, source, granularity, .. } => {
                    self.index(branch, name, source.as_deref(), *granularity)?
                }
                Node::Leaf { active: false, .. } => {}
                Node::Leaf { name, kind, predict, source, options, nullable, policy, .. } => {
                    let address = if branch == 0 { format!("/{name}") } else { format!("{place}/{name}") };
                    let sources = source.iter().map(|written| {
                        let query = Query::parse(written).with_context(|| format!("field '{address}'"))?;
                        Ok(LeafSource { up: query.origin(&address)?, path: query.path })
                    });
                    let mut sources = sources.collect::<Result<Vec<_>>>()?;
                    if sources.is_empty() {
                        sources.push(LeafSource { up: 0, path: Path::named(name) });
                    }
                    let slot = self.branches[branch].slots;
                    self.branches[branch].leaves.push(self.leaves.len());
                    self.branches[branch].slots += 1;
                    self.leaves.push(Leaf {
                        name: name.clone(),
                        address,
                        branch,
                        kind: kind.clone(),
                        predict: *predict,
                        options: options.clone(),
                        nullable: *nullable,
                        sources,
                        previous: false,
                        slot,
                        order,
                        policy: policy.clone(),
                        input: !*predict,
                        scored: *predict,
                        decoded: *predict,
                    });
                }
            }
        }
        Ok(())
    }

    fn index(
        &mut self,
        branch: usize,
        name: &str,
        source: Option<&str>,
        granularity: Option<Granularity>,
    ) -> Result<()> {
        let node = &self.branches[branch];
        let address = if branch == 0 { format!("/{name}") } else { format!("{}/{name}", node.address) };
        ensure!(
            branch != 0,
            "index '{address}' orders the records of a list, but the root holds one record per row. \
             Move it into the branch whose records it orders"
        );
        if let Some(other) = &node.index {
            anyhow::bail!(
                "branch '{}' declares indexes '{}' and '{name}'. A branch takes at most one",
                node.address,
                other.name
            );
        }
        let path = match source {
            None => Path::named(name),
            Some(written) => {
                let query = Query::parse(written).with_context(|| format!("index '{address}'"))?;
                ensure!(
                    query.origin(&address)? == 0,
                    "index '{address}' reads '{written}', in a record above its own. An index reads one value from each \
                     record of its own branch"
                );
                query.path
            }
        };
        // A convolution and a mean read no positions.
        ensure!(
            node.shape.mixes() == Some(Mixer::Transformer) || node.shape.reducer != Reducer::Mean,
            "index '{address}' has no attention to place records in: branch '{}' has {} and a mean reduction. Give it \
             an attention mixer or reduction, or remove the index",
            node.address,
            if node.shape.mixes().is_some() { "a convolution" } else { "no mixer" }
        );
        self.branches[branch].index = Some(Index { name: name.into(), address, path, granularity });
        Ok(())
    }

    /// Leaves of `branch` the encoder reads, in field order.
    pub fn inputs(&self, branch: usize) -> impl Iterator<Item = usize> + '_ {
        self.branches[branch].leaves.iter().copied().filter(|&leaf| self.leaves[leaf].input)
    }

    /// What fills each slot that brings a token to a branch's records, in order: an input leaf, as its address and
    /// `#0`, or a summary token of a child, as the child's address and the token's place among its outputs, such as
    /// `/orders#1`.
    pub fn crossed(&self, branch: usize) -> Vec<String> {
        let leaves = self.inputs(branch).map(|leaf| (self.leaves[leaf].slot, &self.leaves[leaf].address, 0));
        let summaries = self.branches[branch].children.iter().flat_map(|&(child, first)| {
            let child = &self.branches[child];
            (0..child.outputs).map(move |token| (first + token, &child.address, token))
        });
        let slots = leaves.chain(summaries).sorted_unstable_by_key(|&(slot, ..)| slot);
        slots.map(|(_, node, token)| format!("{node}#{token}")).collect()
    }

    /// Every leaf with a decoder, in field order: targets, and leaves a task reconstructs.
    pub fn targets(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.leaves.len()).filter(|&leaf| self.leaves[leaf].scored)
    }

    /// Every branch that learns to tell the records of its lists apart, in order.
    pub fn contrasts(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.branches.len()).filter(|&branch| self.branches[branch].policy.contrast().is_some())
    }

    /// Everything a batch scores, by address: each target, with its leaf, then each of the branches that contrast.
    pub fn objectives(&self) -> impl Iterator<Item = (&str, Option<usize>)> + '_ {
        let targets = self.targets().map(|leaf| (self.leaves[leaf].address.as_str(), Some(leaf)));
        targets.chain(self.contrasts().map(|branch| (self.branches[branch].address.as_str(), None)))
    }

    /// Every leaf predictions write, in field order.
    pub fn decoded(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.leaves.len()).filter(|&leaf| self.leaves[leaf].decoded)
    }

    /// Branches whose learned representation predictions write, the root as 0.
    pub fn embedded(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.branches.len()).filter(|&branch| self.branches[branch].policy.embed)
    }

    /// Branches from the root down to `branch`, both included.
    pub fn path(&self, branch: usize) -> Vec<usize> {
        let mut path = vec![branch];
        while let Some(parent) = self.branches[path[path.len() - 1]].parent {
            path.push(parent);
        }
        path.reverse();
        path
    }

    /// Most records one list of `branch` can hold, or `None` without a length.
    pub fn records(&self, branch: usize) -> Option<usize> {
        let branch = &self.branches[branch];
        branch.length.map(|length| length + branch.horizon)
    }

    /// Most tokens one list of `branch` can hold, or `None` without a length.
    pub fn capacity(&self, branch: usize) -> Option<usize> {
        let summaries = self.branches[branch].children.iter().map(|&(child, _)| self.branches[child].outputs);
        let tokens = self.inputs(branch).count() + summaries.sum::<usize>();
        let tokens = if self.branches[branch].rowwise { tokens.min(1) } else { tokens };
        self.records(branch).map(|records| (records * tokens).max(1))
    }

    /// Addresses in the data of what a leaf reads.
    pub fn columns(&self, leaf: usize, maps: bool) -> impl Iterator<Item = String> + '_ {
        let leaf = &self.leaves[leaf];
        leaf.sources.iter().flat_map(move |source| {
            let branches = self.path(leaf.branch);
            self.reaches(branches[branches.len() - 1 - source.up], &source.path, maps)
        })
    }

    /// Addresses in the data of what the records of `branch` hold at `path`: a name for each member it enters, as
    /// lists add none. A bracket may name a member, an element or a map's key, which only the data tells: with `maps`,
    /// it leads to a map's keys and values too.
    pub fn reaches(&self, branch: usize, path: &Path, maps: bool) -> Vec<String> {
        extend(self.record_addresses(branch, maps), path, maps)
    }

    /// Addresses in the data of the records of `branch`: where [`reaches`](Schema::reaches) starts.
    pub fn record_addresses(&self, branch: usize, maps: bool) -> Vec<String> {
        let branch = &self.branches[branch];
        let above = branch.parent.map_or_else(|| vec![String::new()], |parent| self.record_addresses(parent, maps));
        branch.source.iter().fold(above, |above, path| extend(above, path, maps))
    }
}

/// `addresses` followed along `path`: see [`Schema::reaches`].
fn extend(addresses: Vec<String>, path: &Path, maps: bool) -> Vec<String> {
    path.steps.iter().fold(addresses, |addresses, step| match &step.kind {
        StepKind::Member(name) => addresses.iter().map(|address| format!("{address}/{name}")).collect(),
        StepKind::Literal(atom) => {
            let ways = addresses.iter().flat_map(|address| {
                let own = match atom {
                    Atom::Text(name) => format!("{address}/{name}"),
                    Atom::Integer(_) | Atom::Boolean(_) => address.clone(),
                };
                [own, format!("{address}/key"), format!("{address}/value")].into_iter().take(if maps { 3 } else { 1 })
            });
            ways.collect()
        }
        StepKind::Traverse | StepKind::Slice { .. } => addresses,
    })
}

/// What a branch or the model reads. `what` names the reader.
fn single(written: &str, what: &str) -> Result<Path> {
    Query::single(written).with_context(|| format!("{what} cannot read source='{written}'"))
}

fn check_heads(place: &str, width: usize, heads: usize) -> Result<()> {
    ensure!(
        heads > 0 && width.is_multiple_of(heads),
        "{place} has heads={heads}, which does not divide the model width {width}. Use a divisor of the width"
    );
    Ok(())
}

#[cfg(test)]
pub mod tests {
    use super::*;

    #[test]
    fn lists_with_no_length_that_hold_a_field_are_unbounded() {
        let inner = Node::branch("inner", None, vec![Node::leaf("d", "number")]);
        let fields = vec![
            Node::leaf("a", "number"),
            Node::branch("bounded", Some(4), vec![Node::leaf("b", "number")]),
            Node::branch("open", None, vec![Node::leaf("c", "number"), inner]),
        ];
        let unbounded = schema(fields, 1).unwrap().unbounded().unwrap();
        assert_eq!(unbounded.0, ["/open", "/open/inner"]);
        let said = unbounded.to_string();
        assert!(said.starts_with("Unbounded branches '/open', '/open/inner' allow untrusted records"), "{said}");
        let bounded = vec![Node::leaf("a", "number"), Node::branch("b", Some(4), vec![Node::leaf("c", "number")])];
        assert_eq!(schema(bounded, 1).unwrap().unbounded(), None);
    }

    /// Whether the tests take a type for an answer.
    pub fn predicts(kind: &str) -> bool {
        kind != "text"
    }

    /// A schema whose lists all become `outputs` tokens, and its root one.
    pub fn schema(mut fields: Vec<Node>, outputs: usize) -> Result<Schema> {
        fn set(fields: &mut [Node], outputs: usize) {
            for field in fields {
                if let Node::Branch { fields, shape, .. } = field {
                    shape.outputs = outputs;
                    set(fields, outputs);
                }
            }
        }
        set(&mut fields, outputs);
        let declared = Declaration {
            name: "M".into(),
            width: 8,
            source: None,
            fields,
            shape: BranchShape::default(),
            decoder: Decoder::default(),
            policy: Policy::default(),
        };
        Schema::new(declared, &predicts)
    }

    #[test]
    fn slots_follow_field_order_and_count_targets() {
        let items =
            Node::branch("items", Some(3), vec![Node::leaf("price", "number"), Node::target("gift", "boolean")]);
        let fields = vec![Node::leaf("a", "number"), items, Node::leaf("b", "anything")];
        let schema = schema(fields, 4).unwrap();
        assert_eq!(schema.branches[0].slots, 6);
        assert_eq!(schema.branches[0].children, vec![(1, 1)]);
        assert_eq!(schema.leaves.iter().map(|leaf| leaf.slot).collect::<Vec<_>>(), vec![0, 0, 1, 5]);
        assert_eq!(schema.leaves[2].address, "/items/gift");
        assert_eq!(schema.capacity(1), Some(3));
        assert_eq!(schema.path(1), vec![0, 1]);
    }

    #[test]
    fn sources_climb_and_enter_structs() {
        let mut age = Node::leaf("age", "number");
        if let Node::Leaf { source, .. } = &mut age {
            *source = vec!["../opened".to_string(), "detail.closed".to_string()];
        }
        let schema = schema(vec![Node::leaf("opened", "number"), Node::branch("tickets", None, vec![age])], 1).unwrap();
        assert_eq!(schema.columns(1, true).collect::<Vec<_>>(), vec!["/opened", "/tickets/detail/closed"]);
    }

    /// A leaf with a source.
    pub fn reads(name: &str, kind: &str, from: &str) -> Node {
        let mut field = Node::leaf(name, kind);
        if let Node::Leaf { source, .. } = &mut field {
            *source = vec![from.to_string()];
        }
        field
    }

    /// `field`, a branch, reading its lists at `from`.
    pub fn from(field: Node, from: &str) -> Node {
        let mut field = field;
        if let Node::Branch { source, .. } = &mut field {
            *source = Some(from.to_string());
        }
        field
    }

    /// The schema of a model that reads the object at `source` in each row.
    pub fn inside(source: &str, fields: Vec<Node>) -> Result<Schema> {
        let declared = Declaration { source: Some(source.into()), ..schema(fields, 1)?.declared };
        Schema::new(declared, &predicts)
    }

    #[test]
    fn addresses_follow_the_paths_of_every_record_above() {
        let events = vec![
            reads("v", "number", "w.z"),
            reads("up", "number", "../base"),
            reads("top", "number", "/base"),
            reads("risk", "number", "metrics[\"risk score\"]"),
            reads("tag", "number", "labels[*].name"),
        ];
        let events = from(Node::branch("events", Some(3), events), "data.groups[-2:]");
        let laid = inside("p", vec![Node::leaf("a", "number"), events]).unwrap();
        let columns = |leaf, maps| laid.columns(leaf, maps).collect::<Vec<_>>();
        assert_eq!(columns(0, true), ["/p/a"]);
        assert_eq!(columns(1, true), ["/p/data/groups/w/z"]);
        assert_eq!((columns(2, true), columns(3, true)), (vec!["/p/base".into()], vec!["/p/base".into()]));
        // Only the data tells whether a bracket names a member or a map's key.
        let metrics = "/p/data/groups/metrics";
        assert_eq!(columns(4, false), [format!("{metrics}/risk score")]);
        assert_eq!(
            columns(4, true),
            [format!("{metrics}/risk score"), format!("{metrics}/key"), format!("{metrics}/value")]
        );
        assert_eq!(columns(5, true), ["/p/data/groups/labels/name"]);
        assert_eq!(laid.record_addresses(1, true), ["/p/data/groups"]);
    }

    #[test]
    fn sources_that_cannot_be_read_are_refused_when_declared() {
        let refused = |fields: Vec<Node>| format!("{:#}", schema(fields, 1).unwrap_err());
        let list = |field| Node::branch("events", Some(3), vec![field]);
        for (field, why) in [
            (list(reads("v", "number", "../../x")), "ascends 2 owner branches, but only 1 ancestor"),
            (list(reads("v", "number", "/orders/x")), "must name the current branch or an ancestor"),
            (list(reads("v", "number", "job code")), "field '/events/v': invalid query 'job code'"),
            (from(list(Node::leaf("v", "number")), "../events"), "it starts from the record at hand"),
            (from(list(Node::leaf("v", "number")), "events[*]"), "never gives one for each record above"),
        ] {
            let said = refused(vec![Node::leaf("a", "number"), field]);
            assert!(said.contains(why), "{said}");
        }
        let said = format!("{:#}", inside("rows[*]", vec![Node::leaf("a", "number")]).unwrap_err());
        assert!(said.starts_with("the model cannot read source='rows[*]'"), "{said}");
    }

    #[test]
    fn errors_name_the_address_and_a_remedy() {
        let twice = schema(vec![Node::leaf("a", "number"), Node::leaf("a", "number")], 4).unwrap_err().to_string();
        assert!(twice.contains("'a' twice"), "{twice}");
        let empty = schema(vec![Node::leaf("a", "number"), Node::branch("b", None, vec![])], 4);
        assert!(empty.unwrap_err().to_string().contains("'/b' has no fields"));
        let blind = schema(vec![Node::target("a", "number")], 4).unwrap_err().to_string();
        assert!(blind.contains("no inputs"), "{blind}");
    }

    #[test]
    fn an_index_orders_one_list_and_takes_no_slot() {
        let visits = |fields| Node::branch("visits", Some(4), fields);
        let index = Node::index("when", Some(Granularity::Hours));
        let page = Node::leaf("page", "number");
        let laid = schema(vec![Node::leaf("age", "number"), visits(vec![index.clone(), page.clone()])], 1).unwrap();
        assert_eq!((laid.branches[1].slots, laid.leaves[1].slot), (1, 0));
        let orders = laid.branches[1].index.as_ref().unwrap();
        assert_eq!(laid.reaches(1, &orders.path, true), ["/visits/when"]);
        let error = |fields| schema(fields, 1).unwrap_err().to_string();
        assert!(error(vec![page.clone(), index.clone()]).contains("root holds one record per row"));
        let twice = vec![index.clone(), Node::index("then", None), page.clone()];
        assert!(error(vec![page.clone(), visits(twice)]).contains("at most one"));
        assert!(error(vec![page.clone(), visits(vec![index.clone()])]).contains("no fields"));
        let mut blind = visits(vec![index, page.clone()]);
        if let Node::Branch { shape, .. } = &mut blind {
            (shape.layers, shape.reducer) = (Some(0), Reducer::Mean);
        }
        assert!(error(vec![page, blind]).contains("no attention"));
    }

    #[test]
    fn a_declaration_survives_json() {
        let b = vec![Node::target("c", "number"), Node::index("d", Some(Granularity::Minutes))];
        let fields = vec![Node::leaf("a", "acme_bearing"), Node::branch("b", Some(2), b)];
        let declared = schema(fields, 4).unwrap().declared;
        let text = serde_json::to_string(&declared).unwrap();
        assert_eq!(serde_json::from_str::<Declaration>(&text).unwrap(), declared);
    }
}
