//! The policies of a schema's nodes, checked where they stand and compiled into one [`Rule`] for each action.
//!
//! The data pipeline draws each rule's records once per batch ([`crate::data::mask`]), and the network learns from
//! what is chosen.

use anyhow::{Result, anyhow, bail, ensure};
use itertools::Itertools;
use serde::{Deserialize, Serialize};
use strum::IntoStaticStr;

use super::policy::{Forecast, Hide, Policy, Reconstruct, Task, selector};
use super::{Node, Overflow, Predicts, Schema};
use crate::query::Path;
use crate::settings;

/// What a rule does to the records it chooses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Read them as masked while training: input dropout.
    Hide,
    /// Read them as masked, or not at all when ablating, and learn to say what they hold.
    Reconstruct,
}

/// Which records a batch is drawn for. Hiding happens only while training, and draws repeat for every
/// epoch outside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, IntoStaticStr)]
#[serde(rename_all = "lowercase")]
#[strum(serialize_all = "lowercase")]
pub enum Split {
    Train,
    Validate,
    Test,
    Predict,
}

impl Split {
    /// Its name in metrics, and in the keys of random draws.
    pub fn name(self) -> &'static str {
        self.into()
    }
}

/// One action on chosen records, compiled from a declaration.
#[derive(Clone, Debug, PartialEq)]
pub struct Rule {
    /// The branch among whose records it chooses: the declaring one, or that of the declaring leaf.
    pub branch: usize,
    /// Address of the declaring node.
    pub address: String,
    /// What declared it: `hide`, `reconstruct` or `forecast`.
    pub kind: &'static str,
    pub action: Action,
    /// The leaves it hides or reconstructs, in schema order.
    pub leaves: Vec<usize>,
    /// Where the declaring record holds the Boolean that marks what to choose.
    pub query: Option<Path>,
    /// `None` chooses every eligible record.
    pub rate: Option<f64>,
    pub span: Option<usize>,
    /// Whether it chooses the last records of each list, as many as the branch's window says
    /// ([`Level::horizons`](crate::data::frame::Level::horizons)).
    pub last: bool,
    /// Whether what it chooses is taken out of the encoder, rather than masked.
    pub ablate: bool,
    /// How many of its leaves it reconstructs in each batch, drawn at random. `None` is all of them.
    pub fields: Option<usize>,
}

impl Rule {
    /// Whether the rule chooses at random, so that prediction leaves it out.
    pub fn sampled(&self) -> bool {
        self.rate.is_some() || self.fields.is_some()
    }

    /// Whether the rule applies in a split: a forecast's in every one, other hiding only while training, and
    /// random choices everywhere but prediction.
    pub fn active(&self, split: Split) -> bool {
        match (split, self.action) {
            _ if self.last => true,
            (Split::Train, _) => true,
            (_, Action::Hide) => false,
            (Split::Predict, _) => !self.sampled(),
            _ => true,
        }
    }
}

/// Where a policy sits.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NodeKind {
    Root,
    Branch,
    Leaf,
}

/// Check every node's policy, compile its rules, and settle what each leaf is: an input, a target
/// with a decoder, and a prediction.
pub fn bind(schema: &mut Schema, predicts: Predicts) -> Result<()> {
    let mut rules = Vec::new();
    for (branch, node) in schema.branches.iter().enumerate() {
        let site = if branch == 0 { NodeKind::Root } else { NodeKind::Branch };
        check_policy(&node.policy, site, &node.address)?;
        check_children(schema, branch)?;
        check_forecast(schema, branch, predicts)?;
        // Tasks leave alone targets, which are answers already as what a forecast predicts is, and what cannot be one.
        let asked = |&leaf: &usize| {
            let node = &schema.leaves[leaf];
            let forecast = schema.branches[node.branch].policy.forecast();
            let predicted = forecast.is_some_and(|task| task.targets.contains(&node.name));
            predicts(&node.kind) && !node.predict && !predicted
        };
        rules.extend(compile(&node.policy, branch, &node.address, &beneath(schema, branch), &asked)?);
    }
    for (leaf, node) in schema.leaves.iter().enumerate() {
        check_policy(&node.policy, NodeKind::Leaf, &node.address)?;
        let (kind, address, predicts) = (&node.kind, &node.address, predicts(&node.kind));
        ensure!(
            predicts || !node.predict,
            "field '{address}' is a target, but type '{kind}' cannot be predicted. Drop predict=True"
        );
        ensure!(
            predicts || node.policy.task.is_empty(),
            "field '{address}' has a task, but type '{kind}' cannot be predicted, so it cannot be reconstructed. Drop \
             the task"
        );
        let own = compile(&node.policy, node.branch, address, &[(node.name.as_str(), leaf)], &|_| true)?;
        ensure!(
            !node.predict || own.iter().all(|rule| rule.action == Action::Hide),
            "task conflict between supervised and reconstruct on '{address}': both tasks claim the same answers"
        );
        rules.extend(own);
    }
    for (leaf, node) in schema.leaves.iter_mut().enumerate() {
        let mut asking = rules.iter().filter(|rule| rule.action == Action::Reconstruct && rule.leaves.contains(&leaf));
        let always = |rule: &&Rule| !rule.sampled() && rule.query.is_none();
        node.input = !node.predict && !asking.clone().filter(always).any(|rule| rule.ablate);
        node.scored = node.predict || asking.clone().next().is_some();
        node.decoded = node.predict || asking.any(|rule| !rule.sampled());
    }
    schema.rules = rules;
    Ok(())
}

/// Every leaf beneath a branch, with the name of the branch's own child that it is or sits in.
fn beneath(schema: &Schema, branch: usize) -> Vec<(&str, usize)> {
    let node = &schema.branches[branch];
    let own = node.leaves.iter().map(|&leaf| (schema.leaves[leaf].name.as_str(), leaf));
    let below = node.children.iter().flat_map(|&(child, _)| {
        let name = schema.branches[child].name.as_str();
        beneath(schema, child).into_iter().map(move |(_, leaf)| (name, leaf))
    });
    own.chain(below).sorted_unstable_by_key(|&(_, leaf)| leaf).collect()
}

/// Check that a branch's tasks name children that it declares.
fn check_children(schema: &Schema, branch: usize) -> Result<()> {
    let (node, children) = (&schema.branches[branch], declared(schema, branch));
    let ignored = node.policy.task.iter().filter_map(|task| match task {
        Task::Reconstruct(task) => Some(task.ignore.iter()),
        Task::Forecast(_) | Task::Contrast(_) => None,
    });
    let names: Vec<&str> = children.iter().map(Node::name).collect();
    if let Some(stranger) = ignored.flatten().find(|name| !names.contains(&name.as_str())) {
        bail!(
            "branch '{}' ignore names unknown direct child '{stranger}'; choose from {}",
            node.address,
            names.join(", ")
        );
    }
    let contrasts = node.policy.task.iter().filter(|task| matches!(task, Task::Contrast(_))).count();
    ensure!(contrasts < 2, "branch '{}' has more than one contrast(...). Give it one", node.address);
    Ok(())
}

/// Check the forecast of a branch, which reads the last records of its lists and fields of its own.
fn check_forecast(schema: &Schema, branch: usize, predicts: Predicts) -> Result<()> {
    let node = &schema.branches[branch];
    let Some(task) = node.policy.forecast() else { return Ok(()) };
    let place = &node.address;
    let forecasts = node.policy.task.iter().filter(|task| matches!(task, Task::Forecast(_))).count();
    ensure!(forecasts == 1, "branch '{place}' has more than one forecast(...). Give it one, with every target");
    ensure!(
        node.length.is_some() && matches!(node.overflow, Overflow::Tail | Overflow::Random),
        "branch '{place}' has a forecast(...), which reads the last records of its lists. Give it a length, and \
         overflow='tail' or 'random'"
    );
    let fields = declared(schema, branch).iter().filter(|field| matches!(field, Node::Leaf { .. }));
    let fields: Vec<&str> = fields.map(Node::name).collect();
    let own = |name: &str| schema.leaves.iter().find(|leaf| leaf.branch == branch && leaf.name == *name);
    for (role, names) in [("targets", &task.targets), ("known", &task.known)] {
        for name in names.iter() {
            ensure!(
                fields.contains(&name.as_str()),
                "branch '{place}' has no field '{name}' for forecast({role}=...). It has: {}",
                fields.join(", ")
            );
            ensure!(
                own(name).is_none_or(|leaf| leaf.sources.iter().all(|source| source.up == 0)),
                "field '{place}/{name}' reads a record above its own, so a forecast cannot tell it, or read it, in \
                 each record. Compute it in a preprocessor"
            );
        }
    }
    for leaf in task.targets.iter().filter_map(|name| own(name)) {
        let (address, kind) = (&leaf.address, &leaf.kind);
        ensure!(
            !leaf.predict && leaf.policy.task.is_empty(),
            "task conflict between {} on '{address}' and forecast on '{place}': both tasks claim the same answers",
            if leaf.predict { "supervised" } else { "reconstruct" }
        );
        ensure!(predicts(kind), "type '{kind}' cannot be predicted, so no forecast can tell '{address}'");
    }
    Ok(())
}

/// A branch's fields as declared, with the indexes and inactive fields that the schema leaves out.
fn declared(schema: &Schema, branch: usize) -> &[Node] {
    let names = schema.branches[branch].address.split('/').filter(|name| !name.is_empty());
    names.fold(&schema.declared.fields, |fields, name| {
        let mut children = fields.iter().filter_map(|field| match field {
            Node::Branch { name: own, fields, .. } if own == name => Some(fields),
            _ => None,
        });
        children.next().expect("a branch of the schema is declared")
    })
}

fn check_policy(policy: &Policy, site: NodeKind, address: &str) -> Result<()> {
    settings::check(policy).map_err(|why| anyhow!("'{address}': {why}"))?;
    ensure!(
        site != NodeKind::Root || policy.ablate == 0.0,
        "ablate applies to a leaf or child branch; the model root is always present"
    );
    ensure!(
        site == NodeKind::Root || !policy.embed,
        "'{address}' has embed=True, but relflow writes only the model's own representation so far. \
         Use Model(embed=True)"
    );
    for task in &policy.task {
        task.check()?;
        match (task, site) {
            (Task::Reconstruct(task), NodeKind::Leaf) => {
                let given = [
                    ("fields", task.fields.is_some()),
                    ("ignore", !task.ignore.is_empty()),
                    ("span", task.span.is_some()),
                ];
                if let Some((option, _)) = given.into_iter().find(|(_, given)| *given) {
                    bail!("reconstruct({option}=...) is for a branch, not for the leaf '{address}'");
                }
            }
            (Task::Reconstruct(task), NodeKind::Root) => ensure!(
                task.span.is_none(),
                "reconstruct(span=...) selects repeated child branch rows; the model root is a singleton"
            ),
            (Task::Reconstruct(_), NodeKind::Branch) | (Task::Forecast(_) | Task::Contrast(_), NodeKind::Branch) => {}
            (Task::Forecast(_), _) => {
                bail!("forecast(...) tells the last records of a list. Give it to a branch, not to '{address}'")
            }
            (Task::Contrast(_), _) => {
                bail!("contrast(...) tells the records of a list apart. Give it to a branch, not to '{address}'")
            }
        }
    }
    Ok(())
}

/// The rules of one node's policy, in order: hides first, each selector once, then tasks. `beneath` has the leaves they
/// may reach, each with the name of the node's child it is in, and `asked` says which of them a task may ask for.
fn compile(
    policy: &Policy,
    branch: usize,
    address: &str,
    beneath: &[(&str, usize)],
    asked: &dyn Fn(&usize) -> bool,
) -> Result<Vec<Rule>> {
    let reach = |keep: &dyn Fn(&str) -> bool| -> Vec<usize> {
        beneath.iter().filter(|(child, _)| keep(child)).map(|&(_, leaf)| leaf).collect()
    };
    let rule = |kind, action, leaves| Rule {
        branch,
        address: address.to_string(),
        kind,
        action,
        leaves,
        query: None,
        rate: None,
        span: None,
        last: false,
        ablate: false,
        fields: None,
    };
    let mut rules: Vec<Rule> = Vec::new();
    for (at, hide) in policy.hide.iter().enumerate().filter(|(_, hide)| **hide != Hide::Rate(0.0)) {
        let hides = rule("hide", Action::Hide, reach(&|_| true));
        match hide {
            _ if policy.hide[..at].contains(hide) => {}
            Hide::Rate(rate) => rules.push(Rule { rate: Some(*rate), ..hides }),
            Hide::Query(query) => rules.push(Rule { query: Some(selector(query, "hide=")?), ..hides }),
        }
    }
    for task in &policy.task {
        match task {
            // In the last records of a list: ask for the targets, and hide the rest but for what is known.
            Task::Forecast(Forecast { targets, known, .. }) => {
                let among = |names: &[String], child: &str| names.iter().any(|name| name == child);
                let hidden = reach(&|child| !among(targets, child) && !among(known, child));
                rules.push(Rule { last: true, ..rule("forecast", Action::Hide, hidden) });
                let predicted = reach(&|child| among(targets, child));
                rules.push(Rule { last: true, ..rule("forecast", Action::Reconstruct, predicted) });
            }
            // It hides and asks nothing of the fields: its windows are cut from the records' tokens.
            Task::Contrast(_) => {}
            Task::Reconstruct(Reconstruct { rate: Some(0.0), .. }) => {}
            Task::Reconstruct(task) => {
                let leaves = reach(&|child| !task.ignore.iter().any(|name| name == child));
                let query = task.query.as_deref().map(|query| selector(query, "reconstruct(query=...)")).transpose()?;
                rules.push(Rule {
                    query,
                    rate: task.rate.filter(|&rate| rate < 1.0),
                    span: task.span,
                    ablate: task.ablate,
                    fields: task.fields,
                    ..rule("reconstruct", Action::Reconstruct, leaves.into_iter().filter(asked).collect())
                });
            }
        }
    }
    Ok(rules)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::Node;
    use crate::schema::tests::schema;
    use crate::settings::OneOrMany;

    fn reconstruct(task: Reconstruct) -> Policy {
        Policy { task: vec![Task::Reconstruct(task)], ..Policy::default() }
    }

    fn with(field: Node, policy: Policy) -> Node {
        let mut field = field;
        match &mut field {
            Node::Leaf { policy: own, .. } | Node::Branch { policy: own, .. } => *own = policy,
            Node::Index { .. } => unreachable!(),
        }
        field
    }

    #[test]
    fn a_task_survives_json_in_relflows_shape() {
        let task = Task::Reconstruct(Reconstruct { rate: Some(0.35), span: Some(2), ..Reconstruct::default() });
        let text = serde_json::to_string(&task).unwrap();
        assert!(text.contains("\"kind\":\"reconstruct\""), "{text}");
        assert_eq!(serde_json::from_str::<Task>(&text).unwrap(), task);
        let policy: Policy = serde_json::from_str(r#"{"hide": [0.2, "redacted"], "ablate": 0.5}"#).unwrap();
        assert_eq!(*policy.hide, vec![Hide::Rate(0.2), Hide::Query("redacted".into())]);
        assert!(serde_json::from_str::<Task>(r#"{"kind": "reconstruct", "speed": 1}"#).is_err());
    }

    #[test]
    fn roles_follow_the_rules_that_reach_a_leaf() {
        let items = with(
            Node::branch("items", Some(4), vec![Node::leaf("a", "number"), Node::leaf("b", "number")]),
            reconstruct(Reconstruct { rate: Some(0.5), ignore: OneOrMany(vec!["b".into()]), ..Reconstruct::default() }),
        );
        let queried = with(
            Node::leaf("q", "number"),
            reconstruct(Reconstruct { query: Some("hide".into()), ..Default::default() }),
        );
        let gone = with(Node::leaf("g", "number"), reconstruct(Reconstruct { ablate: true, ..Default::default() }));
        let laid =
            schema(vec![Node::leaf("x", "number"), items, queried, gone, Node::target("y", "number")], 1).unwrap();
        let roles: Vec<_> =
            laid.leaves.iter().map(|leaf| (leaf.name.as_str(), leaf.input, leaf.scored, leaf.decoded)).collect();
        assert_eq!(
            roles,
            vec![
                ("x", true, false, false),
                ("a", true, true, false),
                ("b", true, false, false),
                ("q", true, true, true),
                ("g", false, true, true),
                ("y", false, true, true),
            ]
        );
        let leaves: Vec<_> = laid.rules.iter().map(|rule| rule.leaves.as_slice()).collect();
        assert_eq!(leaves, [[1], [3], [4]]);
    }

    #[test]
    fn a_rate_of_one_chooses_everything_and_zero_nothing() {
        let all = with(Node::leaf("a", "number"), reconstruct(Reconstruct { rate: Some(1.0), ..Default::default() }));
        let none = with(Node::leaf("b", "number"), reconstruct(Reconstruct { rate: Some(0.0), ..Default::default() }));
        let laid = schema(vec![Node::leaf("x", "number"), all, none], 1).unwrap();
        assert_eq!(laid.rules.len(), 1);
        assert_eq!(laid.rules[0].rate, None);
        assert!(laid.leaves[1].decoded && !laid.leaves[2].scored);
    }

    #[test]
    fn misplaced_options_are_refused_as_relflow_refuses_them() {
        let error = |field: Node| schema(vec![Node::leaf("x", "number"), field], 1).unwrap_err().to_string();
        let leaf = |task| with(Node::leaf("a", "number"), reconstruct(task));
        assert!(error(leaf(Reconstruct { fields: Some(2), ..Default::default() })).contains("is for a branch"));
        assert!(
            error(leaf(Reconstruct { rate: Some(0.5), span: Some(2), ..Default::default() }))
                .contains("is for a branch")
        );
        assert!(error(leaf(Reconstruct { span: Some(2), ..Default::default() })).contains("needs a rate"));
        let stranger = with(
            Node::branch("items", None, vec![Node::leaf("a", "number")]),
            reconstruct(Reconstruct { ignore: OneOrMany(vec!["z".into()]), ..Reconstruct::default() }),
        );
        assert!(error(stranger).contains("unknown direct child 'z'"));
        let both = with(Node::target("y", "number"), reconstruct(Reconstruct::default()));
        assert!(error(both).contains("both tasks claim the same answers"));
        let hidden =
            with(Node::leaf("a", "number"), Policy { hide: OneOrMany(vec![Hide::Rate(1.0)]), ..Policy::default() });
        assert!(error(hidden).contains("'/a': hide: must be at least 0 and below 1"));
    }
}
