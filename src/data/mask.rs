//! Which records of every leaf the encoder reads, reads as masked, or never sees, and which ones the network is scored
//! at, drawn once per batch.
//!
//! Every random choice has numbers of its own ([`DrawKey::rng`]). So the same rule draws the same records for the same
//! batch, whichever thread draws first, and different rules, nodes and batches draw independently.

use anyhow::Result;
use arrow::array::Array;
use rand::rngs::StdRng;
use rand::seq::IndexedRandom;
use rand::{Rng, SeedableRng};
use std::hash::{DefaultHasher, Hash, Hasher};

use crate::data::frame::Frame;
use crate::schema::rules::{Action, Rule, Split};
use crate::schema::{Leaf, Schema};

/// What a batch's random choices are keyed by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawKey {
    pub seed: u64,
    pub split: Split,
    /// The epoch, which only training draws follow.
    pub epoch: u64,
    /// The batch's position in its epoch.
    pub ordinal: u64,
}

impl DrawKey {
    /// The key of predictions, which draw nothing at random.
    pub fn predict() -> Self {
        Self { seed: 0, split: Split::Predict, epoch: 0, ordinal: 0 }
    }

    /// The key of batch `ordinal` of a validation pass, whose draws repeat in every epoch.
    pub fn validate(seed: u64, ordinal: u64) -> Self {
        Self { seed, split: Split::Validate, epoch: 0, ordinal }
    }

    /// The random numbers of one thing that is drawn for the batch, such as the records a rule chooses. `what` tells it
    /// from everything else that is drawn.
    pub fn rng(&self, what: impl Hash) -> StdRng {
        let epoch = if self.split == Split::Train { self.epoch } else { 0 };
        let mut hasher = DefaultHasher::new();
        (self.seed, self.split.name(), epoch, self.ordinal, what).hash(&mut hasher);
        StdRng::seed_from_u64(hasher.finish())
    }
}

/// Where one leaf's records go. Each holds one flag per record of the leaf's branch.
#[derive(Clone, Debug, PartialEq)]
pub struct Route {
    /// Records with a token in the encoder.
    pub present: Vec<bool>,
    /// Present records read as they are. Other present records read as masked.
    pub visible: Vec<bool>,
    /// Records the leaf's decoder is scored at while learning.
    pub trainable: Vec<bool>,
    /// Records predictions ask the leaf's decoder about.
    pub inferred: Vec<bool>,
}

/// What a rule chose in a batch.
struct Chosen<'a> {
    rule: &'a Rule,
    /// Whether it chose each record of the branch that declared it.
    records: Vec<bool>,
    /// The leaves it reaches in this batch: all of its own, or a few that were drawn.
    leaves: Vec<usize>,
}

/// Route every leaf of a batch, in schema order.
pub fn routes(schema: &Schema, frame: &Frame, key: &DrawKey) -> Result<Vec<Route>> {
    let mut chosen = Vec::with_capacity(schema.rules.len());
    for (id, rule) in schema.rules.iter().enumerate().filter(|(_, rule)| rule.active(key.split)) {
        let mut rng = key.rng(("rule", id));
        let leaves = match rule.fields {
            Some(count) => rule.leaves.choose_multiple(&mut rng, count).copied().collect(),
            None => rule.leaves.clone(),
        };
        chosen.push(Chosen { rule, records: records(frame, rule, &mut rng)?, leaves });
    }
    let dropped = dropped(schema, frame, key);
    let route = |(leaf, node): (usize, &Leaf)| {
        let rules = chosen.iter().filter(|chosen| chosen.leaves.contains(&leaf));
        route(schema, frame, key, leaf, &dropped[node.branch], rules)
    };
    Ok(schema.leaves.iter().enumerate().map(route).collect())
}

/// Route one leaf, of whose branch some records are `dropped`, by the `rules` that reach it.
fn route<'a>(
    schema: &Schema,
    frame: &Frame,
    key: &DrawKey,
    leaf: usize,
    dropped: &[bool],
    rules: impl Iterator<Item = &'a Chosen<'a>>,
) -> Route {
    let node = &schema.leaves[leaf];
    let count = dropped.len();
    // The records that hold a value or a null: those its path reaches, and of which training takes nothing away.
    let mut observed: Vec<bool> = dropped.iter().map(|&dropped| !dropped).collect();
    let absent = frame.leaves[leaf].iter().flat_map(|cells| &cells.absent);
    absent.for_each(|&record| observed[record as usize] = false);
    let ablated = ablated(key, node.policy.ablate, &node.address, count);
    observed.iter_mut().zip(ablated).for_each(|(observed, ablated)| *observed &= !ablated);

    // A target is asked for everywhere, and never read.
    let (mut asked, mut skipped, mut masked) =
        (vec![node.predict; count], vec![node.predict; count], vec![false; count]);
    for Chosen { rule, records, .. } in rules {
        let above = frame.above(schema, node.branch, rule.branch);
        for (record, _) in above.iter().enumerate().filter(|&(_, &above)| records[above as usize]) {
            let reconstruct = rule.action == Action::Reconstruct;
            asked[record] |= reconstruct;
            let hidden = if reconstruct && rule.ablate { &mut skipped } else { &mut masked };
            hidden[record] = true;
        }
    }
    // Nothing is asked of a row without the object the model reads.
    if node.branch == 0 {
        let rows = &frame.levels[0].records;
        asked.iter_mut().enumerate().for_each(|(row, asked)| *asked &= rows.is_valid(row));
    }
    let predicting = key.split == Split::Predict;
    let flags = |flag: &dyn Fn(usize) -> bool| (0..count).map(flag).collect::<Vec<bool>>();
    Route {
        // A prediction reads what it is asked for as masked, whether the data holds it or not.
        present: flags(&|record| !skipped[record] && (observed[record] || predicting && asked[record])),
        visible: flags(&|record| !skipped[record] && !masked[record] && observed[record]),
        trainable: flags(&|record| !predicting && asked[record] && observed[record]),
        inferred: flags(&|record| predicting && asked[record]),
    }
}

/// For each branch, the records that training leaves out. A record above them goes without its whole list, and so do
/// those below without theirs.
fn dropped(schema: &Schema, frame: &Frame, key: &DrawKey) -> Vec<Vec<bool>> {
    let mut dropped = vec![vec![false; frame.rows]];
    for (node, level) in schema.branches.iter().zip(&frame.levels).skip(1) {
        let above = &dropped[node.parent.unwrap_or(0)];
        let lists = ablated(key, node.policy.ablate, &node.address, above.len());
        let gone = |&parent: &u32| above[parent as usize] || lists[parent as usize];
        dropped.push(level.parents.iter().map(gone).collect());
    }
    dropped
}

/// Which of `count` records the `ablate=` of a node takes away from a training batch, each with that chance.
fn ablated(key: &DrawKey, chance: f64, address: &str, count: usize) -> Vec<bool> {
    if key.split != Split::Train || chance == 0.0 {
        return vec![false; count];
    }
    let mut rng = key.rng(("ablate", address));
    (0..count).map(|_| rng.random::<f64>() < chance).collect()
}

/// The records that a rule chooses in the branch that declared it: those its query marks, then a random share of them,
/// alone or in runs of `span`.
fn records(frame: &Frame, rule: &Rule, rng: &mut StdRng) -> Result<Vec<bool>> {
    let level = &frame.levels[rule.branch];
    let mut eligible = match &rule.query {
        Some(query) => {
            let what = if rule.action == Action::Hide { "hide" } else { "reconstruct" };
            frame.flags(rule.branch, query, &format!("{what} query '{}' at '{}'", query.text, rule.address))?
        }
        None => vec![true; level.len()],
    };
    if rule.last {
        eligible.iter_mut().enumerate().for_each(|(record, eligible)| *eligible &= level.is_forecast(record));
    }
    let Some(rate) = rule.rate else { return Ok(eligible) };
    // A span covers the record it starts at and those after it, so a record deep in a run of eligible ones has `span`
    // chances to be covered. A span starts with the chance that makes one of them come true at `rate`:
    // 1 - (1 - chance) ^ span = rate.
    let span = rule.span.unwrap_or(1);
    let chance = 1.0 - (1.0 - rate).powf(1.0 / span as f64);
    // How many more records the latest span covers. It ends early at a record that is not eligible, or not next in its
    // list to the one before, as after a null.
    let mut left = 0;
    let choose = |record: usize| {
        let joined = record > 0
            && level.parents[record] == level.parents[record - 1]
            && level.positions[record] == level.positions[record - 1] + 1;
        if !joined || !eligible[record] {
            left = 0;
        }
        if eligible[record] && rng.random::<f64>() < chance {
            left = span;
        }
        let chosen = left > 0;
        left = left.saturating_sub(1);
        chosen
    };
    Ok((0..level.len()).map(choose).collect())
}

/// Where every record of a branch sits: its row, then its position in each list on the way down, root
/// first. Also the most records a list holds at each depth, with the rows first.
pub fn coordinates(schema: &Schema, frame: &Frame, branch: usize) -> (Vec<usize>, Vec<Vec<u32>>) {
    let mut lengths = vec![frame.rows];
    let mut coordinates = vec![frame.above(schema, branch, 0)];
    for &ancestor in &schema.path(branch)[1..] {
        let level = &frame.levels[ancestor];
        lengths.push(level.lengths.iter().max().map_or(0, |&length| length as usize));
        let above = frame.above(schema, branch, ancestor);
        coordinates.push(above.into_iter().map(|record| level.positions[record as usize]).collect());
    }
    (lengths, coordinates)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::frame::tests::{list, parse};
    use crate::schema::Node;
    use crate::schema::policy::{Hide, Policy, Reconstruct, Task};
    use crate::schema::tests::{predicts, schema};
    use crate::settings::OneOrMany;
    use arrow::datatypes::{DataType as Arrow, Field as Column};

    fn with(field: Node, policy: Policy) -> Node {
        let mut field = field;
        match &mut field {
            Node::Leaf { policy: own, .. } | Node::Branch { policy: own, .. } => *own = policy,
            Node::Index { .. } => unreachable!(),
        }
        field
    }

    fn task(task: Reconstruct) -> Policy {
        Policy { task: vec![Task::Reconstruct(task)], ..Policy::default() }
    }

    fn key(split: Split, epoch: u64, ordinal: u64) -> DrawKey {
        DrawKey { seed: 7, split, epoch, ordinal }
    }

    /// `rows` root records with a number `x`, a number `y` and a flag `hide`.
    fn flat(rows: usize, y: Policy) -> (Schema, Frame) {
        let schema = schema(vec![Node::leaf("x", "number"), with(Node::leaf("y", "number"), y)], 1).unwrap();
        let lines: String =
            (0..rows).map(|row| format!("{{\"x\": {row}, \"y\": {row}, \"hide\": {}}}\n", row % 3 == 0)).collect();
        let columns = vec![
            Column::new("x", Arrow::Float64, true),
            Column::new("y", Arrow::Float64, true),
            Column::new("hide", Arrow::Boolean, true),
        ];
        let frame = Frame::new(&schema, &parse(columns, &lines), true).unwrap();
        (schema, frame)
    }

    /// Whether every record is read as it is.
    fn plain(route: &Route) -> bool {
        !route.visible.contains(&false)
    }

    fn share(flags: &[bool]) -> f64 {
        flags.iter().filter(|&&flag| flag).count() as f64 / flags.len() as f64
    }

    #[test]
    fn a_rate_chooses_its_share_and_draws_again_for_every_batch() {
        let (schema, frame) = flat(20_000, task(Reconstruct { rate: Some(0.35), ..Reconstruct::default() }));
        let first = routes(&schema, &frame, &key(Split::Train, 0, 0)).unwrap();
        let y = &first[1];
        // 20,000 draws at 0.35 have a standard deviation of 0.0034: four of them is 0.013.
        assert!((share(&y.trainable) - 0.35).abs() < 0.013, "{}", share(&y.trainable));
        assert_eq!(y.trainable, y.visible.iter().map(|&visible| !visible).collect::<Vec<_>>());
        assert!(y.present.iter().all(|&present| present));
        assert!(plain(&first[0]) && !first[0].trainable.iter().any(|&on| on));
        let again = routes(&schema, &frame, &key(Split::Train, 0, 0)).unwrap();
        assert_eq!(again, first);
        for other in [key(Split::Train, 1, 0), key(Split::Train, 0, 1)] {
            let other = routes(&schema, &frame, &other).unwrap();
            let both = other[1].trainable.iter().zip(&y.trainable).filter(|&(&one, &two)| one && two).count();
            // Independent draws overlap on 0.35² of the records.
            assert!((both as f64 / 20_000.0 - 0.1225).abs() < 0.012, "{both}");
        }
        // Validation draws the same records in every epoch, and prediction draws none.
        let validate = |epoch| routes(&schema, &frame, &key(Split::Validate, epoch, 0)).unwrap();
        assert_eq!(validate(0), validate(5));
        let predicted = routes(&schema, &frame, &DrawKey::predict()).unwrap();
        assert!(plain(&predicted[1]) && !predicted[1].inferred.iter().any(|&on| on));
    }

    #[test]
    fn a_query_chooses_what_it_marks_in_every_stratum() {
        let (schema, frame) = flat(30, task(Reconstruct { query: Some("hide".into()), ..Reconstruct::default() }));
        let marked: Vec<bool> = (0..30).map(|row| row % 3 == 0).collect();
        for split in [Split::Train, Split::Validate, Split::Test] {
            let route = &routes(&schema, &frame, &key(split, 3, 2)).unwrap()[1];
            assert_eq!(route.trainable, marked);
            assert!(!route.inferred.iter().any(|&on| on));
        }
        let route = &routes(&schema, &frame, &DrawKey::predict()).unwrap()[1];
        assert_eq!(route.inferred, marked);
        assert_eq!(route.visible, marked.iter().map(|&on| !on).collect::<Vec<_>>());
        assert!(!route.trainable.iter().any(|&on| on));
    }

    #[test]
    fn hiding_only_masks_and_only_while_training() {
        let hide = Policy { hide: OneOrMany(vec![Hide::Rate(0.5), Hide::Query("hide".into())]), ..Policy::default() };
        let (schema, frame) = flat(10_000, hide);
        let route = &routes(&schema, &frame, &key(Split::Train, 0, 0)).unwrap()[1];
        assert!(!route.trainable.iter().any(|&on| on));
        // Hidden where marked, and half of the rest: 1/3 + 2/3 · 1/2.
        assert!((share(&route.visible) - 1.0 / 3.0).abs() < 0.02, "{}", share(&route.visible));
        assert!((0..10_000).all(|row| row % 3 != 0 || !route.visible[row]));
        assert!(plain(&routes(&schema, &frame, &key(Split::Validate, 0, 0)).unwrap()[1]));
    }

    #[test]
    fn ablating_reconstruction_takes_the_values_out_and_keeps_them_as_answers() {
        let policy = task(Reconstruct { query: Some("hide".into()), ablate: true, ..Reconstruct::default() });
        let (schema, frame) = flat(9, policy);
        let route = &routes(&schema, &frame, &key(Split::Train, 0, 0)).unwrap()[1];
        let marked: Vec<bool> = (0..9).map(|row| row % 3 == 0).collect();
        assert_eq!(route.trainable, marked);
        assert_eq!(route.present, marked.iter().map(|&on| !on).collect::<Vec<_>>());
        assert_eq!(route.visible, route.present);
    }

    #[test]
    fn ablating_a_leaf_drops_its_value_and_its_answer() {
        let mut gone = Node::target("y", "number");
        if let Node::Leaf { policy, .. } = &mut gone {
            policy.ablate = 0.5;
        }
        let schema = schema(vec![Node::leaf("x", "number"), gone], 1).unwrap();
        let lines: String = (0..10_000).map(|row| format!("{{\"x\": {row}, \"y\": {row}}}\n")).collect();
        let columns = vec![Column::new("x", Arrow::Float64, true), Column::new("y", Arrow::Float64, true)];
        let frame = Frame::new(&schema, &parse(columns, &lines), true).unwrap();
        let route = &routes(&schema, &frame, &key(Split::Train, 0, 0)).unwrap()[1];
        assert!((share(&route.trainable) - 0.5).abs() < 0.02);
        for split in [Split::Validate, Split::Test] {
            assert!(routes(&schema, &frame, &key(split, 0, 0)).unwrap()[1].trainable.iter().all(|&on| on));
        }
    }

    /// Lists of up to eight records with a number `a`, a number `b` and flags.
    fn series(span: Policy) -> (Schema, Frame) {
        let items = with(Node::branch("s", Some(8), vec![Node::leaf("a", "number"), Node::leaf("b", "number")]), span);
        let schema = schema(vec![items], 1).unwrap();
        let mut lines = String::new();
        for row in 0..2_000 {
            let records: Vec<String> = (0..8)
                .map(|position| match (row % 2, position) {
                    // Every other list has a null record in the middle.
                    (1, 4) => "null".to_string(),
                    _ => format!("{{\"a\": {position}, \"b\": 1, \"ok\": {}}}", position % 4 != 3),
                })
                .collect();
            lines.push_str(&format!("{{\"s\": [{}]}}\n", records.join(", ")));
        }
        let inner = vec![
            Column::new("a", Arrow::Float64, true),
            Column::new("b", Arrow::Float64, true),
            Column::new("ok", Arrow::Boolean, true),
        ];
        let frame = Frame::new(&schema, &parse(vec![list("s", inner)], &lines), true).unwrap();
        (schema, frame)
    }

    #[test]
    fn spans_run_over_neighbours_and_stop_at_every_boundary() {
        let span = task(Reconstruct {
            query: Some("ok".into()),
            rate: Some(0.35),
            span: Some(2),
            ignore: OneOrMany(vec!["b".into()]),
            ..Reconstruct::default()
        });
        let (schema, frame) = series(span);
        let routes = routes(&schema, &frame, &key(Split::Validate, 0, 0)).unwrap();
        let (a, b) = (&routes[0], &routes[1]);
        assert!(!b.trainable.iter().any(|&on| on), "ignore exempts b");
        let level = &frame.levels[1];
        let eligible = |record: usize| level.positions[record] % 4 != 3;
        assert!((0..level.len()).all(|record| eligible(record) || !a.trainable[record]));
        // A chosen record after an unchosen one starts a run, which covers the next eligible neighbour.
        let (mut starts, mut extended) = (0, 0);
        for record in 0..level.len() - 1 {
            let begins = a.trainable[record]
                && (record == 0 || !a.trainable[record - 1] || level.parents[record - 1] != level.parents[record]);
            let neighbour = level.parents[record + 1] == level.parents[record]
                && level.positions[record + 1] == level.positions[record] + 1
                && eligible(record + 1);
            if begins && neighbour {
                starts += 1;
                extended += usize::from(a.trainable[record + 1]);
            }
        }
        assert!(starts > 100 && extended == starts, "{extended} of {starts}");
        // Long runs of three eligible records are chosen at close to the rate.
        let covered: Vec<bool> = (0..level.len())
            .filter(|&record| level.positions[record] == 1 && level.parents[record] % 2 == 0)
            .map(|record| a.trainable[record])
            .collect();
        assert!((share(&covered) - 0.35).abs() < 0.05, "{}", share(&covered));
    }

    #[test]
    fn a_branch_rule_chooses_records_and_reaches_every_covered_leaf() {
        let (schema, frame) = series(task(Reconstruct { rate: Some(0.5), ..Reconstruct::default() }));
        let routes = routes(&schema, &frame, &key(Split::Train, 0, 0)).unwrap();
        assert_eq!(routes[0].trainable, routes[1].trainable);
        assert!((share(&routes[0].trainable) - 0.5).abs() < 0.02);
    }

    #[test]
    fn ablating_a_branch_drops_whole_lists() {
        let policy = Policy { ablate: 0.5, ..Policy::default() };
        let items = with(Node::branch("s", Some(8), vec![Node::target("a", "number")]), policy);
        let schema = schema(vec![Node::leaf("x", "number"), items], 1).unwrap();
        let lines: String =
            (0..4_000).map(|row| format!("{{\"x\": {row}, \"s\": [{{\"a\": 1}}, {{\"a\": 2}}]}}\n")).collect();
        let inner = vec![Column::new("a", Arrow::Float64, true)];
        let columns = vec![Column::new("x", Arrow::Float64, true), list("s", inner)];
        let frame = Frame::new(&schema, &parse(columns, &lines), true).unwrap();
        let route = &routes(&schema, &frame, &key(Split::Train, 0, 0)).unwrap()[1];
        assert!(route.trainable.chunks(2).all(|pair| pair[0] == pair[1]));
        assert!((share(&route.trainable) - 0.5).abs() < 0.03);
    }

    #[test]
    fn fields_reconstructs_a_few_leaves_in_every_batch() {
        let names = ["a", "b", "c", "d", "e"];
        let mut fields: Vec<Node> = names.iter().map(|name| Node::leaf(name, "number")).collect();
        fields.push(Node::leaf("r", "number"));
        let mut declared = schema(fields, 1).unwrap().declared;
        declared.policy = task(Reconstruct {
            fields: Some(2),
            ignore: OneOrMany(vec!["r".into()]),
            ablate: true,
            ..Reconstruct::default()
        });
        let schema = Schema::new(declared, &predicts).unwrap();
        let lines: String = (0..10)
            .map(|row| format!("{{\"a\": {row}, \"b\": 1, \"c\": 1, \"d\": 1, \"e\": 1, \"r\": 1}}\n"))
            .collect();
        let columns =
            ["a", "b", "c", "d", "e", "r"].iter().map(|name| Column::new(*name, Arrow::Float64, true)).collect();
        let frame = Frame::new(&schema, &parse(columns, &lines), true).unwrap();
        let mut counts = [0; 6];
        for ordinal in 0..500 {
            let routes = routes(&schema, &frame, &key(Split::Train, 0, ordinal)).unwrap();
            let taught: Vec<usize> = (0..6).filter(|&leaf| routes[leaf].trainable.iter().all(|&on| on)).collect();
            assert_eq!(taught.len(), 2, "{taught:?}");
            assert!(taught.iter().all(|&leaf| !routes[leaf].present.iter().any(|&on| on)));
            taught.iter().for_each(|&leaf| counts[leaf] += 1);
        }
        assert_eq!(counts[5], 0);
        assert!(counts[..5].iter().all(|&count| (count as f64 / 500.0 - 0.4).abs() < 0.08), "{counts:?}");
        let predicted = routes(&schema, &frame, &DrawKey::predict()).unwrap();
        assert!(predicted.iter().all(|route| plain(route) && !route.inferred.iter().any(|&on| on)));
    }
}
