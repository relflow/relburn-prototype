//! What a model knows of its data: one pass over it, before training, measures every field and every
//! list, and the [`Profile`] that pass finishes with is what the model binds to, what it saves with its
//! weights, and what a profile of other data is compared with to see how far that data drifted.
//!
//! Each data type decides what it learns of a field ([`Kind::learn`](leaftypes::Kind::learn)), and how two profiles of
//! it merge and how far apart they are ([`Fingerprint`](leaftypes::Fingerprint)). The core measures what every field
//! shares: how many of its cells are in each [`state`], and how long its lists are. Every part keeps to a fixed size
//! however many rows are read, but for the labels of Category, Set and Group, which their vocabularies hold anyway.
//!
//! Statistics are measured here and nowhere else: training changes none, though the vocabularies of
//! Category, Set and Group admit the labels training finds that the profile did not read.

use anyhow::{Context, Result, bail, ensure};
use arrow::array::Array;
use arrow::datatypes::{Schema as Columns, SchemaRef};
use itertools::Itertools;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::data::frame::{Frame, Level, raise, span};
use crate::data::layout::Layout;
use crate::data::load::SampleSize;
use crate::leaftypes::helpers::digest::Digest;
use crate::leaftypes::helpers::drift::{self, Drift};
use crate::leaftypes::{self, AnyKind, AnyLearner, Column, Skipped};
use crate::schema::Schema;
use crate::settings::Options;
use crate::tensors::state;

/// Everything one pass over some data measured.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    /// Rows read.
    pub rows: u64,
    /// How the rows of each source read were chosen: every one, a share, or the first so many.
    pub samples: Vec<SampleSize>,
    /// The columns of the first source read, which say how to read plain rows.
    #[serde(with = "columns")]
    pub columns: SchemaRef,
    /// Each field, in the order of the schema's leaves.
    pub fields: Vec<MeasuredLeaf>,
    /// Each branch's lists, in the order of the schema's branches, the root's first.
    pub lists: Vec<MeasuredLists>,
}

/// What a profile measured of one field.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasuredLeaf {
    pub address: String,
    /// The field's type, so that a field of another type at the same address starts fresh.
    pub kind: String,
    /// The field's options when it was measured.
    pub options: Options,
    /// Where the branch that holds the field is among [`Profile::lists`].
    pub branch: usize,
    pub states: StateCounts,
    /// What the type learned: what binding reads, and the field's part of the fingerprint.
    pub learned: Value,
}

/// How many cells of a field were in each [`state`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateCounts {
    /// Cells with a value the type reads, but for those of a hurdle.
    pub valued: u64,
    /// Cells that hold a value the field declares as its hurdle, such as the refund of an order that had none.
    #[serde(default)]
    pub hurdle: u64,
    /// Records without a value. Blank text and NaT are missing values too.
    pub null: u64,
    /// Records the field's path does not reach, such as a list with no element where it reads one.
    #[serde(default)]
    pub absent: u64,
    /// Places past the last record of a list, up to the room its branch has: [`MeasuredLists::padded`] of the field's
    /// branch.
    pub padded: u64,
    /// Values hidden from the encoder. A profile hides none: training hides some in every batch.
    pub masked: u64,
    /// Values that mean nothing to the type, such as NaN.
    pub other: u64,
}

impl StateCounts {
    /// The counts, in the order of [`state`]'s numbers. An absent cell is in none of them: it has no token. One at a
    /// hurdle holds a value to a network, which tells it from the others by the hurdle's own scores.
    pub fn counts(&self) -> [u64; state::COUNT] {
        let mut counts = [0; state::COUNT];
        counts[state::VALUED] = self.valued + self.hurdle;
        counts[state::NULL] = self.null;
        counts[state::PADDED] = self.padded;
        counts[state::MASKED] = self.masked;
        counts[state::OTHER] = self.other;
        counts
    }

    /// The counts of the states a cell's truth can be in, which weigh the state loss's classes:
    /// padding and masks never are.
    pub fn truths(&self) -> [u64; state::COUNT] {
        let mut counts = self.counts();
        counts[state::PADDED] = 0;
        counts[state::MASKED] = 0;
        counts
    }

    fn add(&mut self, other: &StateCounts) {
        self.valued += other.valued;
        self.hurdle += other.hurdle;
        self.null += other.null;
        self.absent += other.absent;
        self.masked += other.masked;
        self.other += other.other;
    }
}

/// What a profile measured of one branch's lists. The root's lists are its rows, of one record each.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasuredLists {
    pub address: String,
    /// The most positions a list keeps, if the branch says: its length, and what a forecast reads beyond it.
    pub length: Option<usize>,
    /// Lists read: one under each live record of the parent branch, null lists among them.
    pub lists: u64,
    /// Live records in the lists, once cut to the branch's length.
    pub records: u64,
    /// The most positions one list held before it was cut. A null record holds one.
    pub longest: u64,
    /// Lists that held more positions than the branch's length, and were cut.
    pub over: u64,
    /// The most tokens one list held, which sizes a branch without a length.
    pub tokens: usize,
    /// How many positions each list held before it was cut, a null list none.
    pub lengths: Digest,
}

impl MeasuredLists {
    /// The lists of a branch no data has measured.
    pub fn new(address: &str, length: Option<usize>) -> Self {
        Self {
            address: address.to_string(),
            length,
            lists: 0,
            records: 0,
            longest: 0,
            over: 0,
            tokens: 1,
            lengths: Digest::default(),
        }
    }

    /// Positions each list of the branch has room for: the branch's length, or the most one list held.
    pub fn room(&self) -> u64 {
        self.length.map_or(self.longest, |length| length as u64)
    }

    /// Positions of the lists read that hold no live record, each list having the same [`room`](Self::room).
    pub fn padded(&self) -> u64 {
        (self.lists * self.room()).saturating_sub(self.records)
    }

    /// Fold in the lists of a branch in a frame: how many positions each held before it was cut, and how many records and
    /// tokens it kept.
    fn measure(&mut self, level: &Level, layout: &Layout) {
        let positions: Vec<f64> = (0..level.lists.len()).map(|list| span(&level.lists, list).len() as f64).collect();
        let length = self.length.map_or(f64::INFINITY, |length| length as f64);
        self.lists += positions.len() as u64;
        self.records += level.len() as u64;
        self.over += positions.iter().filter(|&&positions| positions > length).count() as u64;
        self.longest = positions.iter().fold(self.longest, |longest, &positions| longest.max(positions as u64));
        self.tokens = layout.lists.runs().fold(self.tokens, |most, tokens| most.max(tokens.len()));
        self.lengths.update(&positions);
    }

    fn merge(&mut self, other: &MeasuredLists) {
        self.lists += other.lists;
        self.records += other.records;
        self.longest = self.longest.max(other.longest);
        self.over += other.over;
        self.tokens = self.tokens.max(other.tokens);
        self.lengths.merge(&other.lengths);
    }
}

/// How far one part of the data moved from one profile to another, as [`Profile::drift`] measures it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Drifted {
    /// The field's address, or the branch's.
    pub address: String,
    /// The field's type, or `list` for a branch's lists.
    pub kind: String,
    /// What moved: `states`, how many cells hold a value; `values`, what the values are; or `lengths`,
    /// how long lists are.
    pub part: String,
    /// From 0, the same, to 1, nothing in common.
    pub score: f64,
    /// The measures behind the score, by name.
    pub measures: BTreeMap<String, f64>,
}

impl Drifted {
    fn new(address: &str, kind: &str, part: &str, drift: Drift) -> Self {
        let (address, kind, part) = (address.to_string(), kind.to_string(), part.to_string());
        Self { address, kind, part, score: drift.score, measures: drift.measures }
    }
}

impl Profile {
    /// What was measured, by address and type: each field, then each branch's lists.
    fn measured(&self) -> impl Iterator<Item = (&str, &str)> {
        let fields = self.fields.iter().map(|field| (field.address.as_str(), field.kind.as_str()));
        fields.chain(self.lists.iter().map(|lists| (lists.address.as_str(), "list")))
    }

    /// Check that the profile measured the fields and lists of `schema`, so that a model of it can be bound to it.
    pub fn check(&self, schema: &Schema) -> Result<()> {
        let leaves = schema.leaves.iter().map(|leaf| (leaf.address.as_str(), leaf.kind.as_str()));
        let asked = leaves.chain(schema.branches.iter().map(|branch| (branch.address.as_str(), "list")));
        self.same(asked, "the model has").context("this profile is not of the model's data. Profile the data again")
    }

    /// Check that the profile measured these, or say what is the first that it did not. `whose` says who asks for them.
    fn same<'a>(&'a self, asked: impl Iterator<Item = (&'a str, &'a str)>, whose: &str) -> Result<()> {
        let named =
            |one: Option<(&str, &str)>| one.map_or("nothing".into(), |(address, kind)| format!("{kind} '{address}'"));
        let different =
            self.measured().zip_longest(asked).map(|pair| pair.left_and_right()).find(|(one, two)| one != two);
        match different {
            Some((own, other)) => bail!("the profile measured {} where {whose} {}", named(own), named(other)),
            None => Ok(()),
        }
    }

    /// Fold in a profile of other rows of the same fields, as if one pass had read both: rows and
    /// counts add up, and each type merges what it learned. The columns stay this profile's.
    pub fn merge(&mut self, other: &Profile) -> Result<()> {
        self.same(other.measured(), "the other has")?;
        self.rows += other.rows;
        for sample in &other.samples {
            if !self.samples.contains(sample) {
                self.samples.push(*sample);
            }
        }
        for (own, theirs) in self.lists.iter_mut().zip(&other.lists) {
            own.merge(theirs);
        }
        for (own, theirs) in self.fields.iter_mut().zip(&other.fields) {
            let kind = leaftypes::find(&own.kind, &own.address)?;
            kind.merge(&mut own.learned, &theirs.learned)
                .with_context(|| format!("{} '{}' could not merge two profiles", own.kind, own.address))?;
            own.states.add(&theirs.states);
        }
        self.pad();
        Ok(())
    }

    /// The fields and the branches that no data was read of, as those added to a model since.
    pub fn unread(&self) -> (Vec<usize>, Vec<usize>) {
        let unread = |field: &MeasuredLeaf| StateCounts { padded: 0, ..field.states } == StateCounts::default();
        let fields = self.fields.iter().positions(unread);
        (fields.collect(), self.lists.iter().positions(|lists| lists.lists == 0).collect())
    }

    /// Count each field's padded positions again from its branch's lists.
    pub fn pad(&mut self) {
        for field in &mut self.fields {
            field.states.padded = self.lists[field.branch].padded();
        }
    }

    /// How far this profile's data moved from `reference`'s, field by field and list by list: how many
    /// cells hold a value, what the values are, as each type tells, and how long lists are. The root's
    /// lists are its rows, which have no length to compare.
    pub fn drift(&self, reference: &Profile) -> Result<Vec<Drifted>> {
        self.same(reference.measured(), "the other has")?;
        let mut found = Vec::new();
        for (own, theirs) in reference.fields.iter().zip(&self.fields) {
            if let Some(drift) = states(&own.states, &theirs.states) {
                found.push(Drifted::new(&own.address, &own.kind, "states", drift));
            }
            let kind = leaftypes::find(&own.kind, &own.address)?;
            let values = kind.drift(&own.learned, &theirs.learned);
            let values =
                values.with_context(|| format!("{} '{}' could not compare two profiles", own.kind, own.address))?;
            if let Some(drift) = values {
                found.push(Drifted::new(&own.address, &own.kind, "values", drift));
            }
        }
        for (own, theirs) in reference.lists.iter().zip(&self.lists).skip(1) {
            let Some(drift) = drift::numbers(&own.lengths, &theirs.lengths) else { continue };
            let over = |lists: &MeasuredLists| lists.over as f64 / lists.lists.max(1) as f64;
            let drift = drift.with("over", over(theirs) - over(own));
            found.push(Drifted::new(&own.address, "list", "lengths", drift));
        }
        Ok(found)
    }
}

/// How far the shares of a field's records with a value, without one, with one that means nothing, out of its path's
/// reach and at its hurdle moved, or None if either profile read none. Padding is the lists', which are compared apart.
fn states(reference: &StateCounts, current: &StateCounts) -> Option<Drift> {
    let counts = |states: &StateCounts| [states.valued, states.null, states.other, states.absent, states.hurdle];
    let (before, after) = (counts(reference), counts(current));
    let share = |counts: [u64; 5], state: usize| counts[state] as f64 / counts.iter().sum::<u64>() as f64;
    let found = drift::counts(&before, &after)?;
    let states = [(1, "null"), (2, "other"), (3, "absent"), (4, "hurdle")];
    Some(states.into_iter().fold(found, |found, (at, name)| found.with(name, share(after, at) - share(before, at))))
}

/// Builds a [`Profile`] from a stream of frames.
pub struct Profiler {
    schema: Arc<Schema>,
    rows: u64,
    leaves: Vec<(StateCounts, Box<dyn AnyLearner>)>,
    lists: Vec<MeasuredLists>,
}

impl Profiler {
    pub fn new(schema: Arc<Schema>, types: Vec<Arc<dyn AnyKind>>) -> Result<Self> {
        let learners = schema
            .leaves
            .iter()
            .zip(&types)
            .map(|(leaf, kind)| Ok((StateCounts::default(), kind.learner(&leaf.options)?)));
        Ok(Self {
            leaves: learners.collect::<Result<_>>()?,
            rows: 0,
            lists: (0..schema.branches.len())
                .map(|branch| MeasuredLists::new(&schema.branches[branch].address, schema.records(branch)))
                .collect(),
            schema,
        })
    }

    /// Fold a frame in. It must hold every target.
    pub fn observe(&mut self, frame: &Frame) -> Result<()> {
        raise(&frame.faults)?;
        self.rows += frame.rows as u64;
        let every = |branch: usize| vec![true; frame.levels[branch].len() * self.schema.inputs(branch).count()];
        let layouts = Layout::all(&self.schema, frame, &vec![1; self.lists.len()], &every);
        for ((lists, level), layout) in self.lists.iter_mut().zip(&frame.levels).zip(&layouts) {
            lists.measure(level, layout);
        }
        let fields = self.leaves.par_iter_mut().zip(&self.schema.leaves).zip(&frame.leaves);
        fields.try_for_each(|(((states, learner), leaf), reading)| {
            let Some(reading) = reading else { return Ok(()) };
            let column = Column::new(&leaf.address, &reading.sources);
            let Skipped { others, nulls, hurdled } = learner.learn(&column)?;
            let records = frame.levels[leaf.branch].len();
            states.valued += reading.len() as u64 - others - nulls - hurdled;
            states.hurdle += hurdled;
            states.null += (records - reading.len() - reading.absent.len()) as u64 + nulls;
            states.absent += reading.absent.len() as u64;
            states.other += others;
            Ok(())
        })
    }

    /// The profile of what was read: of `columns`, as `sample` chose rows from them.
    pub fn finish(self, columns: SchemaRef, sample: SampleSize) -> Result<Profile> {
        ensure!(self.rows > 0, "the source has no rows. Check its location and its preprocessors");
        let mut fields = Vec::with_capacity(self.leaves.len());
        for ((mut states, learner), leaf) in self.leaves.into_iter().zip(&self.schema.leaves) {
            states.padded = self.lists[leaf.branch].padded();
            fields.push(MeasuredLeaf {
                address: leaf.address.clone(),
                kind: leaf.kind.clone(),
                options: leaf.options.clone(),
                branch: leaf.branch,
                states,
                learned: learner.finish()?,
            });
        }
        Ok(Profile { rows: self.rows, samples: vec![sample], columns, fields, lists: self.lists })
    }
}

/// Arrow columns as text, the hexadecimal of their IPC message, as a model file has always held them.
mod columns {
    use super::*;
    use serde::de::Error as _;
    use serde::ser::Error as _;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(columns: &SchemaRef, serializer: S) -> Result<S::Ok, S::Error> {
        let mut bytes = Vec::new();
        let written =
            arrow::ipc::writer::StreamWriter::try_new(&mut bytes, columns).and_then(|mut writer| writer.finish());
        written.map_err(S::Error::custom)?;
        hex::serialize(bytes, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<SchemaRef, D::Error> {
        let bytes: Vec<u8> = hex::deserialize(deserializer)?;
        let reader = arrow::ipc::reader::StreamReader::try_new(&bytes[..], None).map_err(D::Error::custom)?;
        Ok(Arc::new(Columns::new(reader.schema().fields().clone())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::frame::tests::{order, parse};
    use crate::tensors::state::balance;

    #[test]
    fn rarer_classes_weigh_more() {
        let weights = balance(&[900, 100]);
        assert!((weights[1] / weights[0] - 3.0).abs() < 1e-12);
        assert!((0.9 * weights[0] + 0.1 * weights[1] - 1.0).abs() < 1e-12);
    }

    /// A profile of rows, one batch to each.
    fn profile(batches: &[&str]) -> Profile {
        let (schema, fields) = order();
        let schema = Arc::new(schema);
        let types =
            schema.leaves.iter().map(|leaf| leaftypes::find(&leaf.kind, &leaf.address)).collect::<Result<_>>().unwrap();
        let mut profiler = Profiler::new(schema.clone(), types).unwrap();
        let mut columns = None;
        for rows in batches {
            let batch = parse(fields.clone(), rows);
            columns = Some(batch.schema());
            profiler.observe(&Frame::new(&schema, &batch, true).unwrap()).unwrap();
        }
        profiler.finish(columns.unwrap(), SampleSize::All).unwrap()
    }

    const FIRST: &str = r#"{"age": 1, "orders": [{"amount": 1}, {"amount": null, "items": [{"price": 1}]}]}"#;
    const SECOND: &str = r#"{"age": null}
                            {"age": 3, "orders": [{"amount": 2, "items": [{"price": 2}, {"price": 3}, {"price": 4}]}, null]}"#;

    #[test]
    fn a_profile_counts_states_lists_records_and_tokens() {
        let profile = profile(&[FIRST, r#"{"age": null}"#]);
        assert_eq!(profile.rows, 2);
        let records: Vec<u64> = profile.lists.iter().map(|lists| lists.records).collect();
        assert_eq!(records, [2, 2, 1]);
        let states = |at: usize| profile.fields[at].states.counts();
        assert_eq!(states(0), [1, 1, 0, 0, 0]);
        // Two orders hold room for two each, and the second row holds none: two positions padded. The two
        // orders' items have room for four and hold one.
        assert_eq!((states(1), states(2)), ([1, 1, 2, 0, 0], [1, 0, 3, 0, 0]));
        assert_eq!(profile.fields[1].states.truths(), [1, 1, 0, 0, 0]);
        // The second order holds its amount and two summary tokens of its items.
        let tokens: Vec<usize> = profile.lists.iter().map(|lists| lists.tokens).collect();
        assert_eq!(tokens, [3, 4, 1]);
        let orders = &profile.lists[1];
        assert_eq!((orders.lists, orders.longest, orders.over, orders.lengths.count()), (2, 2, 0, 2));
        assert_eq!((profile.fields[2].branch, profile.fields[2].address.as_str()), (2, "/orders/items/price"));
    }

    #[test]
    fn a_profile_counts_lists_before_they_are_cut() {
        let profile = profile(&[SECOND]);
        // The order list of the second row holds a null record, and its three items are cut to two.
        let (orders, items) = (&profile.lists[1], &profile.lists[2]);
        assert_eq!((orders.lists, orders.records, orders.longest, orders.over), (2, 1, 2, 0));
        assert_eq!((items.lists, items.records, items.longest, items.over), (1, 2, 3, 1));
        assert_eq!(orders.lengths.quantile(&[0.0, 1.0]), [Some(0.0), Some(2.0)]);
    }

    #[test]
    fn profiles_of_parts_merge_into_the_profile_of_the_whole() {
        let whole = profile(&[FIRST, SECOND]);
        let (mut forward, mut backward) = (profile(&[FIRST]), profile(&[SECOND]));
        forward.merge(&profile(&[SECOND])).unwrap();
        backward.merge(&profile(&[FIRST])).unwrap();
        for merged in [&forward, &backward] {
            assert_eq!(merged.rows, whole.rows);
            for (own, theirs) in merged.fields.iter().zip(&whole.fields) {
                assert_eq!(own.states, theirs.states, "{}", own.address);
            }
            for (own, theirs) in merged.lists.iter().zip(&whole.lists) {
                let counts =
                    |lists: &MeasuredLists| (lists.lists, lists.records, lists.longest, lists.over, lists.tokens);
                assert_eq!(counts(own), counts(theirs), "{}", own.address);
            }
        }
        assert_eq!(forward.samples, [SampleSize::All]);
    }

    #[test]
    fn a_profile_does_not_drift_from_itself_and_says_what_moved() {
        let reference = profile(&[FIRST, SECOND]);
        let same = reference.drift(&reference).unwrap();
        assert!(same.iter().all(|drifted| drifted.score == 0.0), "{same:?}");
        let parts: Vec<(&str, &str)> =
            same.iter().map(|drifted| (drifted.address.as_str(), drifted.part.as_str())).collect();
        assert!(parts.contains(&("/age", "states")) && parts.contains(&("/orders/items", "lengths")), "{parts:?}");
        // Every age missing, in forty rows against sixty: the states moved as far as they can, well beyond
        // what sampling makes of so few rows.
        let many = |rows: &str, times: usize| vec![rows; times].join("\n");
        let (reference, missing) = (many(&format!("{FIRST}\n{SECOND}"), 20), many(r#"{"age": null}"#, 40));
        let drifted = profile(&[&missing]).drift(&profile(&[&reference])).unwrap();
        let age = drifted.iter().find(|drifted| drifted.address == "/age" && drifted.part == "states").unwrap();
        assert!(age.score > 0.6 && (age.measures["null"] - 2.0 / 3.0).abs() < 1e-12, "{age:?}");
    }
}
