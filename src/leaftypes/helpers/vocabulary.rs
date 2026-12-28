//! Labels learned from the data, by a profile and while training.
//!
//! A model's profile admits the labels of the data it measures, in the order the data first holds them, so that
//! training starts with them. Each training batch then admits the labels it holds that the vocabulary still lacks, in
//! the order the batch first holds them. A label found again as another type, such as `1.0` for `1`, keeps the value it
//! was first admitted as.
//!
//! The vectors labels read as are the model's, not each field's: a [`Lexicon`] holds each distinct label of every field
//! that reads the table once, with its row there, so that a city is one vector wherever it turns up. A field keeps what
//! is its own: which labels it admitted, in which order, and how often it read each ([`Vocabulary`]). A label's place
//! in that order is where a prediction of the field names it, and its row is where the table holds it. Room doubles
//! from one until the labels fit, for a field's outputs and for the table alike, and both grow with it.
//!
//! A training batch is encoded against its own labels ([`Seen`]), by any thread and in any order. The
//! thread that trains then admits them, batch after batch, and turns places among a batch's labels
//! into rows, or into places among the field's. Outside training, labels are looked up as the vocabulary stands, and
//! none is admitted.

use anyhow::{Result, ensure};
use arrow::array::{Array, ArrayRef};
use indexmap::IndexSet;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::{Arc, OnceLock};

use super::digest::Digest;
use super::drift::{self, Drift};
use super::labels::{self, Declared, Label, distinct};
use crate::leaftypes::{Column, FieldBuilder, Fingerprint, Init, Size, Skipped, TableLayer};

/// Room a vocabulary starts with.
pub const START: usize = 1;

/// Times a label must have been read, by the profile and by training, for it not to be warned about.
pub const ENOUGH: u64 = 10;

/// The bias of a label nobody has predicted yet: a probability of about 2e-9, so that a label admitted later changes no
/// prediction until it is learned.
pub const SILENT: f32 = -20.0;

/// The name of the table that every Category and Set of a model reads its labels in, wherever the field is: a
/// vector for each distinct label.
pub(crate) const TABLE: &str = "label";

/// Ask for [`TABLE`].
pub(crate) fn table(builder: &mut FieldBuilder) -> TableLayer {
    builder.layers.shared(TABLE, Size::Room, builder.width, Init::Normal(1.0))
}

/// Room for `required` labels, grown from `initial`: the smallest `initial · 2^k` that holds them. `initial` is at
/// least one.
pub fn capacity(initial: usize, required: usize) -> usize {
    initial * required.div_ceil(initial).next_power_of_two()
}

/// The labels one batch of a field holds: each distinct one in the order it first appears, and how many values hold it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Seen {
    pub(crate) labels: IndexSet<Label>,
    /// Values holding each label.
    pub counts: Vec<u64>,
}

impl Seen {
    /// The labels of an array, and the place of each value among them: −1 for one that holds none, such as NaN.
    pub(crate) fn read(values: &ArrayRef) -> Result<(Self, Vec<i64>)> {
        let (labels, places) = distinct(values)?;
        let mut counts = vec![0; labels.len()];
        for &place in places.iter().filter(|&&place| place >= 0) {
            counts[place as usize] += 1;
        }
        Ok((Self { labels, counts }, places))
    }

    /// Labels held.
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    /// Why a label is a mistake in a field that declares others.
    pub(crate) fn undeclared(&self, place: usize) -> String {
        format!("holds the undeclared value {}. Declare it in values", self.labels[place])
    }

    /// Each label at its own place, as a training batch numbers them before they are admitted.
    pub fn places(&self) -> Vec<i64> {
        (0..self.labels.len() as i64).collect()
    }
}

/// The labels of a table that fields of a model share: each distinct one once, in the order of the
/// table's rows.
///
/// A model has one for each shared table that grows, which `Layers::shared` with [`Size::Room`] asks for. The core
/// has every field that reads the table join it. Labels are only ever appended, so a row stays its label's whatever
/// becomes of the fields that admitted it, and a field added later finds what the model has learned.
#[derive(Debug, Default)]
pub struct Lexicon(RwLock<IndexSet<Label>>);

impl Lexicon {
    /// A table's labels in the order of its rows, as [`labels`](Self::labels) gives them.
    pub(crate) fn new(labels: Vec<Label>) -> Self {
        Self(RwLock::new(labels.into_iter().collect()))
    }

    /// Labels held.
    pub fn len(&self) -> usize {
        self.0.read().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Rows the table has.
    pub fn capacity(&self) -> usize {
        capacity(START, self.len())
    }

    /// Every label, in the order of the table's rows.
    pub(crate) fn labels(&self) -> Vec<Label> {
        self.0.read().iter().cloned().collect()
    }

    /// The row of a label. One the table lacks takes the next.
    fn admit(&self, label: &Label) -> i64 {
        self.0.write().insert_full(label.clone()).0 as i64
    }
}

/// The labels one field has admitted, in order, and how often the profile and training read each.
///
/// Encoding threads read it while the thread that trains admits, so it sits behind a lock. Labels are
/// only ever appended.
#[derive(Debug)]
pub struct Vocabulary {
    /// The labels of the table the field shares, once it has joined them.
    shared: OnceLock<Arc<Lexicon>>,
    state: RwLock<VocabularyState>,
}

#[derive(Debug)]
struct VocabularyState {
    learned: Learned,
    /// The row each label has in the table the field shares. Empty until it joins one.
    rows: Vec<i64>,
}

impl VocabularyState {
    /// The place of a label, read `count` times more. A new one takes the next place, and a row of the table the field
    /// shares.
    fn admit(&mut self, label: &Label, count: u64, shared: Option<&Arc<Lexicon>>) -> i64 {
        let (size, place) = (self.learned.labels.len(), self.learned.add(label.clone(), count, 0));
        if place == size {
            self.rows.extend(shared.map(|shared| shared.admit(label)));
        }
        place as i64
    }
}

/// Labels of one field read fewer than [`ENOUGH`] times.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sparse {
    /// How many labels.
    pub few: usize,
    /// Labels admitted.
    pub size: usize,
    /// The fewest observations of any label.
    pub least: u64,
}

impl Vocabulary {
    /// The vocabulary that a field has learned so far.
    pub fn new(mut learned: Learned) -> Result<Self> {
        let (labels, counts) = (learned.labels.len(), learned.counts.len());
        ensure!(labels == counts, "{labels} different labels came with {counts} counts");
        ensure!(learned.capacity >= 1, "capacity must be a positive whole number");
        learned.capacity = capacity(learned.capacity, labels);
        let state = RwLock::new(VocabularyState { learned, rows: Vec::new() });
        Ok(Self { shared: OnceLock::new(), state })
    }

    /// The labels a field declares, which it never adds to.
    pub(crate) fn declared(labels: Declared) -> Self {
        let (column, capacity) = (Some(labels.array().data_type().to_string()), labels.len());
        let learned = Learned { counts: vec![0; capacity], labels: labels.0, capacity, column, ..Learned::default() };
        Self { shared: OnceLock::new(), state: RwLock::new(VocabularyState { learned, rows: Vec::new() }) }
    }

    /// Read a table that other fields read too, whose labels these are: every label the field has admitted, and
    /// each it admits from now on, takes a row there unless it has one. The core does this once, for a field whose
    /// layers ask for such a table, before anything is read.
    pub(crate) fn join(&self, lexicon: &Arc<Lexicon>) {
        let mut state = self.state.write();
        if self.shared.set(lexicon.clone()).is_ok() {
            state.rows = state.learned.labels.iter().map(|label| lexicon.admit(label)).collect();
        }
    }

    /// The labels of the table the field shares, if it shares one.
    pub(crate) fn shared(&self) -> Option<&Arc<Lexicon>> {
        self.shared.get()
    }

    /// What the field has learned by now, as its profile holds it.
    pub fn learned(&self) -> Learned {
        self.state.read().learned.clone()
    }

    /// Labels admitted.
    pub fn len(&self) -> usize {
        self.state.read().learned.labels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Places the field has room for: the outputs of its head, and the rows of a table of its own.
    pub fn capacity(&self) -> usize {
        self.state.read().learned.capacity
    }

    /// How often each label was read: once for each value that held it in the data the model profiled,
    /// and again in every training batch.
    pub fn counts(&self) -> Vec<u64> {
        self.state.read().learned.counts.clone()
    }

    /// The labels in order, as a prediction writes them: in the type of the column they came from. Labels of
    /// several types are written in one that holds them all, or named as text where there is none.
    pub fn array(&self) -> ArrayRef {
        let Learned { labels, column, .. } = &self.state.read().learned;
        labels::array(labels, column.as_deref().and_then(|column| column.parse().ok()).as_ref())
    }

    /// The labels, as statistics write them.
    pub fn labels(&self) -> Vec<Value> {
        self.state.read().learned.labels.iter().map(|label| json!(label)).collect()
    }

    /// The place of each label a batch holds among those the field admitted, or −1 for one it never did.
    pub fn find(&self, seen: &Seen) -> Vec<i64> {
        let labels = &self.state.read().learned.labels;
        seen.labels.iter().map(|label| labels.get_index_of(label).map_or(-1, |place| place as i64)).collect()
    }

    /// The row of each label a batch holds in the table the field reads, or −1 for one the field never admitted. That
    /// one is unknown to the field even where another that shares the table has admitted it, since equal labels are
    /// not always the same thing.
    pub fn known(&self, seen: &Seen) -> Vec<i64> {
        self.rows(&self.find(seen))
    }

    /// The row of the field's table that each place stands for: in a table fields share, the row of the label
    /// there, and in one of the field's own, the place itself. −1 stays −1.
    pub fn rows(&self, places: &[i64]) -> Vec<i64> {
        let state = self.state.read();
        let row = |&place: &i64| match usize::try_from(place) {
            Ok(at) if self.shared.get().is_some() => state.rows[at],
            _ => place,
        };
        places.iter().map(row).collect()
    }

    /// Admit the labels a training batch holds, count them, and give the place of each. New labels take the next places
    /// in the order the batch holds them, and the room doubles until they fit.
    pub fn admit(&self, seen: &Seen) -> Vec<i64> {
        let mut state = self.state.write();
        let labels = seen.labels.iter().zip(&seen.counts);
        labels.map(|(label, &count)| state.admit(label, count, self.shared.get())).collect()
    }

    /// Admit one label, uncounted, unless it was admitted before, and give its place. The room grows if it must.
    pub(crate) fn insert(&self, label: &Label) -> i64 {
        self.state.write().admit(label, 0, self.shared.get())
    }

    /// The labels read fewer than [`ENOUGH`] times, if any, to warn of.
    pub fn sparse(&self) -> Option<Sparse> {
        let counts = self.counts();
        let few = counts.iter().filter(|&&count| count < ENOUGH).count();
        let least = counts.iter().copied().min()?;
        (few > 0).then_some(Sparse { few, size: counts.len(), least })
    }
}

/// What a profile learned of a field with a vocabulary. Its fingerprint is `profiled` and `members`: training leaves
/// both as the profile counted.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Learned {
    /// Every label, in the order the data first held it.
    labels: IndexSet<Label>,
    /// How often the profile and training read each label.
    counts: Vec<u64>,
    /// How often the profile alone read each.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    profiled: Vec<u64>,
    /// Places the field has room for.
    capacity: usize,
    /// The type of a column of numbers or booleans.
    #[serde(skip_serializing_if = "Option::is_none")]
    column: Option<String>,
    /// For a field of members, how many each cell held.
    #[serde(skip_serializing_if = "Option::is_none")]
    members: Option<Digest>,
}

impl Default for Learned {
    fn default() -> Self {
        Self {
            labels: IndexSet::new(),
            counts: Vec::new(),
            profiled: Vec::new(),
            capacity: START,
            column: None,
            members: None,
        }
    }
}

impl Learned {
    /// Count a label `count` times more, `profiled` of them read by the profile, and give its place. A new one takes the
    /// next, and the room doubles until it fits.
    fn add(&mut self, label: Label, count: u64, profiled: u64) -> usize {
        let (place, _) = self.labels.insert_full(label);
        self.counts.resize(self.labels.len(), 0);
        self.profiled.resize(self.labels.len(), 0);
        self.counts[place] += count;
        self.profiled[place] += profiled;
        self.capacity = capacity(self.capacity, self.labels.len());
        place
    }

    /// Admit and count every label that an array holds, and give the place of each value's among them, or −1 where it
    /// holds none.
    fn admit(&mut self, values: &ArrayRef) -> Result<Vec<i64>> {
        let (seen, places) = Seen::read(values)?;
        for (label, count) in seen.labels.into_iter().zip(seen.counts) {
            self.add(label, count, count);
        }
        self.column = labels::column(values.data_type()).map(|column| column.to_string());
        Ok(places)
    }

    /// Admit and count the labels of a column of them. NaN, which is no label, counts as `other`.
    pub(crate) fn count(&mut self, column: &Column) -> Result<Skipped> {
        let places = self.admit(&column.sources[0])?;
        let others = places.into_iter().filter(|&place| place < 0).count() as u64;
        Ok(Skipped { others, ..Skipped::default() })
    }

    /// Admit and count the members of `len` cells, and how many each holds, given the cell of every member.
    pub(crate) fn count_members(&mut self, members: &ArrayRef, cells: &[u32], len: usize) -> Result<()> {
        let mut held = vec![0.0; len];
        for (&cell, _) in cells.iter().zip(self.admit(members)?).filter(|(_, place)| *place >= 0) {
            held[cell as usize] += 1.0;
        }
        self.members.get_or_insert_default().update(&held);
        Ok(())
    }

    /// For a field of members: the logit of the share of the cells that held each label when the profile read them, for
    /// every place there is room for. A label it never read counts as held by half a cell.
    pub(crate) fn odds(&self) -> Vec<f32> {
        let cells = self.members.as_ref().map_or(0, Digest::count) as f64;
        let held = (0..self.capacity).map(|place| self.profiled.get(place).copied().unwrap_or(0) as f64);
        held.map(|held| ((held + 0.5) / ((cells - held).max(0.0) + 0.5)).ln() as f32).collect()
    }

    /// How often the profile read each of some labels.
    fn read(&self, labels: &IndexSet<&Label>) -> Vec<u64> {
        let count = |label: &&Label| self.profiled.get(self.labels.get_index_of(*label)?).copied();
        labels.iter().map(|label| count(label).unwrap_or(0)).collect()
    }
}

impl Fingerprint for Learned {
    /// The labels of the other follow, those it shares adding up, as if one pass had read both.
    fn merge(&mut self, other: Self) {
        self.capacity = self.capacity.max(other.capacity);
        let profiled = other.profiled.into_iter().chain(std::iter::repeat(0));
        for ((label, count), profiled) in other.labels.into_iter().zip(other.counts).zip(profiled) {
            self.add(label, count, profiled);
        }
        // Labels of two types of column say for themselves what holds them all.
        self.column = self.column.take().filter(|column| other.column.as_ref() == Some(column));
        if let Some(members) = other.members {
            self.members.get_or_insert_default().merge(&members);
        }
    }

    /// How far the labels moved, as the profiles counted them, or for a field of members, how many each cell held,
    /// whichever is more. Beside the measures of [`drift::counts`] come those of labels that one side read and the
    /// other did not ([`missing`]).
    fn drift(&self, current: &Self) -> Option<Drift> {
        let labels: IndexSet<&Label> = self.labels.iter().chain(&current.labels).collect();
        let (before, after) = (self.read(&labels), current.read(&labels));
        let mut found = missing(drift::counts(&before, &after)?, &before, &after);
        let members = self.members.as_ref().zip(current.members.as_ref());
        if let Some(members) = members.and_then(|(own, theirs)| drift::numbers(own, theirs)) {
            found.score = found.score.max(members.score);
            found = found.with("members", members.score);
        }
        Some(found)
    }
}

/// `found`, the drift of the counts of the same labels in a reference and in current data, with the measures of the
/// labels that one of them read and the other did not:
/// - `vanished_mass`, the share of the reference's count on labels the current data never read, as `unseen` is that of
///   the current count on labels the reference never read;
/// - `missed_from_current` and `missed_from_reference`, how surprising it is that a side read none of the labels it
///   lacks ([`surprise`]).
///
/// It serves both the labels of a field and the states of a field, each state counted as a label is.
///
/// Each side counted something, as `found` exists.
pub(crate) fn missing(found: Drift, reference: &[u64], current: &[u64]) -> Drift {
    let total = |counts: &[u64]| counts.iter().sum::<u64>() as f64;
    let (before, after) = (total(reference), total(current));
    let lost = reference.iter().zip(current).filter(|&(_, &theirs)| theirs == 0).map(|(&own, _)| own as f64);
    // From +0.0, as an empty `sum` of floats is −0.0.
    let lost = lost.fold(0.0, |sum, own| sum + own);
    found
        .with("vanished_mass", lost / before)
        .with("missed_from_current", surprise(reference, current, after))
        .with("missed_from_reference", surprise(current, reference, before))
}

/// How surprising it is that `lacking`, a side of `rows` values, read none of the labels that `having` counted and it did
/// not, in powers of ten. The most common such label, counted `c` times, holds a share of at least
/// `lower = max(0, c − 2√c) / total` of `having`, and `rows` values all miss a share that large with a chance of
/// `(1 − lower)^rows`. The surprise is that chance as a negative power of ten, less the power of ten of how many labels
/// `having` counted, any of which could have gone missing: `max(0, −rows · log10(1 − lower) − log10(labels))`. It is 0
/// when no label is missing, or when one so rare could go missing by chance.
fn surprise(having: &[u64], lacking: &[u64], rows: f64) -> f64 {
    let total = having.iter().sum::<u64>() as f64;
    let labels = having.iter().filter(|&&count| count > 0).count() as f64;
    let missing = having.iter().zip(lacking).filter(|&(&count, &other)| count > 0 && other == 0);
    let least = |count: f64| (count - 2.0 * count.sqrt()).max(0.0);
    let lower = missing.map(|(&count, _)| least(count as f64)).fold(0.0, f64::max) / total;
    (-rows * (-lower).ln_1p() / std::f64::consts::LN_10 - labels.log10()).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, Float64Array, Int64Array, StringArray};
    use arrow::datatypes::DataType;
    use serde_json::json;
    use std::sync::Arc;

    /// The vocabulary of a field that learned this.
    fn vocabulary(learned: Value) -> Result<Vocabulary> {
        Vocabulary::new(serde_json::from_value(learned)?)
    }

    #[test]
    fn room_doubles_from_where_it_is_until_the_labels_fit() {
        let cases = [(1, 0, 1), (1, 1, 1), (1, 2, 2), (1, 3, 4), (1, 4, 4), (1, 5, 8), (1, 1000, 1024)];
        let more = [(2, 3, 4), (4, 3, 4), (8, 9, 16), (3, 4, 6), (3, 7, 12), (3, 13, 24), (6, 0, 6)];
        for (initial, required, room) in cases.into_iter().chain(more) {
            assert_eq!(capacity(initial, required), room, "capacity({initial}, {required})");
        }
    }

    #[test]
    fn labels_are_admitted_in_the_order_each_batch_first_holds_them() {
        let vocabulary = vocabulary(json!({})).unwrap();
        assert_eq!((vocabulary.len(), vocabulary.capacity()), (0, START));
        let batches: [ArrayRef; 3] = [
            Arc::new(StringArray::from(vec!["b", "b", "a"])),
            Arc::new(StringArray::from(vec!["c", "d", "a"])),
            Arc::new(StringArray::from(vec!["e", "f", "g"])),
        ];
        let mut rooms = Vec::new();
        for values in &batches {
            let (seen, _) = Seen::read(values).unwrap();
            vocabulary.admit(&seen);
            rooms.push(vocabulary.capacity());
        }
        assert_eq!(vocabulary.labels(), ["b", "a", "c", "d", "e", "f", "g"]);
        assert_eq!(rooms, [2, 4, 8]);
        assert_eq!(vocabulary.counts(), [2, 2, 1, 1, 1, 1, 1]);
    }

    #[test]
    fn a_label_is_found_as_python_finds_it_and_keeps_its_first_type() {
        let vocabulary = vocabulary(json!({})).unwrap();
        let integers: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 1]));
        let (seen, places) = Seen::read(&integers).unwrap();
        assert_eq!((vocabulary.admit(&seen), places), (vec![0, 1], vec![0, 1, 0]));
        let floats: ArrayRef = Arc::new(Float64Array::from(vec![f64::NAN, 3.0, 2.0, -0.0, 0.0]));
        let (seen, places) = Seen::read(&floats).unwrap();
        assert_eq!(places, [-1, 0, 1, 2, 2], "NaN is no label, and there is one zero");
        assert_eq!(vocabulary.find(&seen), [-1, 1, -1], "looking up admits nothing");
        assert_eq!(vocabulary.admit(&seen), [2, 1, 3]);
        let labels = vec![json!(1), json!(2), json!(3.0), json!(0.0)];
        assert_eq!(vocabulary.labels(), labels);
        assert_eq!(vocabulary.counts(), [2, 2, 1, 2]);
        assert_eq!(*vocabulary.array().data_type(), DataType::Float64, "which holds each of them");

        let loaded = self::vocabulary(json!(vocabulary.learned())).unwrap();
        assert_eq!(
            (loaded.labels(), loaded.counts(), loaded.capacity()),
            (vocabulary.labels(), vocabulary.counts(), 4)
        );
    }

    #[test]
    fn labels_pinned_one_at_a_time_are_admitted_uncounted() {
        let vocabulary = vocabulary(json!({"labels": ["a", "b"], "counts": [3, 1], "capacity": 2})).unwrap();
        let label = |value: Value| Label::read(&value).unwrap();
        let labels = [json!("b"), json!("c"), json!(1), json!(1.0)].map(label);
        let places: Vec<i64> = labels.iter().map(|label| vocabulary.insert(label)).collect();
        assert_eq!((places, vocabulary.capacity()), (vec![1, 2, 3, 3], 4), "'c' and 1 are new, and 1.0 is 1");
        assert_eq!(vocabulary.counts(), [3, 1, 0, 0], "a label pinned is not counted");
        assert_eq!(vocabulary.labels(), [json!("a"), "b".into(), "c".into(), 1.into()]);
        vocabulary.insert(&label(json!({"bytes": "7a"})));
        assert_eq!((vocabulary.len(), vocabulary.capacity()), (5, 8));
    }

    #[test]
    fn fields_that_share_a_table_keep_their_own_order_and_counts() {
        let lexicon = Arc::new(Lexicon::default());
        let field = |labels: Value| {
            let counts = vec![1; labels.as_array().unwrap().len()];
            let vocabulary = vocabulary(json!({"labels": labels, "counts": counts})).unwrap();
            assert_eq!(vocabulary.rows(&[1, -1, 0]), [1, -1, 0], "a table of its own has a row for each place");
            vocabulary.join(&lexicon);
            vocabulary
        };
        let (home, away) = (field(json!(["Rome", "Oslo"])), field(json!(["Oslo", "Bonn"])));
        assert_eq!((home.rows(&[0, 1]), away.rows(&[0, 1, -1])), (vec![0, 1], vec![1, 2, -1]), "Oslo has one row");
        assert_eq!((lexicon.len(), lexicon.capacity()), (3, 4));
        // A label one field admits is still unknown to the other, and takes the row it has when that admits it.
        let batch: ArrayRef = Arc::new(StringArray::from(vec!["Kyiv", "Rome", "Kyiv"]));
        let (seen, _) = Seen::read(&batch).unwrap();
        assert_eq!(home.admit(&seen), [2, 0]);
        assert_eq!(away.find(&seen), [-1, -1]);
        assert_eq!(away.admit(&seen), [2, 3]);
        assert_eq!((home.rows(&[2, 0]), away.rows(&[2, 3])), (vec![3, 0], vec![3, 0]));
        assert_eq!((home.counts(), away.counts()), (vec![2, 1, 2], vec![1, 1, 2, 1]));
        assert_eq!((home.capacity(), away.capacity(), lexicon.capacity()), (4, 4, 4));
        assert_eq!(home.labels(), ["Rome", "Oslo", "Kyiv"]);
        assert_eq!(away.labels(), ["Oslo", "Bonn", "Kyiv", "Rome"]);
        // The table's labels in order give every label the row it had, as a saved model does.
        let again = Lexicon::new(lexicon.labels());
        assert_eq!(["Bonn", "Kyiv", "Lima"].map(|label| again.admit(&Label::Text(label.into()))), [2, 3, 4]);
    }

    #[test]
    fn labels_seen_too_little_are_reported_with_the_fewest_observations() {
        let vocabulary = vocabulary(json!({})).unwrap();
        assert_eq!(vocabulary.sparse(), None, "an empty vocabulary warns of nothing");
        let rare: Vec<&str> = std::iter::repeat_n("rare", 9).chain(std::iter::repeat_n("warm", 10)).collect();
        let values: ArrayRef = Arc::new(StringArray::from(rare));
        vocabulary.admit(&Seen::read(&values).unwrap().0);
        assert_eq!(vocabulary.sparse(), Some(Sparse { few: 1, size: 2, least: 9 }));
        let one: ArrayRef = Arc::new(StringArray::from(vec!["rare"]));
        vocabulary.admit(&Seen::read(&one).unwrap().0);
        assert_eq!(vocabulary.sparse(), None);
    }

    #[test]
    fn a_vocabulary_that_contradicts_itself_is_refused() {
        let read = |learned| vocabulary(learned).unwrap_err().to_string();
        assert!(read(json!({"labels": ["a"], "counts": []})).contains("1 different labels came with 0 counts"));
        assert!(read(json!({"labels": [1, 1.0], "counts": [1, 1]})).contains("1 different labels came with 2 counts"));
        assert!(read(json!({"labels": [], "counts": [], "capacity": 0})).contains("capacity"));
    }

    /// What a profile learns of a field that read each label so many times, label after label.
    fn profiled(counts: &[(&str, usize)]) -> Learned {
        let cells: Vec<&str> = counts.iter().flat_map(|&(label, count)| std::iter::repeat_n(label, count)).collect();
        let values: ArrayRef = Arc::new(StringArray::from(cells));
        let mut learned = Learned::default();
        learned.count(&Column::new("/kind", &[values])).unwrap();
        learned
    }

    /// How far the labels of `current` moved from those of `reference`.
    fn drifted(reference: &[(&str, usize)], current: &[(&str, usize)]) -> Drift {
        profiled(reference).drift(&profiled(current)).unwrap()
    }

    /// Check a drift's score and some of its measures, each to a millionth.
    fn measures(drift: &Drift, score: f64, expected: &[(&str, f64)]) {
        assert!((drift.score - score).abs() < 1e-6, "score: expected {score}, got {}", drift.score);
        for &(name, value) in expected {
            let found = drift.measures.get(name).copied();
            assert!(found.is_some_and(|found| (found - value).abs() < 1e-6), "{name}: expected {value}, got {found:?}");
        }
    }

    /// The measures of labels missing from one side or the other.
    const MISSING: [&str; 3] = ["vanished_mass", "missed_from_current", "missed_from_reference"];

    #[test]
    fn labels_that_keep_their_places_measure_nothing_missing() {
        let found = drifted(&[("a", 2), ("b", 2)], &[("a", 3), ("b", 1)]);
        let nothing = MISSING.map(|name| (name, 0.0));
        measures(&found, 0.0, &[("js", 0.220896), ("noise", 0.831830), ("unseen", 0.0)]);
        measures(&found, 0.0, &nothing);
    }

    #[test]
    fn labels_that_do_not_move_measure_nothing() {
        let found = drifted(&[("a", 4)], &[("a", 4)]);
        measures(&found, 0.0, &[("js", 0.0), ("unseen", 0.0)]);
        measures(&found, 0.0, &MISSING.map(|name| (name, 0.0)));
    }

    #[test]
    fn labels_on_one_side_alone_count_the_share_they_held_there() {
        let found = drifted(&[("a", 3), ("b", 1)], &[("a", 2), ("c", 2)]);
        measures(&found, 0.0, &[("js", 0.627021), ("noise", 0.957218), ("unseen", 0.5), ("vanished_mass", 0.25)]);
        // One b and two c are as few as chance leaves out.
        measures(&found, 0.0, &[("missed_from_current", 0.0), ("missed_from_reference", 0.0)]);
    }

    #[test]
    fn a_new_label_too_common_for_chance_is_a_surprise() {
        let found = drifted(&[("a", 100)], &[("a", 50), ("z", 50)]);
        let new = [("js", 0.557923), ("noise", 0.166366), ("unseen", 0.5), ("vanished_mass", 0.0)];
        measures(&found, 0.532542, &new);
        let missed = [("missed_from_current", 0.0), ("missed_from_reference", 18.98462842987537)];
        measures(&found, 0.532542, &missed);
    }

    #[test]
    fn a_label_gone_that_was_too_common_for_chance_is_a_surprise() {
        let found = drifted(&[("a", 9960), ("b", 40)], &[("a", 10_000)]);
        measures(&found, 0.041547, &[("js", 0.044754), ("unseen", 0.0), ("vanished_mass", 0.004)]);
        let missed = [("missed_from_current", 11.593584167207657), ("missed_from_reference", 0.0)];
        measures(&found, 0.041547, &missed);
    }

    #[test]
    fn a_label_gone_that_was_too_rare_to_count_is_no_surprise() {
        let found = drifted(&[("a", 9996), ("b", 4)], &[("a", 10_000)]);
        let missed = [("missed_from_current", 0.0), ("vanished_mass", 0.0004)];
        assert!(MISSING.iter().all(|name| found.measures.contains_key(*name)), "{found:?}");
        for &(name, value) in &missed {
            assert!((found.measures[name] - value).abs() < 1e-6, "{name}: expected {value}, got {found:?}");
        }
    }

    #[test]
    fn profiles_of_halves_merge_into_the_label_measures_of_the_whole() {
        let reference = profiled(&[("a", 60), ("b", 30), ("d", 10)]);
        let (first, second) = ([("a", 30), ("b", 10)], [("c", 20), ("a", 10), ("b", 5)]);
        let whole = profiled(&[("a", 30), ("b", 10), ("c", 20), ("a", 10), ("b", 5)]);
        let missing = |drift: Drift| MISSING.map(|name| drift.measures[name]);
        let (wholly, back) = (missing(reference.drift(&whole).unwrap()), missing(whole.drift(&reference).unwrap()));
        assert!(wholly.iter().chain(&back).filter(|&&value| value > 0.0).count() >= 4, "{wholly:?} {back:?}");
        for (one, other) in [(&first[..], &second[..]), (&second[..], &first[..])] {
            let mut merged = profiled(one);
            merged.merge(profiled(other));
            let (forth, again) =
                (missing(reference.drift(&merged).unwrap()), missing(merged.drift(&reference).unwrap()));
            for (merged, whole) in forth.iter().zip(&wholly).chain(again.iter().zip(&back)) {
                assert!((merged - whole).abs() < 1e-12, "merged {forth:?} {again:?}, whole {wholly:?} {back:?}");
            }
        }
    }

    #[test]
    fn of_the_labels_gone_the_most_common_alone_decides_the_surprise() {
        // b leaves at least 50 − 2√50 of 5,080, more than c's 30 − 2√30, and the two are not added up.
        let found = drifted(&[("a", 5000), ("b", 50), ("c", 30)], &[("a", 5080)]);
        let expected = [
            ("vanished_mass", 0.015748031496062992),
            ("missed_from_current", 15.150972999391564),
            ("missed_from_reference", 0.0),
        ];
        for (name, value) in expected {
            assert!((found.measures[name] - value).abs() < 1e-6, "{name}: expected {value}, got {found:?}");
        }
    }

    #[test]
    fn a_side_that_counted_nothing_has_no_drift() {
        let read = profiled(&[("a", 4)]);
        // Labels that training alone counted are none the profile read.
        let trained: Learned = serde_json::from_value(json!({"labels": ["a"], "counts": [3]})).unwrap();
        for nothing in [Learned::default(), trained] {
            assert!(read.drift(&nothing).is_none() && nothing.drift(&read).is_none());
            assert!(nothing.drift(&nothing).is_none());
        }
    }

    #[test]
    fn where_nothing_vanished_the_vanished_mass_is_a_positive_zero() {
        for found in [drifted(&[("a", 2), ("b", 2)], &[("a", 3), ("b", 1)]), drifted(&[("a", 4)], &[("a", 4)])] {
            let vanished = found.measures["vanished_mass"];
            assert!(vanished == 0.0 && vanished.is_sign_positive(), "vanished_mass is {vanished:?}");
        }
    }
}
