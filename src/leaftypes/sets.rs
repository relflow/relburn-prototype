//! Sets: any number of labels per value, in no order, learned from the data.
//!
//! A set reads as the mean of its known members' vectors, plus one learned vector when any member is unknown. The
//! vectors are in the model's table of labels, which every field with labels reads. A profile admits the members of the
//! data it measures, and training those it still lacks ([`Vocabulary`]). Members are found as Python's `==` finds them,
//! so `1.0` is the member `1`. A prediction gives each admitted label with the probability that it is a member.

use anyhow::Result;
use arrow::array::{Array, ArrayRef};
use arrow::datatypes::{DataType as Arrow, Field as ArrowField};
use burn::tensor::{Tensor, activation};
use hashbrown::HashSet;
use rand::{Rng, RngCore};
use serde::Deserialize;
use std::sync::Arc;

use super::contract::{self, FieldBuilder, Head, Kind};
use super::helpers::classes::{item, listed};
use super::helpers::labels::labelled;
use super::helpers::vocabulary::{self, Learned};
use super::{
    Cells, Column, Encoded, Floats, Init, LinearLayer, OnHost, Rows, Seen, Size, Skipped, Sums, TableLayer,
    VectorLayer, Vocabulary, Written,
};
use crate::nn::ops;
use crate::settings::{JsonSchema, Validate};

/// Labels in no order.
pub struct Set;

/// Any number of labels, in no order, such as tags. Predicts ``members``: each label learned, with
/// the probability that it is one.
///
/// A column holds lists of booleans, integers, floats, text or bytes, or one of them per value.
/// Labels are learned when the model profiles its data, and while training for those the profile did
/// not read, in the order they come. A member is found as Python's ``==`` finds it, so ``1.0`` is the
/// label ``1``. A member never learned reads as unknown. What is learned of a label is one for every
/// Category and Set of the model that holds it.
/// Nulls and NaN in a list are no members, and an empty list is a value.
#[derive(Clone, Deserialize, JsonSchema, Validate)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    /// Share of known members read as unknown while training, to learn what an unknown one means.
    #[garde(range(min = 0.0, max = 1.0))]
    unknown: f64,
    /// Predict only the labels at least this likely. ``None`` predicts every label.
    #[garde(range(min = 0.0, max = 1.0))]
    threshold: Option<f64>,
}

impl Default for Settings {
    fn default() -> Self {
        Self { unknown: 0.01, threshold: None }
    }
}

impl Kind for Set {
    type Settings = Settings;
    type Learned = Learned;
    type Field = Field;

    const WANTS: &'static str = "lists of booleans, integers, floats, text or bytes, or one of them";

    fn accepts(column: &Arrow) -> bool {
        match column {
            Arrow::List(item) | Arrow::LargeList(item) | Arrow::FixedSizeList(item, _) => labelled(item.data_type()),
            column => labelled(column),
        }
    }

    fn arrow(_: &Settings) -> Arrow {
        Arrow::List(Arc::new(ArrowField::new_list_field(Arrow::Utf8, true)))
    }

    /// Every member the profile reads is admitted and counted.
    fn learn(_: &Settings, learned: &mut Learned, column: &Column) -> Result<Skipped> {
        let (values, cells) = members(column)?;
        learned.count_members(&values, &cells, column.cells())?;
        Ok(Skipped::default())
    }

    fn bind(settings: Settings, learned: Learned, builder: &mut FieldBuilder) -> Result<Field> {
        let width = builder.width;
        let label = vocabulary::table(builder);
        let unavailable = builder.layers.vector("unavailable", width, Init::Constant(0.0));
        // An output for every place the vocabulary has room for. It starts at nothing, and adds to how often a label
        // is a member.
        let nothing = || Init::Constant(0.0);
        let logits = builder.head.layers.linear_with("members", width, Size::Room, nothing(), Some(nothing()));
        let odds = learned.odds();
        let vocabulary = Vocabulary::new(learned)?;
        let labels = vocabulary.array();
        let list = Arrow::List(Arc::new(item(labels.data_type())));
        builder.head.output = vec![ArrowField::new("members", list, false)].into();
        Ok(Field { settings, vocabulary, labels, label, unavailable, logits, odds })
    }
}

/// Every member of a column's sets, and the cell of each.
fn members(column: &Column) -> Result<(ArrayRef, Vec<u32>)> {
    let kind = match column.kind(0) {
        Arrow::List(item) | Arrow::LargeList(item) | Arrow::FixedSizeList(item, _) => item.data_type(),
        kind => kind,
    };
    let sets = column.lists(0, kind)?;
    let cells = (0..).zip(sets.offsets().lengths()).flat_map(|(cell, size)| std::iter::repeat_n(cell, size)).collect();
    Ok((sets.values().clone(), cells))
}

crate::tensors! {
    /// What each set reads as.
    pub struct Input {
        /// The rows of its known members in the model's table, or while training their places among the batch's own
        /// labels, until the field has admitted those.
        label: Rows,
        /// How many known members it has, or 1 for none.
        count: Floats,
        /// 1 for a set with an unknown member.
        unknown: Floats,
    }

    /// What each set holds.
    pub struct Truth {
        /// The places of its known members among the labels the field admitted, or while training among the batch's
        /// own, until the field has admitted those.
        members: Rows,
        /// How many members no label stands for.
        unknown: Floats,
    }
}

/// A set field, ready to read and to predict, with the labels it admitted.
pub struct Field {
    settings: Settings,
    vocabulary: Vocabulary,
    /// The labels it held when it was bound, as predictions write them. A network that has
    /// admitted more is bound again before it predicts.
    labels: ArrayRef,
    /// The model's table of labels.
    label: TableLayer,
    /// What a cell with an unknown member adds.
    unavailable: VectorLayer,
    logits: LinearLayer,
    /// How often each label is a member, as a logit. Predictions start from it: a label's own output would take
    /// thousands of steps to get there.
    odds: Vec<f32>,
}

/// The members of one cell.
struct CellMembers {
    /// The numbers of those known, in order and once each.
    known: Vec<i64>,
    /// How many are unknown.
    unknown: usize,
}

impl Field {
    /// Each cell's members, by what `number` has for each label, or while training by the label's place among the
    /// batch's own, so that all are known. NaN is no member.
    fn read(&self, column: &Column, number: impl Fn(&Seen) -> Vec<i64>) -> Result<Encoded<Vec<CellMembers>>> {
        let (values, cells) = members(column)?;
        let (seen, places) = Seen::read(&values)?;
        let numbers = if column.learn { seen.places() } else { number(&seen) };
        let mut found = vec![(Vec::new(), HashSet::new()); column.cells()];
        for (&place, cell) in places.iter().zip(cells).filter(|(place, _)| **place >= 0) {
            let (known, unknown) = &mut found[cell as usize];
            match numbers[place as usize] {
                -1 => _ = unknown.insert(place),
                number => known.push(number),
            }
        }
        let cell = |(mut known, unknown): (Vec<i64>, HashSet<i64>)| {
            known.sort_unstable();
            known.dedup();
            CellMembers { known, unknown: unknown.len() }
        };
        let read = Encoded::new(found.into_iter().map(cell).collect());
        Ok(Encoded { labels: column.learn.then_some(seen), ..read })
    }

    /// The known members of each cell, side by side.
    fn known(&self, cells: &[CellMembers]) -> Rows {
        let (mut members, mut bounds) = (Vec::new(), vec![0]);
        for CellMembers { known, .. } in cells {
            members.extend(known);
            bounds.push(members.len() as u32);
        }
        Rows::many(&self.label, members, bounds)
    }
}

impl contract::Field for Field {
    type Input = Input;

    fn encode(&self, column: &Column, noise: Option<&mut dyn RngCore>) -> Result<Encoded<Input<OnHost>>> {
        let mut read = self.read(column, |seen| self.vocabulary.known(seen))?;
        let share = self.settings.unknown as f32;
        if let Some(noise) = noise.filter(|_| share > 0.0) {
            // Hide some known members, which then count as unknown.
            for CellMembers { known, unknown } in &mut read.content {
                let before = known.len();
                known.retain(|_| noise.random::<f32>() >= share);
                *unknown += before - known.len();
            }
        }
        Ok(read.map(|cells| Input {
            label: self.known(&cells),
            count: Floats::one(cells.iter().map(|cell| cell.known.len().max(1) as f32).collect()),
            unknown: Floats::one(cells.iter().map(|cell| f32::from(u8::from(cell.unknown > 0))).collect()),
        }))
    }

    /// The mean of the known members' vectors, plus the vector of unknown members if any is unknown.
    fn embed(&self, cells: &Cells, Input { label, count, unknown }: Input) -> Result<Tensor<2>> {
        let mean = cells.look(&self.label, &label)? / count;
        Ok(mean + unknown * cells.vector(&self.unavailable)?)
    }

    fn vocabulary(&self) -> Option<&Vocabulary> {
        Some(&self.vocabulary)
    }
}

impl Head for Field {
    type Truth = Truth;

    /// Only a pass over held-out data has unknown members, which it counts.
    fn truth(&self, column: &Column) -> Result<Encoded<Truth<OnHost>>> {
        let read = self.read(column, |seen| self.vocabulary.find(seen))?;
        Ok(read.map(|cells| Truth {
            members: self.known(&cells),
            unknown: Floats::one(cells.iter().map(|cell| cell.unknown as f32).collect()),
        }))
    }

    fn decode(&self, cells: &Cells, pooled: Tensor<2>) -> Result<Tensor<2>> {
        Ok(cells.linear(&self.logits, pooled)? + ops::floats(self.odds.clone(), self.odds.len(), cells.device()))
    }

    /// Binary cross-entropy over every label admitted, member or not, which leaves the room to spare
    /// out.
    fn loss(&self, Truth { members, .. }: Truth, logits: Tensor<2>) -> Tensor<1> {
        let size = self.vocabulary.len();
        let [count, _] = logits.dims();
        if size == 0 || count == 0 {
            return logits.sum() * 0.0;
        }
        let marks = members.marks(size, &logits.device());
        let logits = logits.slice([0..count, 0..size]);
        (activation::softplus(logits.clone(), 1.0) - logits * marks).mean()
    }

    /// Members known, unknown and predicted, those both known and predicted, labels wrongly said to be members or
    /// not, cells without an unknown member, and cells predicted exactly. A label is predicted at even odds or
    /// better, whatever `threshold` says of what is written.
    fn tally(&self, Truth { members, unknown }: Truth, logits: Tensor<2>) -> Option<Tensor<1>> {
        let ([count, _], size) = (logits.dims(), self.vocabulary.len().max(1));
        let marks = members.marks(size, &logits.device());
        let said = logits.slice([0..count, 0..size]).greater_equal_elem(0.0).float();
        let wrong = (said.clone() - marks.clone()).abs().sum_dim(1);
        let none = |count: Tensor<2>| count.equal_elem(0.0).float().sum();
        let both = (said.clone() * marks.clone()).sum();
        let (complete, exact) = (none(unknown.clone()), none(wrong.clone() + unknown.clone()));
        Some(Tensor::cat(vec![marks.sum(), unknown.sum(), said.sum(), both, wrong.sum(), complete, exact], 0))
    }

    /// Members the model knows and names, over labels and over whole sets. Those `all`
    /// count the members no label stands for as missed.
    fn metrics(&self, sums: &Sums) -> Vec<(String, f64)> {
        let [known, unknown, said, both, wrong, complete, exact] = std::array::from_fn(|at| sums.at(at));
        let (sets, size) = (sums.cells, self.vocabulary.len() as f64);
        let bits = sets * size;
        let found = [
            ("targets.known", known),
            ("targets.unavailable", unknown),
            ("coverage.content", known / (known + unknown)),
            ("sets.valued", sets),
            ("sets.complete", complete),
            ("coverage.set", complete / sets),
            ("accuracy.content", (bits - wrong) / bits),
            ("accuracy.set", exact / sets),
            ("precision.content", both / said),
            ("recall.content", both / known),
            ("recall.all", both / (known + unknown)),
            ("f1.content", 2.0 * both / (said + known)),
            ("f1.all", 2.0 * both / (said + known + unknown)),
            ("loss.content", sums.loss / sets),
            ("vocabulary.size", size),
        ];
        found.map(|(name, value)| (name.into(), value)).into()
    }

    /// Each label with the probability that it is a member, or those at least `threshold` likely.
    fn write(&self, logits: Floats, _: &Written) -> Result<Vec<ArrayRef>> {
        let (size, width) = (self.labels.len(), self.vocabulary.capacity());
        let (mut labels, mut chances, mut lengths) = (Vec::new(), Vec::new(), Vec::new());
        for row in logits.values.chunks_exact(width) {
            let before = labels.len();
            for (label, &logit) in row[..size].iter().enumerate() {
                let chance = 1.0 / (1.0 + (-logit).exp());
                if self.settings.threshold.is_none_or(|threshold| chance >= threshold as f32) {
                    labels.push(label as u32);
                    chances.push(chance);
                }
            }
            lengths.push(labels.len() - before);
        }
        Ok(vec![listed(&self.labels, labels, chances, lengths)?])
    }
}

#[cfg(test)]
mod tests {
    use super::contract::Field as _;
    use super::*;
    use crate::leaftypes::helpers::digest::Digest;
    use crate::leaftypes::members::moved;
    use arrow::array::{AsArray, ListBuilder, StringBuilder};
    use arrow::datatypes::Int64Type;
    use serde_json::{Value, json};

    fn tags(cells: &[Option<&[Option<&str>]>]) -> ArrayRef {
        let mut builder = ListBuilder::new(StringBuilder::new());
        for cell in cells {
            match cell {
                Some(members) => {
                    members.iter().for_each(|member| builder.values().append_option(*member));
                    builder.append(true);
                }
                None => builder.append(false),
            }
        }
        Arc::new(builder.finish())
    }

    fn field(options: Value, learned: Value) -> Field {
        let settings = crate::settings::parse::<Settings>(options.as_object().unwrap()).unwrap();
        Set::bind(settings, serde_json::from_value(learned).unwrap(), &mut FieldBuilder::new(4)).unwrap()
    }

    /// The numbers of each cell's members.
    fn bags(rows: &Rows) -> Vec<&[i64]> {
        rows.bounds.as_ref().unwrap().runs().map(|run| &rows.rows[run]).collect()
    }

    #[test]
    fn members_are_found_once_each_and_unknown_ones_are_counted() {
        let field = field(json!({}), json!({"labels": ["b", "a", "c"], "counts": [2, 1, 1]}));
        let served = tags(&[Some(&[Some("c"), Some("a"), Some("z"), Some("z")]), Some(&[None]), Some(&[Some("y")])]);
        let sources = [served];
        let column = Column::new("/tags", &sources);
        let input = field.encode(&column, None).unwrap().content;
        assert_eq!(bags(&input.label), [&[1, 2][..], &[], &[]]);
        assert_eq!((input.count.values, input.unknown.values), (vec![2.0, 1.0, 1.0], vec![1.0, 0.0, 1.0]));
        assert_eq!(field.truth(&column).unwrap().content.unknown.values, [1.0, 0.0, 1.0], "a repeated one is one");
    }

    #[test]
    fn a_profile_admits_every_member_it_reads_in_order_and_counts_it() {
        let served = tags(&[Some(&[Some("b"), Some("c"), Some("b")]), Some(&[Some("a"), Some("c")])]);
        let mut learned = Learned::default();
        Set::learn(&Settings::default(), &mut learned, &Column::new("/tags", &[served])).unwrap();
        let mut learned = json!(learned);
        let members = learned.as_object_mut().unwrap().remove("members").unwrap();
        let counted = json!({"labels": ["b", "c", "a"], "counts": [2, 2, 1], "capacity": 4, "profiled": [2, 2, 1]});
        assert_eq!(learned, counted, "every member counts, repeated or not");
        // The first row holds three members and the second two.
        let members: Digest = serde_json::from_value(members).unwrap();
        assert_eq!(members.quantile(&[0.0, 1.0]), [Some(2.0), Some(3.0)]);
    }

    #[test]
    fn answers_start_from_how_often_the_profile_read_a_label() {
        let served = tags(&[Some(&[Some("a"), Some("b")]), Some(&[Some("a")]), Some(&[Some("a")]), Some(&[Some("a")])]);
        let mut learned = Learned::default();
        Set::learn(&Settings::default(), &mut learned, &Column::new("/tags", &[served])).unwrap();
        // Four cells and a half hold a, and one and a half hold b, of five.
        let chances: Vec<f32> = learned.odds().into_iter().map(|odds| 1.0 / (1.0 + (-odds).exp())).collect();
        assert!((chances[0] - 0.9).abs() < 1e-6 && (chances[1] - 0.3).abs() < 1e-6, "{chances:?}");
    }

    #[test]
    fn a_training_batch_numbers_its_members_once_they_are_admitted() {
        let field = field(json!({}), json!({"labels": ["c"], "counts": [1]}));
        let served = tags(&[Some(&[Some("b"), Some("c"), Some("b")]), Some(&[Some("a"), Some("c")])]);
        let sources = [served];
        let column = Column { learn: true, ..Column::new("/tags", &sources) };
        let mut encoded = field.encode(&column, None).unwrap();
        assert_eq!(bags(&encoded.content.label), [&[0, 1], &[1, 2]]);
        let seen = encoded.labels.take().unwrap();
        assert_eq!(seen.counts, [2, 2, 1], "every member counts, repeated or not");
        let numbers = field.vocabulary().unwrap().admit(&seen);
        assert_eq!(numbers, [1, 0, 2]);

        // Once they are, a batch that does not train finds them by the field's own numbers: c, b and a.
        let truth = field.truth(&Column { learn: false, ..column }).unwrap().content;
        assert_eq!(bags(&truth.members), [&[0, 1], &[0, 2]]);
        let marks = moved::<Truth>(truth).members.marks(4, &burn::tensor::Device::flex());
        assert_eq!(crate::nn::read::values(marks).unwrap(), [1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn every_label_is_written_unless_a_threshold_leaves_it_out() {
        for (options, want) in [(json!({}), vec![2, 2]), (json!({"threshold": 0.5}), vec![2, 1])] {
            let field = field(options, json!({"labels": [3, 1], "counts": [2, 1]}));
            let answer = Floats { width: 2, values: vec![0.0, 2.0, -3.0, 5.0] };
            let columns = Head::write(&field, answer, &Written { cells: 2, ..Written::default() }).unwrap();
            let lists = columns[0].as_list::<i32>();
            assert_eq!((0..2).map(|cell| lists.value_length(cell) as usize).collect::<Vec<_>>(), want);
            let first = lists.value(0).as_struct().column(0).as_primitive::<Int64Type>().value(0);
            assert_eq!(first, 3, "labels in the order they were first seen");
        }
    }
}
