//! Categories: one learned vector per label, and a probability for each.
//!
//! A profile admits the labels of the data it measures, and training those it still lacks, in the order they are first
//! seen ([`Vocabulary`]). Labels are found as Python's `==` finds them. A label's vector is in the model's table of
//! labels, which every field with labels reads. A label never admitted keeps its state embedding alone, and is never
//! predicted.

use anyhow::Result;
use arrow::array::ArrayRef;
use arrow::datatypes::DataType as Arrow;
use burn::tensor::Tensor;
use rand::RngCore;
use serde::Deserialize;

use super::contract::{self, FieldBuilder, Head, Kind};
use super::helpers::classes::{self, fields, likeliest};
use super::helpers::labels::labelled;
use super::helpers::vocabulary::{self, Learned, SILENT};
use super::{
    Cell, Cells, Classes, Column, Encoded, Floats, Init, LinearLayer, OnHost, Rows, Seen, Size, Skipped, Sums,
    TableLayer, Vocabulary, Written,
};
use crate::settings::{JsonSchema, Validate, below_one};

/// Labels of any type, learned from the data.
pub struct Category;

/// Labels learned from the data: booleans, integers, floats, text or bytes. Predicts a ``value``,
/// of the type its column has, and its ``probability``.
///
/// Labels are learned when the model profiles its data, and while training for those the profile
/// did not read, in the order they come. A label is found as Python's ``==`` finds it, so ``1.0`` is
/// the label ``1``; one never learned reads as unknown. NaN reads as ``other``. What is learned of a
/// label is one for every Category and Set of the model that holds it.
#[derive(Clone, Deserialize, JsonSchema, Validate)]
#[serde(default, deny_unknown_fields)]
#[garde(allow_unvalidated)]
pub struct Settings {
    /// Share of known labels read as unknown while training, to learn what an unknown one means.
    #[garde(range(min = 0.0), custom(below_one))]
    pub(super) unknown: f64,
    /// Also predict this many of the likeliest labels, as ``top``.
    pub(super) top: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self { unknown: 0.01, top: 0 }
    }
}

impl Kind for Category {
    type Settings = Settings;
    type Learned = Learned;
    type Field = Field;

    const WANTS: &'static str = "booleans, integers, floats, text or bytes";

    fn accepts(column: &Arrow) -> bool {
        labelled(column)
    }

    fn arrow(_: &Settings) -> Arrow {
        Arrow::Utf8
    }

    /// Every label the profile reads is admitted and counted. NaN, which is no label, is counted as
    /// `other`.
    fn learn(_: &Settings, learned: &mut Learned, column: &Column) -> Result<Skipped> {
        learned.count(column)
    }

    fn bind(settings: Settings, learned: Learned, builder: &mut FieldBuilder) -> Result<Field> {
        let label = vocabulary::table(builder);
        // An output for every place the vocabulary has room for. Each starts silent, so that a label
        // admitted later changes no prediction until it is learned.
        let (width, silent) = (builder.width, Some(Init::Constant(SILENT)));
        let logits = builder.head.layers.linear_with("label", width, Size::Room, Init::Constant(0.0), silent);
        let vocabulary = Vocabulary::new(learned)?;
        Ok(Field::new(vocabulary, false, settings, label, logits, builder))
    }
}

crate::tensors! {
    /// The row of each label in the model's table of them. While training it is the label's place among the batch's
    /// own, until the field has admitted those.
    pub struct Input { label: Rows }

    /// The place of each label among those the field admitted, or while training among the batch's own.
    pub struct Truth { label: Classes }
}

/// A category field, ready to read and to predict, with the labels it admitted, or an enum field, with those it
/// declares.
pub struct Field {
    settings: Settings,
    vocabulary: Vocabulary,
    /// Whether the labels are declared, so that none is admitted and any other value is a mistake.
    declared: bool,
    /// The labels it held when it was bound, as predictions write them. A network that has admitted more is bound
    /// again before it predicts.
    labels: ArrayRef,
    /// The model's table of labels.
    label: TableLayer,
    logits: LinearLayer,
}

impl Field {
    pub(super) fn new(
        vocabulary: Vocabulary,
        declared: bool,
        settings: Settings,
        label: TableLayer,
        logits: LinearLayer,
        builder: &mut FieldBuilder,
    ) -> Self {
        let labels = vocabulary.array();
        builder.head.output = fields(labels.data_type(), settings.top);
        Self { settings, vocabulary, declared, labels, label, logits }
    }

    /// What `number` has for each value's label, or while training a field that admits labels, the label's place among
    /// the batch's own. NaN reads as `other`.
    fn read(&self, column: &Column, number: impl Fn(&Seen) -> Vec<i64>) -> Result<Encoded<Vec<i64>>> {
        let (seen, places) = Seen::read(&column.sources[0])?;
        let learn = column.learn && !self.declared;
        let rows = if learn { seen.places() } else { number(&seen) };
        let cell = |&place: &i64| match usize::try_from(place) {
            Err(_) if self.declared => Cell::Mistake("holds NaN, which is no label".into()),
            Err(_) => Cell::Other,
            Ok(at) if rows[at] >= 0 => Cell::Known(rows[at]),
            Ok(at) if self.declared => Cell::Mistake(seen.undeclared(at)),
            Ok(_) => Cell::Unknown,
        };
        let read = Encoded::sort(places.iter().map(cell));
        Ok(Encoded { labels: learn.then_some(seen), ..read })
    }

    /// The logits of the labels admitted, which leaves the room to spare out.
    fn admitted(&self, logits: Tensor<2>) -> Tensor<2> {
        let [count, _] = logits.dims();
        logits.slice([0..count, 0..self.vocabulary.len().max(1)])
    }
}

impl contract::Field for Field {
    type Input = Input;

    /// An unknown label keeps its state embedding alone: there is a value, but nobody knows which.
    fn encode(&self, column: &Column, noise: Option<&mut dyn RngCore>) -> Result<Encoded<Input<OnHost>>> {
        let rows = self.read(column, |seen| self.vocabulary.known(seen))?.hide(self.settings.unknown, noise);
        Ok(rows.map(|rows| Input { label: Rows::one(&self.label, rows) }))
    }

    fn embed(&self, cells: &Cells, Input { label }: Input) -> Result<Tensor<2>> {
        cells.look(&self.label, &label)
    }

    fn vocabulary(&self) -> Option<&Vocabulary> {
        (!self.declared).then_some(&self.vocabulary)
    }
}

impl Head for Field {
    type Truth = Truth;

    fn truth(&self, column: &Column) -> Result<Encoded<Truth<OnHost>>> {
        Ok(self.read(column, |seen| self.vocabulary.find(seen))?.map(|places| Truth { label: Classes(places) }))
    }

    fn decode(&self, cells: &Cells, pooled: Tensor<2>) -> Result<Tensor<2>> {
        cells.linear(&self.logits, pooled)
    }

    /// Cross-entropy over the labels admitted.
    fn loss(&self, Truth { label }: Truth, answer: Tensor<2>) -> Tensor<1> {
        classes::cross_entropy(self.admitted(answer), label)
    }

    fn tally(&self, Truth { label }: Truth, answer: Tensor<2>) -> Option<Tensor<1>> {
        Some(classes::tally(self.admitted(answer), label, self.settings.top))
    }

    fn metrics(&self, sums: &Sums) -> Vec<(String, f64)> {
        let mut found = classes::metrics(sums, self.settings.top);
        found.push(("vocabulary.size".into(), self.vocabulary.len() as f64));
        found
    }

    fn write(&self, logits: Floats, written: &Written) -> Result<Vec<ArrayRef>> {
        likeliest(&self.labels, &logits.values, self.vocabulary.capacity(), written.cells, self.settings.top)
    }
}

#[cfg(test)]
mod tests {
    use super::contract::Field as _;
    use super::*;
    use crate::leaftypes::{Lexicon, helpers::labels::Label};
    use arrow::array::{Array, AsArray, Float64Array, StringArray};
    use serde_json::{Value, json};
    use std::sync::Arc;

    fn field(options: Value, learned: Value) -> Field {
        let settings = crate::settings::parse::<Settings>(options.as_object().unwrap()).unwrap();
        Category::bind(settings, serde_json::from_value(learned).unwrap(), &mut FieldBuilder::new(8)).unwrap()
    }

    /// The covered cells of what a field encoded, and their rows.
    fn rows(encoded: &Encoded<Input<OnHost>>) -> (Option<&[u32]>, &[i64]) {
        (encoded.cells.as_deref(), &encoded.content.label.rows)
    }

    fn answered(field: &Field, logits: Vec<f32>, cells: usize) -> Vec<ArrayRef> {
        let width = logits.len() / cells;
        let answer = Floats { width, values: logits };
        Head::write(field, answer, &Written { cells, ..Written::default() }).unwrap()
    }

    #[test]
    fn a_training_batch_reads_its_own_labels_until_they_are_admitted() {
        let field = field(json!({}), json!({"labels": ["a"], "counts": [3]}));
        // Another field of the model has read "z" and "c".
        let vocabulary = field.vocabulary().unwrap();
        vocabulary.join(&Arc::new(Lexicon::new(["z", "c"].map(|label| Label::Text(label.into())).to_vec())));
        let array: ArrayRef = Arc::new(StringArray::from(vec!["b", "a", "b", "c"]));
        let sources = [array];
        let column = |learn| Column { learn, ..Column::new("/c", &sources) };
        let looked = field.encode(&column(false), None).unwrap();
        assert_eq!(rows(&looked), (Some([1].as_slice()), [2].as_slice()), "c is unknown here");
        assert!(looked.labels.is_none(), "outside training nothing is admitted");

        let mut encoded = field.encode(&column(true), None).unwrap();
        assert_eq!(rows(&encoded), (None, [0, 1, 0, 2].as_slice()));
        let seen = encoded.labels.take().unwrap();
        let admitted = vocabulary.admit(&seen);
        assert_eq!(admitted, [1, 0, 2], "b and c follow a, which was there");
        assert_eq!(vocabulary.rows(&admitted), [3, 2, 1], "the table has b after z, c and a");
        assert_eq!(
            (vocabulary.labels(), vocabulary.counts(), vocabulary.capacity()),
            (vec![Value::from("a"), Value::from("b"), Value::from("c")], vec![4, 2, 1], 4)
        );
        assert_eq!(vocabulary.shared().unwrap().capacity(), 4, "of a, b, c and z");

        // As a target, the truths of a batch that does not train are places among the field's own labels.
        assert_eq!(field.truth(&column(true)).unwrap().content.label.0, [0, 1, 0, 2]);
        assert_eq!(field.truth(&column(false)).unwrap().content.label.0, [1, 0, 1, 2]);
    }

    #[test]
    fn nan_reads_as_other_and_a_number_is_found_as_python_finds_it() {
        let field = field(json!({}), json!({"labels": [2, true], "counts": [1, 1]}));
        let array: ArrayRef = Arc::new(Float64Array::from(vec![1.0, f64::NAN, 2.0, 5.0]));
        let encoded = field.encode(&Column::new("/c", &[array]), None).unwrap();
        assert_eq!(encoded.others, [1]);
        assert_eq!(rows(&encoded), (Some([0, 2].as_slice()), [1, 0].as_slice()));
    }

    #[test]
    fn the_likeliest_labels_are_written_in_order() {
        let field = field(json!({"top": 2}), json!({"labels": ["b", "a", "c"], "counts": [3, 2, 1], "capacity": 4}));
        // A fourth output per cell is room to spare, which names no label.
        let columns = answered(&field, vec![0.0, 2.0, 1.0, 9.0, 5.0, 0.0, 0.0, 9.0], 2);
        assert_eq!(columns[0].as_string::<i32>().iter().flatten().collect::<Vec<_>>(), vec!["a", "b"]);
        let top = columns[2].as_list::<i32>().value(0);
        let names = top.as_struct().column(0).as_string::<i32>();
        assert_eq!((names.value(0), names.value(1), top.len()), ("a", "c", 2));
        let chances = columns[1].as_primitive::<arrow::datatypes::Float32Type>();
        assert!((chances.value(1) - 0.98670).abs() < 1e-3);
    }

    #[test]
    fn a_profile_admits_every_label_it_reads_in_order_and_counts_it() {
        let learn = |array: ArrayRef| {
            let mut learned = Learned::default();
            let skipped = Category::learn(&Settings::default(), &mut learned, &Column::new("/c", &[array])).unwrap();
            (json!(learned), skipped.others)
        };
        let (learned, others) = learn(Arc::new(StringArray::from(vec!["b", "a", "b", "c"])));
        let counted = json!({"labels": ["b", "a", "c"], "counts": [2, 1, 1], "profiled": [2, 1, 1], "capacity": 4});
        assert_eq!((learned, others), (counted, 0));

        let (learned, others) = learn(Arc::new(Float64Array::from(vec![2.0, f64::NAN, 1.0, 2.0])));
        let counted =
            json!({"labels": [2.0, 1.0], "counts": [2, 1], "profiled": [2, 1], "capacity": 2, "column": "Float64"});
        assert_eq!((learned, others), (counted, 1), "NaN is no label");
    }

    #[test]
    fn a_field_without_labels_still_writes_one_entry_per_record() {
        let columns = answered(&field(json!({"top": 2}), json!({})), vec![0.0; 3], 3);
        assert_eq!(columns.iter().map(|column| column.len()).collect::<Vec<_>>(), vec![3, 3, 3]);
        assert_eq!((columns[0].null_count(), columns[2].as_list::<i32>().value_length(2)), (3, 0));
    }
}
