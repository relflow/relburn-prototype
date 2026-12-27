//! Groups: labels read through a few groups learned while training, so that labels too many or too
//! rare to learn one by one share what is learned of their group.
//!
//! Every label learned leans to each group, and reads as the vector of the group it leans to most; while training, its
//! leanings learn through the softmax beneath that choice. They are one number for each group, in a table of the field's
//! own, and all it keeps of a label: a Category's label has a vector as wide as the model, so a Group takes far fewer
//! parameters where there are very many labels. A profile admits the labels of the data it measures, and training those
//! it still lacks ([`Vocabulary`]). Labels are found as Python's `==` finds them, as a set finds its members. One never
//! admitted reads through leanings of its own.

use anyhow::{Result, ensure};
use arrow::datatypes::DataType as Arrow;
use burn::tensor::{Tensor, activation};
use rand::{Rng, RngCore};
use serde::Deserialize;
use serde_json::Value;

use super::contract::{self, FieldBuilder, Head, Kind};
use super::helpers::classes::{best, softmax};
use super::helpers::labels::labelled;
use super::helpers::vocabulary::Learned;
use super::{
    Cell, Cells, Column, Encoded, Floats, Init, LinearLayer, NoTensors, OnHost, Rows, Seen, Size, Skipped, TableLayer,
    VectorLayer, Vocabulary,
};
use crate::settings::{JsonSchema, Options, Validate, parse};

/// Labels, by the group each leans to.
pub struct Group;

/// The table of how each label leans.
pub(crate) const TABLE: &str = "group";

/// Labels read through a few groups learned while training, so that labels too many or too rare to
/// learn one by one share what is learned of their group.
///
/// Name how many groups there are, ``rf.Group(8)``. A column holds booleans, integers, floats, text or
/// bytes. Labels are learned when the model profiles its data, and while training for those the
/// profile did not read, in the order they come. Every label learned leans to each group, and reads as
/// the group it leans to most. A label is found as Python's ``==`` finds it, so
/// ``1.0`` is the label ``1``; one never learned reads as unknown. NaN reads as ``other``.
///
/// A label takes one parameter for each group, where a Category's takes as many as the model is wide: use a
/// Group where there are very many labels. A group cannot be predicted.
#[derive(Clone, Deserialize, JsonSchema, Validate)]
#[serde(deny_unknown_fields)]
#[garde(allow_unvalidated)]
#[schemars(extend("positional" = "groups"))]
pub struct Settings {
    /// How many groups there are: at least 2.
    #[garde(range(min = 2))]
    groups: usize,
    /// Share of known labels read as unknown while training, to learn what an unknown one means.
    #[serde(default = "unknown")]
    #[garde(range(min = 0.0, max = 1.0))]
    unknown: f64,
}

fn unknown() -> f64 {
    0.01
}

impl Kind for Group {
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
        let (groups, width) = (settings.groups, builder.width);
        Ok(Field {
            settings,
            vocabulary: Vocabulary::new(learned)?,
            leanings: builder.layers.table(TABLE, Size::Room, groups),
            unknown: builder.layers.vector("unknown", groups, Init::Normal(1.0)),
            content: builder.layers.project("content", groups, width),
        })
    }
}

crate::tensors! {
    /// What the leanings of each label are read from.
    pub struct Input {
        /// The label's row in the table, or while training its place among the batch's own labels, until the field has
        /// admitted those. An unknown label's is 0, which it does not read.
        label: Rows,
        /// 1 for a label that is unknown: never admitted, or hidden.
        unknown: Floats,
    }
}

/// A group field, ready to read, with the labels it admitted.
pub struct Field {
    settings: Settings,
    vocabulary: Vocabulary,
    /// Each label's leaning to every group.
    leanings: TableLayer,
    /// The leanings of every unknown label.
    unknown: VectorLayer,
    /// Each group's vector.
    content: LinearLayer,
}

impl contract::Field for Field {
    type Input = Input;

    /// NaN reads as `other`.
    fn encode(&self, column: &Column, mut noise: Option<&mut dyn RngCore>) -> Result<Encoded<Input<OnHost>>> {
        let (seen, places) = Seen::read(&column.sources[0])?;
        let rows = if column.learn { seen.places() } else { self.vocabulary.known(&seen) };
        let share = self.settings.unknown as f32;
        let mut hidden = || share > 0.0 && noise.as_mut().is_some_and(|noise| noise.random::<f32>() < share);
        // Each cell's row, or `None` where its label is unknown.
        let cell = |&place: &i64| match usize::try_from(place) {
            Ok(place) => Cell::Known((rows[place] >= 0 && !hidden()).then_some(rows[place])),
            Err(_) => Cell::Other,
        };
        let input = Encoded::sort(places.iter().map(cell)).map(|labels| Input {
            label: Rows::one(&self.leanings, labels.iter().map(|row| row.unwrap_or(0)).collect()),
            unknown: Floats::one(labels.iter().map(|row| f32::from(u8::from(row.is_none()))).collect()),
        });
        Ok(Encoded { labels: column.learn.then_some(seen), ..input })
    }

    /// The vector of the group each label leans to most. Its value is that group's alone, while its
    /// gradient is the softmax's, so that leanings learn.
    fn embed(&self, cells: &Cells, Input { label, unknown }: Input) -> Result<Tensor<2>> {
        // An unknown label reads the unknown leanings in place of its row's.
        let looked = cells.look(&self.leanings, &label)?;
        let leanings = looked.clone() + (cells.vector(&self.unknown)? - looked) * unknown;
        let [count, groups] = leanings.dims();
        let chosen = leanings.clone().argmax(1).reshape([count]).one_hot::<2>(groups).float();
        let soft = activation::softmax(leanings, 1);
        cells.linear(&self.content, chosen + (soft.clone() - soft.detach()))
    }

    fn vocabulary(&self) -> Option<&Vocabulary> {
        Some(&self.vocabulary)
    }
}

impl Head for Field {
    const PREDICTS: bool = false;

    type Truth = NoTensors;
}

/// What a group field learned: each label, the group it leans to most, and its leaning to every group.
#[derive(Debug, Default, PartialEq)]
pub struct Assignments {
    /// The labels learned, in the order they were learned, as statistics write them.
    pub labels: Vec<Value>,
    /// The group each label leans to most, numbered from 0.
    pub groups: Vec<usize>,
    /// Each label's leaning to every group: the softmax of its leanings.
    pub probabilities: Vec<Vec<f32>>,
}

/// The assignments of a group field: the softmax of each learned label's leanings, and the likeliest group, the first
/// of a tie. `labels` are those the field learned, and `leanings` a row of `groups` for each.
pub fn assignments(labels: Vec<Value>, leanings: &[f32], groups: usize) -> Result<Assignments> {
    ensure!(groups > 0 && leanings.len() == labels.len() * groups, "there are not {groups} leanings for every label");
    let probabilities: Vec<Vec<f32>> = leanings.chunks_exact(groups).map(softmax).collect();
    let groups = probabilities.iter().map(|row| best(row, 1).next().unwrap_or_default()).collect();
    Ok(Assignments { labels, groups, probabilities })
}

/// How labels spread over groups, from each label's leanings: how far the smallest
/// share of labels that lean most to one group is below the largest, the largest, and the shares' standard deviation.
pub(crate) fn spread(rows: Tensor<2>) -> [(&'static str, Tensor<1>); 3] {
    let [labels, groups] = rows.dims();
    let shares = rows.argmax(1).reshape([labels]).one_hot::<2>(groups).float().mean_dim(0);
    let (most, least) = (shares.clone().max(), shares.clone().min());
    // They add up to 1, so their mean is one over how many there are.
    let apart = shares - 1.0 / groups as f32;
    [
        ("vocabulary.imbalance", least / most.clone() * -1.0 + 1.0),
        ("vocabulary.majority_class", most),
        ("vocabulary.standard_deviation", (apart.clone() * apart).mean().sqrt()),
    ]
}

/// How many groups a group field with these options has.
pub(crate) fn groups(options: &Options) -> Result<usize> {
    Ok(parse::<Settings>(options)?.groups)
}

/// The leanings of a label once pinned to `group`: 1 to the group and 0 to the others. They are logits, so the label
/// leans to its group with probability e / (e + groups − 1), and reads as it.
pub(crate) fn pinned(groups: usize, group: usize) -> Result<Vec<f32>> {
    ensure!(group < groups, "group must be in [0, {groups}); got {group}");
    Ok((0..groups).map(|own| f32::from(u8::from(own == group))).collect())
}

#[cfg(test)]
mod tests {
    use super::contract::Field as _;
    use super::*;
    use arrow::array::{ArrayRef, Float64Array};
    use serde_json::json;
    use std::sync::Arc;

    fn settings(options: Value) -> Settings {
        parse::<Settings>(options.as_object().unwrap()).unwrap()
    }

    /// A field of three groups that `learned` this.
    fn field(learned: &Value, width: usize) -> Field {
        let learned = serde_json::from_value(learned.clone()).unwrap();
        Group::bind(settings(json!({"groups": 3})), learned, &mut FieldBuilder::new(width)).unwrap()
    }

    /// relflow's `Metrics.on_train_batch_end` gave these of the first table, and torch of the others.
    #[test]
    fn labels_spread_over_groups_as_relflow_measures_it() {
        let read = |rows: &[[f32; 3]]| {
            let rows = crate::nn::ops::floats(rows.as_flattened().to_vec(), 3, &burn::tensor::Device::flex());
            spread(rows).map(|(_, value)| value.into_scalar::<f32>())
        };
        let near = |found: [f32; 3], want: [f32; 3]| found.iter().zip(want).all(|(one, two)| (one - two).abs() < 1e-6);
        let table = [[0.1, 0.9, 0.0], [0.8, 0.1, 0.1], [0.0, 1.0, 0.0], [0.3, 0.3, 0.4]];
        assert!(near(read(&table), [0.5, 0.5, 0.117_851_13]), "{:?}", read(&table));
        // Every label in one group, and a tie, which goes to the first.
        let one = read(&[[0.0, 2.0, 1.0], [0.0, 1.0, 0.0]]);
        assert!(near(one, [1.0, 1.0, 0.471_404_52]), "{one:?}");
        assert_eq!(read(&[[0.5, 0.5, 0.0]]), read(&[[1.0, 0.0, 0.0]]));
    }

    #[test]
    fn each_label_learned_is_assigned_its_likeliest_group_the_first_of_a_tie() {
        let found = assignments(vec!["a".into(), "b".into()], &[0.0, 2.0, 1.0, 5.0, 5.0, 0.0], 3).unwrap();
        assert_eq!((found.labels, found.groups), (vec![Value::from("a"), Value::from("b")], vec![1, 0]));
        let (first, second) = (1.0 + 2f32.exp() + 1f32.exp(), 2.0 + (-5f32).exp());
        let want = [
            vec![1.0 / first, 2f32.exp() / first, 1f32.exp() / first],
            vec![1.0 / second, 1.0 / second, (-5f32).exp() / second],
        ];
        for (row, want) in found.probabilities.iter().zip(&want) {
            assert!(row.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6), "{row:?} against {want:?}");
        }
        assert_eq!(assignments(Vec::new(), &[], 2).unwrap(), Assignments::default());
        assert!(assignments(vec!["a".into()], &[0.0], 2).is_err());
    }

    #[test]
    fn labels_never_admitted_read_the_unknown_leanings() {
        let field = field(&json!({"labels": [7, 3], "counts": [1, 1]}), 4);
        let served: ArrayRef = Arc::new(Float64Array::from(vec![3.0, 5.0, f64::NAN, 7.0]));
        let sources = [served];
        let column = |learn| Column { learn, ..Column::new("/x", &sources) };
        let encoded = field.encode(&column(false), None).unwrap();
        assert_eq!((encoded.others.as_slice(), encoded.cells), ([2].as_slice(), Some(vec![0, 1, 3])));
        assert_eq!(encoded.content.label.rows, [1, 0, 0], "3.0 is the label 3");
        assert_eq!(encoded.content.unknown.values, [0.0, 1.0, 0.0], "5 was never admitted");

        let mut encoded = field.encode(&column(true), None).unwrap();
        let numbers = field.vocabulary().unwrap().admit(&encoded.labels.take().unwrap());
        assert_eq!(numbers, [1, 2, 0], "5 is admitted after 7 and 3, and NaN is not");

        let mut learned = Learned::default();
        let skipped = Group::learn(&settings(json!({"groups": 3})), &mut learned, &column(false)).unwrap();
        assert_eq!(skipped.others, 1, "NaN is no label");
        let counted = json!({
            "labels": [3.0, 5.0, 7.0], "counts": [1, 1, 1], "profiled": [1, 1, 1], "capacity": 4, "column": "Float64"
        });
        assert_eq!(json!(learned), counted);
    }

    #[test]
    fn a_pinned_label_leans_to_its_group_and_a_little_to_the_others() {
        assert_eq!(pinned(4, 2).unwrap(), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(pinned(3, 3).unwrap_err().to_string(), "group must be in [0, 3); got 3");
        let found = assignments(vec!["a".into()], &pinned(3, 1).unwrap(), 3).unwrap();
        let e = 1f32.exp();
        assert_eq!(found.groups, [1]);
        let want = [1.0 / (e + 2.0), e / (e + 2.0), 1.0 / (e + 2.0)];
        assert!(found.probabilities[0].iter().zip(want).all(|(got, want)| (got - want).abs() < 1e-6));
    }
}
