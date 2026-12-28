//! How far the data of one profile moved from another's, as a model measures both.
mod common;

use arrow::array::RecordBatch;
use arrow::datatypes::{DataType as Arrow, Field as Column};
use common::{parse, source};
use relflow::data::load::SampleSize;
use relflow::data::profile::{Drifted, Profile};
use relflow::model::Model;
use relflow::schema::{BranchShape, Declaration, Decoder, Node};
use serde_json::json;

/// The measures of labels missing from one side or the other.
const MISSING: [&str; 3] = ["vanished_mass", "missed_from_current", "missed_from_reference"];

/// A model of orders of a kind and a tier, which learns whether they are late.
fn model() -> Model {
    let mut tier = Node::leaf("tier", "enum");
    if let Node::Leaf { options, .. } = &mut tier {
        options.insert("values".into(), json!(["gold", "silver"]));
    }
    let fields = vec![Node::leaf("kind", "category"), tier, Node::target("late", "boolean")];
    Model::new(Declaration {
        name: "Order".into(),
        width: 16,
        source: None,
        fields,
        shape: BranchShape::default(),
        decoder: Decoder::default(),
        policy: Default::default(),
    })
    .unwrap()
}

/// The columns of orders.
fn columns() -> Vec<Column> {
    vec![
        Column::new("kind", Arrow::Utf8, true),
        Column::new("tier", Arrow::Utf8, true),
        Column::new("late", Arrow::Boolean, true),
    ]
}

/// Orders of these kinds and tiers, every other one late.
fn orders(rows: &[(&str, &str)]) -> RecordBatch {
    let rows: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(at, (kind, tier))| json!({"kind": kind, "tier": tier, "late": at % 2 == 0}))
        .collect();
    parse(columns(), &rows)
}

/// The profile of some orders.
fn profile(model: &Model, rows: &[(&str, &str)]) -> Profile {
    model.profile(&source(orders(rows)), SampleSize::All, 0).unwrap()
}

/// What moved of the values of the field at `address`.
fn values<'a>(found: &'a [Drifted], address: &str) -> &'a Drifted {
    found.iter().find(|drifted| drifted.address == address && drifted.part == "values").unwrap()
}

/// What moved of the states of the field at `address`: how many of its cells hold a value.
fn states<'a>(found: &'a [Drifted], address: &str) -> &'a Drifted {
    found.iter().find(|drifted| drifted.address == address && drifted.part == "states").unwrap()
}

/// Orders by their kind and tier.
type Orders = Vec<(&'static str, &'static str)>;

/// A hundred orders of one kind and tier, and a hundred in which half are of a new kind and of the other tier.
fn usual_and_moved() -> (Orders, Orders) {
    let moved = [("a", "gold"), ("z", "silver")].repeat(50);
    (vec![("a", "gold"); 100], moved)
}

#[test]
fn a_category_counts_the_labels_it_lost_and_found_and_an_enum_and_a_boolean_do_not() {
    let model = model();
    let (usual, moved) = usual_and_moved();
    let found = profile(&model, &moved).drift(&profile(&model, &usual)).unwrap();
    let kind = values(&found, "/kind");
    assert!((kind.score - 0.532542).abs() < 1e-6, "{kind:?}");
    let expected = [("unseen", 0.5), ("vanished_mass", 0.0), ("missed_from_current", 0.0)];
    for (name, value) in expected.into_iter().chain([("missed_from_reference", 18.98462842987537)]) {
        assert!((kind.measures[name] - value).abs() < 1e-6, "{name}: {kind:?}");
    }
    for address in ["/tier", "/late"] {
        let other = values(&found, address);
        assert!(MISSING.iter().all(|name| !other.measures.contains_key(*name)), "{other:?}");
    }
}

#[test]
fn profiles_of_halves_merge_into_the_label_measures_of_the_whole() {
    let model = model();
    let (usual, moved) = usual_and_moved();
    let (reference, whole) = (profile(&model, &usual), profile(&model, &moved));
    let (first, second) = moved.split_at(moved.len() / 2);
    let mut merged = profile(&model, first);
    merged.merge(&profile(&model, second)).unwrap();
    let missing = |current: &Profile, reference: &Profile| {
        let found = current.drift(reference).unwrap();
        MISSING.map(|name| values(&found, "/kind").measures[name])
    };
    for (merged, whole) in [
        (missing(&merged, &reference), missing(&whole, &reference)),
        (missing(&reference, &merged), missing(&reference, &whole)),
    ] {
        assert!(merged.iter().any(|&value| value > 0.0), "{whole:?}");
        assert_eq!(merged, whole);
    }
}

/// The profile of `rows` gold orders of kind a, every other one late, the last `missing` of which have no kind.
fn kindless(model: &Model, rows: usize, missing: usize) -> Profile {
    let kind = |at: usize| (at < rows - missing).then_some("a");
    let rows: Vec<_> = (0..rows).map(|at| json!({"kind": kind(at), "tier": "gold", "late": at % 2 == 0})).collect();
    model.profile(&source(parse(columns(), &rows)), SampleSize::All, 0).unwrap()
}

#[test]
fn a_field_measures_how_far_beyond_chance_its_missing_values_moved() {
    let model = model();
    let found = kindless(&model, 10_000, 300).drift(&kindless(&model, 10_000, 0)).unwrap();
    let kind = states(&found, "/kind");
    let z = 17.451891815;
    let expected = [("null_z", z), ("states_z", z), ("vanished_mass", 0.0), ("missed_from_current", 0.0)];
    for (name, value) in expected.into_iter().chain([("missed_from_reference", 116.49956304029621)]) {
        let found = kind.measures.get(name).copied();
        assert!(found.is_some_and(|found| (found - value).abs() < 1e-6), "{name}: {kind:?}");
    }
    for address in ["/tier", "/late"] {
        let other = states(&found, address);
        assert!(other.measures.get("states_z") == Some(&0.0), "{other:?}");
    }
}
