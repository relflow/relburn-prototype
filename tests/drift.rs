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

/// Orders of these kinds and tiers, every other one late.
fn orders(rows: &[(&str, &str)]) -> RecordBatch {
    let columns = vec![
        Column::new("kind", Arrow::Utf8, true),
        Column::new("tier", Arrow::Utf8, true),
        Column::new("late", Arrow::Boolean, true),
    ];
    let rows: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(at, (kind, tier))| json!({"kind": kind, "tier": tier, "late": at % 2 == 0}))
        .collect();
    parse(columns, &rows)
}

/// The profile of some orders.
fn profile(model: &Model, rows: &[(&str, &str)]) -> Profile {
    model.profile(&source(orders(rows)), SampleSize::All, 0).unwrap()
}

/// What moved of the values of the field at `address`.
fn values<'a>(found: &'a [Drifted], address: &str) -> &'a Drifted {
    found.iter().find(|drifted| drifted.address == address && drifted.part == "values").unwrap()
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

/// A model of orders of an amount and a weight, which learns whether they are late.
fn weighed() -> Model {
    declared("Parcel", vec![Node::leaf("amount", "number"), Node::leaf("weight", "number")])
}

/// A model of these fields and of whether an order is late, which it learns.
fn declared(name: &str, mut fields: Vec<Node>) -> Model {
    fields.push(Node::target("late", "boolean"));
    Model::new(Declaration {
        name: name.into(),
        width: 16,
        source: None,
        fields,
        shape: BranchShape::default(),
        decoder: Decoder::default(),
        policy: Default::default(),
    })
    .unwrap()
}

/// A field of a type, with these settings.
fn leaf(name: &str, kind: &str, settings: serde_json::Value) -> Node {
    let mut leaf = Node::leaf(name, kind);
    if let (Node::Leaf { options, .. }, serde_json::Value::Object(settings)) = (&mut leaf, settings) {
        options.extend(settings);
    }
    leaf
}

/// The measures of how far beyond chance the moments of a field's numbers moved.
const MOMENTS: [&str; 3] = ["mean_z", "log_mean_z", "log_sd_ratio"];

/// Check the moment measures of the field at `moved` against these values, each to a millionth, and that those of the
/// field at `still` are all +0.0.
fn moved_and_still(found: &[Drifted], moved: &str, expected: &[(&str, f64)], still: &str) {
    let drifted = values(found, moved);
    for &(name, value) in expected {
        let measured = drifted.measures.get(name).copied();
        assert!(measured.is_some_and(|measured| (measured - value).abs() < 1e-6), "{name}: {drifted:?}");
    }
    let untouched = values(found, still);
    for name in MOMENTS {
        let value = untouched.measures.get(name).copied();
        assert!(value.is_some_and(|value| value == 0.0 && value.is_sign_positive()), "{name}: {untouched:?}");
    }
}

/// The profile of a thousand orders whose amounts count up by one from `from`, and whose weights repeat every seven.
fn amounts(model: &Model, from: f64) -> Profile {
    let columns = vec![
        Column::new("amount", Arrow::Float64, true),
        Column::new("weight", Arrow::Float64, true),
        Column::new("late", Arrow::Boolean, true),
    ];
    let order =
        |at: usize| json!({"amount": from + at as f64, "weight": (at % 7) as f64, "late": at.is_multiple_of(2)});
    let rows: Vec<_> = (0..1000).map(order).collect();
    model.profile(&source(parse(columns, &rows)), SampleSize::All, 0).unwrap()
}

#[test]
fn a_number_measures_how_far_beyond_chance_its_mean_moved_and_one_that_did_not_move_measures_nothing() {
    let model = weighed();
    let found = amounts(&model, 100.0).drift(&amounts(&model, 0.0)).unwrap();
    let amount = values(&found, "/amount");
    let names: Vec<&str> = amount.measures.keys().map(String::as_str).collect();
    assert_eq!(names, ["ks", "log_mean_z", "log_sd_ratio", "mean", "mean_z", "noise", "times_noise"], "{amount:?}");
    assert_eq!(amount.score, (amount.measures["ks"] - amount.measures["noise"]).max(0.0));
    let expected = [("mean", 0.3464103347189861), ("mean_z", 7.7420966113876375), ("log_mean_z", 9.074395347726856)];
    for (name, value) in expected {
        assert!((amount.measures[name] - value).abs() < 1e-6, "{name}: {amount:?}");
    }
    assert!(amount.measures["log_sd_ratio"].abs() < 1e-9, "{amount:?}");
    let weight = values(&found, "/weight");
    assert_eq!(weight.score, 0.0);
    for name in ["ks", "mean", "mean_z", "log_mean_z", "log_sd_ratio"] {
        let value = weight.measures.get(name).copied();
        assert!(value.is_some_and(|value| value == 0.0 && value.is_sign_positive()), "{name}: {weight:?}");
    }
}

/// The profile of a thousand orders that wait `wait` hours from the new year, and are held 0 to 23 hours in turn.
fn waits(model: &Model, wait: impl Fn(usize) -> usize) -> Profile {
    let moment = |hours: usize| format!("2026-01-{:02}T{:02}:00:00", 1 + hours / 24, hours % 24);
    let columns = vec![
        Column::new("wait", Arrow::Utf8, true),
        Column::new("hold", Arrow::Utf8, true),
        Column::new("late", Arrow::Boolean, true),
    ];
    let order = |at: usize| json!({"wait": moment(wait(at)), "hold": moment(at % 24), "late": at.is_multiple_of(2)});
    let rows: Vec<_> = (0..1000).map(order).collect();
    model.profile(&source(parse(columns, &rows)), SampleSize::All, 0).unwrap()
}

#[test]
fn a_duration_measures_how_far_beyond_chance_it_moved_and_one_that_did_not_move_measures_nothing() {
    let hours = json!({"start": "2026-01-01", "granularity": "hours"});
    let model = declared("Shipment", vec![leaf("wait", "duration", hours.clone()), leaf("hold", "duration", hours)]);
    // Waits of 0 to 47 hours become waits of 3 to 97, twice as spread.
    let found = waits(&model, |at| 2 * (at % 48) + 3).drift(&waits(&model, |at| at % 48)).unwrap();
    let expected =
        [("mean_z", 26.99765648842584), ("log_mean_z", 20.903502935932522), ("log_sd_ratio", std::f64::consts::LN_2)];
    moved_and_still(&found, "/wait", &expected, "/hold");
}

/// The profile of a thousand orders rated as `rating` says, from 1 to 5, and graded lo, mid and hi in turn.
fn ratings(model: &Model, rating: impl Fn(usize) -> usize) -> Profile {
    let columns = vec![
        Column::new("rating", Arrow::Int64, true),
        Column::new("grade", Arrow::Utf8, true),
        Column::new("late", Arrow::Boolean, true),
    ];
    let grade = |at: usize| ["lo", "mid", "hi"][at % 3];
    let order = |at: usize| json!({"rating": rating(at), "grade": grade(at), "late": at.is_multiple_of(2)});
    let rows: Vec<_> = (0..1000).map(order).collect();
    model.profile(&source(parse(columns, &rows)), SampleSize::All, 0).unwrap()
}

#[test]
fn an_ordinal_measures_how_far_beyond_chance_it_moved_and_one_that_did_not_move_measures_nothing() {
    let grades = json!({"values": ["lo", "mid", "hi"]});
    let model = declared("Review", vec![Node::leaf("rating", "ordinal"), leaf("grade", "ordinal", grades)]);
    // Ratings of 1 to 5 in turn move one up, and those at 5 stay there.
    let found = ratings(&model, |at| (2 + at % 5).min(5)).drift(&ratings(&model, |at| 1 + at % 5)).unwrap();
    let expected =
        [("mean_z", 13.79440880522661), ("log_mean_z", 14.789245399809289), ("log_sd_ratio", -0.19283124040598718)];
    moved_and_still(&found, "/rating", &expected, "/grade");
}
