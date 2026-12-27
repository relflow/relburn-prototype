//! Every built-in data type through the conformance suite that third-party types run too.

#[path = "common/conformance.rs"]
mod conformance;

use arrow::datatypes::DataType as Arrow;
use conformance::{Sample, check};
use serde_json::{Value, json};

fn values(list: Value) -> Vec<Value> {
    list.as_array().cloned().unwrap()
}

fn list(of: Arrow) -> Arrow {
    Arrow::List(std::sync::Arc::new(arrow::datatypes::Field::new("item", of, true)))
}

fn passes(kind: &str, sample: Sample) -> Vec<&'static str> {
    match check(kind, &sample) {
        Ok(passed) => passed,
        Err(error) => panic!("{kind} fails the conformance suite: {error:#}"),
    }
}

/// Text of dates and times, which every moment type reads.
fn moments() -> Vec<Value> {
    values(json!(["2026-02-01T10:30:00", "2026-03-15T08:00:00", null, "2025-12-31T23:59:59"]))
}

#[test]
fn number() {
    let beside = Sample::new(Arrow::Float64, values(json!([120.0, null, -40.0, 7.0])));
    let sample = Sample::new(Arrow::Float64, values(json!([1.5, -2.0, null, 3.25, 0.5])));
    let passed = passes("number", sample.beside(beside.with(json!({"objective": "mse"}))));
    assert!(passed.contains(&"trains and predicts as a target, a row alone as in a batch"), "{passed:?}");
}

#[test]
fn number_with_a_hurdle() {
    let beside = Sample::new(Arrow::Float32, values(json!([0.0, 2.5, null, 0.0]))).with(json!({"hurdle": 0}));
    let sample = Sample::new(Arrow::Float64, values(json!([0.0, 1.5, null, 1.0, 0.0, -2.0])));
    passes("number", sample.with(json!({"hurdle": [0, 1]})).beside(beside));
    let sample = Sample::new(Arrow::Int32, values(json!([0, 3, null, 0])));
    passes("number", sample.with(json!({"hurdle": 0, "objective": "mse"})));
}

#[test]
fn category() {
    let beside = Sample::new(Arrow::Utf8, values(json!(["X", "y", null, "Z", "z", "y"])));
    let sample = Sample::new(Arrow::Utf8, values(json!(["a", "b", null, "c", "a"])));
    let passed = passes("category", sample.beside(beside.with(json!({"top": 2, "unknown": 0.0}))));
    assert!(passed.contains(&"reads a dictionary as its values"), "{passed:?}");
}

#[test]
fn boolean() {
    let beside = Sample::new(Arrow::Boolean, values(json!([false, false, null, true, false])));
    passes("boolean", Sample::new(Arrow::Boolean, values(json!([true, false, null, true]))).beside(beside));
}

#[test]
fn duration() {
    let start = json!({"start": {"type": "date", "value": "2026-01-01"}});
    let end = json!({"end": {"type": "date", "value": "2027-01-01"}, "granularity": "hours", "objective": "mse"});
    let beside = Sample::new(Arrow::Utf8, moments()).with(end);
    passes("duration", Sample::new(Arrow::Utf8, moments()).with(start).beside(beside));
}

#[test]
fn vector() {
    let sample = Sample::new(list(Arrow::Float64), values(json!([[1.0, 2.0], [0.5, -1.0], null, [3.0, 0.0]])));
    let longer = values(json!([[1.0, 2.0, 3.0], null, [0.0, -1.0, 0.5]]));
    let beside = Sample::new(list(Arrow::Float64), longer).with(json!({"size": 3, "objective": "l2"}));
    passes("vector", sample.with(json!({"size": 2})).beside(beside));
}

#[test]
fn coordinates() {
    let pairs = values(json!([[10.0, 20.0], [-33.9, 151.2], null, [51.5, -0.1]]));
    let others = values(json!([[64.1, -21.9], null, [35.7, 139.7], [-1.3, 36.8]]));
    let beside = Sample::new(list(Arrow::Float64), others);
    passes("coordinates", Sample::new(list(Arrow::Float64), pairs).beside(beside));
}

#[test]
fn hash() {
    let beside = Sample::new(Arrow::Utf8, values(json!(["v9", null, "v8"])));
    passes("hash", Sample::new(Arrow::Utf8, values(json!(["u1", "u2", null, "u3"]))).beside(beside));
}

#[test]
fn enumeration() {
    let sample = Sample::new(Arrow::Utf8, values(json!(["low", "high", null, "mid"])));
    let beside = Sample::new(Arrow::Utf8, values(json!(["red", "blue", null, "green", "red"])));
    let beside = beside.with(json!({"values": ["red", "green", "blue", "black", "white"], "top": 2}));
    passes("enum", sample.with(json!({"values": ["low", "mid", "high"]})).beside(beside));
}

#[test]
fn ordinal() {
    let beside = Sample::new(Arrow::Utf8, values(json!(["hi", "lo", null, "mid"])));
    let beside = beside.with(json!({"values": ["lo", "mid", "hi"], "objective": "mse"}));
    passes("ordinal", Sample::new(Arrow::Int64, values(json!([1, 3, null, 2]))).beside(beside));
    let beside = Sample::new(Arrow::Utf8, values(json!(["none", "some", null, "none", "many"])));
    let beside = beside.with(json!({"values": ["none", "some", "many"], "hurdle": "none"}));
    let sample = Sample::new(Arrow::Int64, values(json!([0, 3, null, 0, 1])));
    passes("ordinal", sample.with(json!({"hurdle": 0})).beside(beside));
}

#[test]
fn set() {
    let tags = values(json!([["a", "b"], [], null, ["c"], ["a"]]));
    let others = values(json!([["X"], ["y", "X"], null, ["z", "y"]]));
    let beside = Sample::new(list(Arrow::Utf8), others).with(json!({"threshold": 0.3}));
    passes("set", Sample::new(list(Arrow::Utf8), tags).beside(beside));
}

#[test]
fn period() {
    let parts = json!({"parts": ["day_of_week", "hour_of_day"]});
    let beside = Sample::new(Arrow::Utf8, moments()).with(json!({"parts": ["month_of_year"]}));
    passes("period", Sample::new(Arrow::Utf8, moments()).with(parts).beside(beside));
}

#[test]
fn group() {
    let labels = values(json!(["a", "b", null, "c", "a", "d"]));
    let others = values(json!(["p", null, "q", "r", "p"]));
    let beside = Sample::new(Arrow::Utf8, others).with(json!({"groups": 3}));
    passes("group", Sample::new(Arrow::Utf8, labels).with(json!({"groups": 2})).beside(beside));
}

#[test]
fn text() {
    let texts = values(json!(["the cat sat on the mat", "a dog ran", null, "", "the DOG sat, again!", "ok"]));
    let others = values(json!(["Red fish, blue fish", null, "one fish", "two FISH two"]));
    let beside = Sample::new(Arrow::Utf8, others);
    let passed = passes("text", Sample::new(Arrow::Utf8, texts).beside(beside));
    assert!(passed.contains(&"reads a dictionary as its values"), "{passed:?}");
}

#[test]
fn every_built_in_type_is_checked_here() {
    let checked = [
        "boolean",
        "category",
        "coordinates",
        "duration",
        "enum",
        "group",
        "hash",
        "number",
        "ordinal",
        "period",
        "set",
        "text",
        "vector",
    ];
    let known: Vec<String> = relflow::leaftypes::names().into_iter().filter(|name| !name.contains(':')).collect();
    assert_eq!(known, checked, "a type was added without a conformance test");
}
