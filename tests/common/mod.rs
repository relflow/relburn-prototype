//! Synthetic customers with orders of items, shared by the integration tests.
#![allow(dead_code)]

use arrow::array::RecordBatch;
use arrow::datatypes::{DataType as Arrow, Field as Column, Schema as Columns};
use arrow::json::ReaderBuilder;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use relflow::connect::Memory;
use relflow::data::load::Source;
use relflow::schema::{BranchShape, Declaration, Decoder, Mixer, Node};
use serde_json::{Value, json};
use std::sync::Arc;

pub fn list(name: &str, fields: Vec<Column>) -> Column {
    Column::new_list(name, Column::new("item", Arrow::Struct(fields.into()), true), true)
}

pub fn parse(fields: Vec<Column>, rows: &[Value]) -> RecordBatch {
    let text: String = rows.iter().map(|row| format!("{row}\n")).collect();
    let schema = Arc::new(Columns::new(fields));
    let mut reader = ReaderBuilder::new(schema).with_batch_size(rows.len()).build(text.as_bytes()).unwrap();
    reader.next().unwrap().unwrap()
}

pub fn columns() -> Vec<Column> {
    let of = |name: &str, kind: Arrow| Column::new(name, kind, true);
    let items = list("items", vec![of("price", Arrow::Float64), of("kind", Arrow::Utf8), of("gift", Arrow::Boolean)]);
    let placed = of("placed", Arrow::Timestamp(arrow::datatypes::TimeUnit::Millisecond, None));
    let orders =
        vec![of("amount", Arrow::Float64), of("channel", Arrow::Utf8), of("late", Arrow::Boolean), placed, items];
    vec![
        of("age", Arrow::Float64),
        of("plan", Arrow::Utf8),
        of("active", Arrow::Boolean),
        list("orders", orders),
        of("churn", Arrow::Boolean),
        of("spend", Arrow::Float64),
    ]
}

/// One customer. They churn if few of their orders came by web, and spend what their items cost.
pub fn customer(rng: &mut StdRng) -> Value {
    let maybe = |value: Value, rng: &mut StdRng| if rng.random::<f32>() < 0.05 { Value::Null } else { value };
    let plans = ["free", "pro", "team"];
    let (mut spend, mut web) = (0.0, 0);
    let orders: Vec<Value> = (0..rng.random_range(0..6))
        .map(|_| {
            let channel = ["web", "shop", "phone"][rng.random_range(0..3)];
            web += usize::from(channel == "web");
            let items: Vec<Value> = (0..rng.random_range(0..4))
                .map(|_| {
                    let price: f64 = rng.random_range(1.0..20.0);
                    spend += price;
                    json!({"price": price, "kind": format!("k{}", rng.random_range(0..5)), "gift": rng.random::<bool>()})
                })
                .collect();
            let late = channel == "phone";
            // Orders arrive in any order, at any time of day, within half a year.
            let placed = 1_767_225_600_000i64 + rng.random_range(0..180 * 86_400_000i64);
            let amount = maybe(json!(rng.random_range(5.0..50.0)), rng);
            json!({"amount": amount, "channel": channel, "late": late, "placed": placed, "items": items})
        })
        .collect();
    json!({
        "age": maybe(json!(rng.random_range(18.0..90.0)), rng),
        "plan": maybe(json!(plans[rng.random_range(0..3)]), rng),
        "active": rng.random::<bool>(),
        "orders": orders,
        "churn": web < 2,
        "spend": spend,
    })
}

pub fn customers(count: usize, seed: u64) -> RecordBatch {
    let mut rng = StdRng::seed_from_u64(seed);
    parse(columns(), &(0..count).map(|_| customer(&mut rng)).collect::<Vec<_>>())
}

/// [`customers`] of whom nobody has an order, or no order has an item.
pub fn customers_without(list: &str, count: usize, seed: u64) -> RecordBatch {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut rows: Vec<Value> = (0..count).map(|_| customer(&mut rng)).collect();
    for row in &mut rows {
        match list {
            "orders" => row["orders"] = json!([]),
            "items" => row["orders"].as_array_mut().unwrap().iter_mut().for_each(|order| order["items"] = json!([])),
            other => panic!("customers have no list of {other}"),
        }
    }
    parse(columns(), &rows)
}

/// Every number of some predictions.
pub fn numbers(rows: &RecordBatch) -> Vec<f32> {
    fn walk(value: &serde_json::Value, found: &mut Vec<f32>) {
        match value {
            serde_json::Value::Number(number) => found.push(number.as_f64().unwrap() as f32),
            serde_json::Value::Array(items) => items.iter().for_each(|item| walk(item, found)),
            serde_json::Value::Object(fields) => fields.values().for_each(|field| walk(field, found)),
            _ => {}
        }
    }
    let mut written = arrow::json::ArrayWriter::new(Vec::new());
    written.write(rows).unwrap();
    written.finish().unwrap();
    let mut found = Vec::new();
    walk(&serde_json::from_slice(&written.into_inner()).unwrap(), &mut found);
    found
}

/// Hold some numbers to others, each to within `rough` of its size, or of 1 where it is smaller.
pub fn alike(want: &[f32], got: &[f32], rough: f32) {
    assert_eq!(want.len(), got.len());
    for (a, b) in want.iter().zip(got) {
        assert!((a - b).abs() < rough * a.abs().max(1.0), "{b} for {a}");
    }
}

pub fn source(batch: RecordBatch) -> Source {
    Source::new(Arc::new(Memory { schema: batch.schema(), batches: vec![batch] }))
}

/// Every built-in type at every level, with targets at the root and in a branch, and orders placed
/// by their date.
pub fn declaration() -> Declaration {
    let shape = |outputs: usize, layers: usize| BranchShape {
        heads: 4,
        expand: 2,
        layers: Some(layers),
        outputs,
        ..BranchShape::default()
    };
    let branch = |name: &str, length: usize, fields: Vec<Node>| Node::Branch {
        source: None,
        name: name.into(),
        fields,
        length: Some(length),
        overflow: Default::default(),
        shape: shape(2, 1),
        description: None,
        policy: Default::default(),
    };
    let items = branch(
        "items",
        3,
        vec![Node::leaf("price", "number"), Node::leaf("kind", "category"), Node::leaf("gift", "boolean")],
    );
    let orders = vec![
        Node::leaf("amount", "number"),
        Node::leaf("channel", "category"),
        Node::target("late", "boolean"),
        Node::index("placed", None),
        items,
    ];
    Declaration {
        source: None,
        name: "Customer".into(),
        width: 32,
        fields: vec![
            Node::leaf("age", "number"),
            Node::leaf("plan", "category"),
            Node::leaf("active", "boolean"),
            branch("orders", 5, orders),
            Node::target("churn", "boolean"),
            Node::target("spend", "number"),
        ],
        shape: shape(1, 2),
        decoder: Decoder { heads: 4, expand: 2 },
        policy: Default::default(),
    }
}

/// [`declaration`] with one token for each order, which `mixer` mixes, `causal` or not.
pub fn stepped(mixer: Mixer, layers: Option<usize>, causal: bool) -> Declaration {
    let mut declaration = declaration();
    for field in &mut declaration.fields {
        if let Node::Branch { shape, .. } = field {
            (shape.mixer, shape.layers, shape.causal, shape.fieldwise) = (mixer, layers, causal, Some(false));
        }
    }
    declaration
}

/// [`declaration`] with dropout at the root and in every branch.
pub fn dropped(rate: f64) -> Declaration {
    fn drop(field: &mut Node, rate: f64) {
        if let Node::Branch { shape, fields, .. } = field {
            shape.dropout = rate;
            fields.iter_mut().for_each(|field| drop(field, rate));
        }
    }
    let mut declaration = declaration();
    declaration.shape.dropout = rate;
    declaration.fields.iter_mut().for_each(|field| drop(field, rate));
    declaration
}
