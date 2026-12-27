//! A model from declaration to prediction.
// Its models read the shop's customers, whose fields are Numbers, Categories and Booleans.
mod common;

use arrow::array::{Array, ArrayRef, AsArray, RecordBatch};
use arrow::compute::concat;
use arrow::datatypes::{Float32Type, Float64Type};
use burn::tensor::{Device, Tensor};
use common::{customers, customers_without, declaration, dropped, source, stepped};
use rand::SeedableRng;
use rand::rngs::StdRng;
use relflow::connect::Memory;
use relflow::data::frame::Frame;
use relflow::data::load::{SampleSize, Source};
use relflow::data::mask::DrawKey;
use relflow::model::Model;
use relflow::model::fit::{Checkpoint, Fit, Keep, Mode, SplitSamples};
#[cfg(feature = "cuda")]
use relflow::model::predict::Predictor;
use relflow::model::train::TrainingStep;
use relflow::nn::adam::AdamSettings;
use relflow::nn::weights::Weights;
use relflow::schema::policy::{Contrast, Forecast, Task};
use relflow::schema::{BranchShape, Declaration, Mixer, Node};
use relflow::settings::OneOrMany;
use serde_json::json;
use std::sync::Arc;

/// A model that has measured its data, which admits its labels.
fn ready() -> Model {
    measured(declaration())
}

/// The same of any declaration of the shop's customers.
fn measured(declaration: Declaration) -> Model {
    let mut model = Model::new(declaration).unwrap();
    model.adopt(model.profile(&source(customers(200, 0)), SampleSize::All, 1).unwrap(), 1).unwrap();
    model
}

fn floats(array: &ArrayRef, path: &[&str]) -> Vec<f64> {
    let mut array = array.clone();
    for name in path {
        array = array.as_struct().column_by_name(name).unwrap().clone();
    }
    match array.as_primitive_opt::<Float32Type>() {
        Some(array) => array.iter().map(|value| value.map_or(f64::NAN, f64::from)).collect(),
        None => array.as_primitive::<Float64Type>().iter().map(|value| value.unwrap_or(f64::NAN)).collect(),
    }
}

#[test]
fn a_branch_whose_records_bring_more_than_one_token_crosses_them() {
    let names = weight_names(&ready());
    for branch in ["/", "/orders", "/orders/items"] {
        assert!(names.iter().any(|name| name.starts_with(&format!("{branch}.cross."))), "{branch}: {names:?}");
    }
}

/// The name of each weight of the network, its first part's.
fn weight_names(model: &Model) -> Vec<String> {
    model.ready().unwrap().network.specs.iter().map(|spec| spec.parts[0].name.clone()).collect()
}

/// The ways to mix a list of one token for each record.
fn ways() -> Vec<Declaration> {
    use Mixer::{Convolution, Transformer};
    vec![
        stepped(Transformer, Some(0), false),
        stepped(Transformer, Some(2), false),
        stepped(Transformer, Some(2), true),
        stepped(Convolution, None, false),
        stepped(Convolution, None, true),
    ]
}

/// The mixers of [`ways`], for lists that also learn by themselves: from two windows of each and from its last order.
fn lessons() -> Vec<Declaration> {
    let forecast =
        Forecast { horizon: 1, targets: OneOrMany(vec!["amount".into()]), known: OneOrMany(vec!["channel".into()]) };
    let task = vec![Task::Contrast(Contrast::default()), Task::Forecast(forecast)];
    let taught = |mut declaration: Declaration| {
        for field in &mut declaration.fields {
            if let Node::Branch { policy, .. } = field {
                policy.task.clone_from(&task);
            }
        }
        declaration
    };
    ways().into_iter().map(taught).collect()
}

#[test]
fn a_record_s_token_is_pooled_by_weights_of_its_own_and_a_target_in_the_list_needs_none_to_read_it_with() {
    let plain = weight_names(&ready());
    for declaration in ways() {
        let own = weight_names(&measured(declaration));
        assert!(own.iter().any(|name| name == "/orders.pool.queries"), "{own:?}");
        assert!(own.iter().all(|name| !name.starts_with("/orders/late.decode") || name.contains(".decode.state")));
        let new = |name: &&String| !plain.contains(name) && !name.starts_with("/orders.mixer.");
        assert!(own.iter().filter(new).all(|name| name.starts_with("/orders.pool.")), "{own:?}");
    }
}

/// Every network of these tests, and one that reads nothing of a customer but the orders.
fn networks() -> impl Iterator<Item = Model> {
    let mut lists_alone = declaration();
    lists_alone.fields.retain(|field| !["age", "plan", "active"].contains(&field.name()));
    ways().into_iter().chain(lessons()).chain([declaration(), lists_alone]).map(measured)
}

/// Customers with orders and items, and with none of one or the other.
fn few_and_many() -> [RecordBatch; 4] {
    let without = |list, count| customers_without(list, count, 8);
    [customers(60, 8), without("items", 5), without("orders", 3), without("orders", 1)]
}

fn alike(want: &[f32], got: &[f32], rough: f32) {
    assert_eq!(want.len(), got.len());
    for (a, b) in want.iter().zip(got) {
        assert!((a - b).abs() < rough * a.abs().max(1.0), "{b} for {a}");
    }
}

#[test]
fn predictions_are_the_same_where_gradients_are_recorded() {
    for model in networks() {
        let ready = model.ready().unwrap();
        for rows in few_and_many() {
            let frame = Frame::new(&model.schema, &rows, false).unwrap();
            let said = |device: &Device| {
                let (batch, _) = ready.network.encoder.inputs_of(&frame).unwrap();
                let answers = ready.network.predict(&Weights::new(&ready.values, device), batch).unwrap().into_iter();
                let tensors = answers.flat_map(|answer| [answer.states, answer.answer]);
                let read = |tensor: Tensor<2>| tensor.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
                tensors.flat_map(read).collect::<Vec<_>>()
            };
            alike(&said(&Device::flex()), &said(&Device::flex().autodiff()), 2e-5);
        }
    }
}

/// `cargo test --release --features serve,cuda --test model a_card`: a card has kernels of its own, and Burn merges what
/// it computes. Different questions in turn, so that its memory never holds the answer already.
#[cfg(feature = "cuda")]
#[test]
fn a_card_predicts_as_the_cpu_does_whichever_lists_are_empty() {
    for model in networks() {
        let [cpu, card] = [Device::flex(), Device::cuda(0)].map(|device| model.predictor(&device).unwrap());
        let said = |predictor: &Predictor, rows: &RecordBatch| numbers(&predictor.run(rows.clone()).unwrap().rows);
        let asked = few_and_many();
        let want: Vec<Vec<f32>> = asked.iter().map(|rows| said(&cpu, rows)).collect();
        for _ in 0..3 {
            asked.iter().zip(&want).for_each(|(rows, want)| alike(want, &said(&card, rows), 1e-2));
        }
    }
}

/// Every number of some predictions.
#[cfg(feature = "cuda")]
fn numbers(rows: &RecordBatch) -> Vec<f32> {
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

#[test]
fn gradients_match_finite_differences() {
    match_finite_differences(ready());
}

#[test]
fn gradients_through_records_match_finite_differences() {
    ways().into_iter().chain(lessons()).for_each(|declaration| match_finite_differences(measured(declaration)));
}

fn match_finite_differences(model: Model) {
    let ready = model.ready().unwrap();
    let network = &ready.network;
    let frame = Frame::new(&model.schema, &customers(12, 6), true).unwrap();
    let device = Device::flex();
    let loss = |values: &Vec<Vec<f32>>| {
        let weights = Weights::new(values, &device);
        let batch = network.encoder.examples(&frame, &DrawKey::validate(0, 0)).unwrap();
        f64::from(network.loss(&weights, batch).unwrap().total.into_scalar::<f32>())
    };
    let weights = Weights::new(&ready.values, &device.clone().autodiff());
    let batch = network.encoder.examples(&frame, &DrawKey::validate(0, 0)).unwrap();
    let mut grads = network.loss(&weights, batch).unwrap().total.backward();
    let found = weights.grads(&mut grads).into_iter().map(|grad| grad.unwrap().into_data().try_into_vec().unwrap());
    let found: Vec<Vec<f32>> = found.collect();
    // Along the gradient itself the slope is its squared norm.
    let norm: f64 = found.iter().flatten().map(|&grad| f64::from(grad).powi(2)).sum::<f64>().sqrt();
    let step = 5e-4 / norm;
    let moved = |sign: f64| {
        let pairs = ready.values.iter().zip(&found);
        let shift = |(value, grad): (&f32, &f32)| (f64::from(*value) + sign * step * f64::from(*grad)) as f32;
        pairs.map(|(values, grads)| values.iter().zip(grads).map(shift).collect()).collect::<Vec<Vec<f32>>>()
    };
    let slope = (loss(&moved(1.0)) - loss(&moved(-1.0))) / (2.0 * step);
    assert!((slope / norm.powi(2) - 1.0).abs() < 0.02, "slope {slope}, squared norm {}", norm.powi(2));
}

#[test]
fn rows_do_not_depend_on_the_batch_they_come_in() {
    let every = ways().into_iter().chain(lessons()).chain([declaration()]);
    every.for_each(|declaration| do_not_depend_on_their_batch(measured(declaration), &Device::flex(), 1e-4));
}

/// Some of these customers have no order, so that alone they make a batch without a record to predict.
#[cfg(feature = "cuda")]
#[test]
fn a_card_reads_rows_alone_as_it_does_together() {
    do_not_depend_on_their_batch(measured(declaration()), &Device::cuda(0), 1e-2);
}

fn do_not_depend_on_their_batch(model: Model, device: &Device, rough: f64) {
    let predictor = model.predictor(device).unwrap();
    let rows = customers(40, 7);
    let whole = predictor.run(rows.clone()).unwrap().rows;
    let single: Vec<RecordBatch> = (0..40).map(|row| predictor.run(rows.slice(row, 1)).unwrap().rows).collect();
    for (name, field) in [("orders", "late"), ("churn", "probability"), ("spend", "value")] {
        let column = |batch: &RecordBatch| batch.column_by_name(name).unwrap().clone();
        let parts: Vec<ArrayRef> = single.iter().map(column).collect();
        let parts = concat(&parts.iter().map(|part| part.as_ref()).collect::<Vec<_>>()).unwrap();
        let values = |array: &ArrayRef| match name {
            "orders" => floats(array.as_list::<i64>().values(), &[field, "probability"]),
            _ => floats(array, &[field]),
        };
        let (left, right) = (values(&column(&whole)), values(&parts));
        assert_eq!(left.len(), right.len());
        assert!(
            left.iter().zip(&right).all(|(a, b)| (a - b).abs() < rough * (1.0 + b.abs())),
            "{name}: {left:?} {right:?}"
        );
    }
}

/// Predictions for some customers whose orders were placed at `placed(customer, order)`.
/// The chance that each of a customer's five orders is late, with the amount of the one at `raised` much larger.
fn lateness(model: &Model, raised: Option<usize>) -> Vec<f64> {
    let order = |at: usize| {
        let amount = if Some(at) == raised { 90.0 } else { 10.0 + at as f64 };
        json!({"amount": amount, "channel": "web", "placed": 1_767_225_600_000i64 + at as i64 * 86_400_000, "items": []})
    };
    let row = json!({"age": 30.0, "plan": "free", "active": true, "orders": (0..5).map(order).collect::<Vec<_>>()});
    let rows = common::parse(common::columns(), &[row]);
    let predicted = model.predictor(&Device::flex()).unwrap().run(rows).unwrap().rows;
    floats(predicted.column_by_name("orders").unwrap().as_list::<i64>().values(), &["late", "probability"])
}

/// The orders whose answers change when the amount of the one at `raised` does.
fn moved(model: &Model, raised: usize) -> Vec<usize> {
    let (before, after) = (lateness(model, None), lateness(model, Some(raised)));
    (0..5).filter(|&at| (before[at] - after[at]).abs() > 1e-9).collect()
}

#[test]
fn a_target_in_a_list_of_records_reads_what_its_record_s_token_does() {
    let models: Vec<Model> = ways().into_iter().map(measured).collect();
    for raised in 0..5 {
        assert_eq!(moved(&models[0], raised), [raised], "without a mixer an answer is its own record's alone");
        assert_eq!(moved(&models[1], raised), [0, 1, 2, 3, 4], "with attention it is of the whole list");
        // One layer reaches over five records: two to each side, or four back.
        let near: Vec<usize> = (0..5).filter(|at| raised.abs_diff(*at) <= 2).collect();
        assert_eq!(moved(&models[3], raised), near, "with a convolution, of what its layers reach");
        for causal in [&models[2], &models[4]] {
            assert_eq!(moved(causal, raised), (raised..5).collect::<Vec<_>>(), "causal, of its past");
        }
    }
}

#[test]
fn a_branch_keeps_the_layers_its_convolution_needed_and_what_that_implied() {
    let mut declaration = stepped(Mixer::Convolution, None, true);
    for field in &mut declaration.fields {
        if let Node::Branch { shape, length, .. } = field {
            (shape.fieldwise, *length) = (None, Some(336));
        }
    }
    let settled = Model::new(declaration).unwrap().schema.declared.clone();
    let shape = settled.fields.iter().find_map(|field| match field {
        Node::Branch { shape, .. } => Some(shape.clone()),
        _ => None,
    });
    let shape = shape.unwrap();
    assert_eq!((shape.fieldwise, shape.mixer, shape.layers), (Some(false), Mixer::Convolution, Some(7)));
    // Declared as it is kept, it is the same model.
    assert_eq!(Model::new(settled.clone()).unwrap().schema.declared, settled);
}

#[test]
fn a_target_below_a_causal_list_and_a_causal_root_are_refused() {
    let refused = |change: &dyn Fn(&mut Declaration)| {
        let mut declaration = stepped(Mixer::Transformer, Some(1), true);
        change(&mut declaration);
        Model::new(declaration).err().map(|error| format!("{error:#}")).unwrap_or_default()
    };
    let orders = |declaration: &mut Declaration, change: &dyn Fn(&mut BranchShape, &mut Vec<Node>)| {
        for field in &mut declaration.fields {
            if let Node::Branch { shape, fields, .. } = field {
                change(shape, fields);
            }
        }
    };
    let below = refused(&|declaration| {
        orders(declaration, &|_, fields| {
            for field in fields {
                if let Node::Branch { fields, .. } = field {
                    fields.push(Node::target("broken", "boolean"));
                }
            }
        })
    });
    assert!(below.contains("target '/orders/items/broken' sits below the causal branch '/orders'"), "{below}");
    let root = refused(&|declaration| declaration.shape.causal = true);
    assert!(root.contains("the model's own record is one"), "{root}");
    let both = refused(&|declaration| orders(declaration, &|shape, _| shape.fieldwise = Some(true)));
    assert!(both.contains("'/orders' has causal=True") && both.contains("fieldwise=True"), "{both}");
}

fn placed_at(model: &Model, placed: impl Fn(usize, usize) -> i64) -> Vec<f32> {
    let predictor = model.predictor(&Device::flex()).unwrap();
    let mut rows: Vec<serde_json::Value> =
        (0..12).map(|seed| common::customer(&mut StdRng::seed_from_u64(seed))).collect();
    for (customer, row) in rows.iter_mut().enumerate() {
        for (order, value) in row["orders"].as_array_mut().unwrap().iter_mut().enumerate() {
            value["placed"] = serde_json::json!(placed(customer, order));
        }
    }
    let predicted = predictor.run(common::parse(common::columns(), &rows)).unwrap();
    assert!(predicted.faults.is_empty(), "{:?}", predicted.faults);
    let spend = floats(predicted.rows.column_by_name("spend").unwrap(), &["value"]);
    spend.into_iter().map(|value| value as f32).collect()
}

#[test]
fn an_index_places_records_by_the_time_between_them() {
    let model = ready();
    let day = 86_400_000;
    let base = placed_at(&model, |_, order| order as i64 * 3 * day);
    // Only differences reach attention: moving a whole list in time changes nothing.
    let moved = placed_at(&model, |customer, order| (order as i64 * 3 + 400 * customer as i64 + 9_000) * day);
    let gap = base.iter().zip(&moved).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0.0, f32::max);
    assert!(gap < 1e-5, "moving every order by the same time changed a prediction by {gap}");
    // Spacing them out does, for customers with more than one order.
    let spaced = placed_at(&model, |_, order| (order * order) as i64 * 50 * day);
    let gap = base.iter().zip(&spaced).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0.0, f32::max);
    assert!(gap > 1e-4, "the time between orders changed no prediction: {gap}");
}

#[test]
fn nested_predictions_line_up_with_the_input() {
    let model = ready();
    let predictor = model.predictor(&Device::flex()).unwrap();
    let mut rows: Vec<serde_json::Value> =
        (0..3).map(|seed| common::customer(&mut StdRng::seed_from_u64(seed))).collect();
    let order = serde_json::json!({"amount": 5.0, "channel": "web", "placed": 0, "items": []});
    // Seven orders with a null among them: two too many, of which the model skips the first two.
    rows[0]["orders"] = serde_json::json!([order, order, order, null, order, order, order]);
    rows[1]["orders"] = serde_json::Value::Null;
    rows[2]["orders"] = serde_json::json!([]);
    let out = predictor.run(common::parse(common::columns(), &rows)).unwrap().rows;
    let orders = out.column_by_name("orders").unwrap().as_list::<i64>();
    assert_eq!((orders.value_length(0), orders.is_null(1), orders.value_length(2)), (7, true, 0));
    let first = orders.value(0);
    let late = first.as_struct().column_by_name("late").unwrap();
    assert_eq!(
        (0..7).map(|at| late.is_null(at) || first.is_null(at)).collect::<Vec<_>>(),
        vec![true, true, false, true, false, false, false]
    );
    let chances = floats(late, &["probability"]);
    assert!(chances[2] > 0.0 && chances[2] < 1.0);
}

#[test]
fn a_model_learns_and_survives_a_file() {
    learns_and_survives_a_file(declaration());
}

#[test]
fn a_model_with_dropout_learns_and_survives_a_file() {
    learns_and_survives_a_file(dropped(0.1));
}

#[test]
fn a_model_of_records_learns_and_survives_a_file() {
    ways().into_iter().for_each(learns_and_survives_a_file);
}

fn learns_and_survives_a_file(declaration: Declaration) {
    let mut model = Model::new(declaration).unwrap();
    let (train, valid) = (source(customers(3000, 1)), source(customers(400, 2)));
    let rule = AdamSettings { learning_rate: 2e-3, clip: 1.0, average: 0.98, ..AdamSettings::default() };
    let fit = Fit { epochs: 6, batch_size: 64, optimizer: rule, ..Fit::default() };
    let reports = model.fit(&train, Some(&valid), &fit, &mut ()).unwrap();
    let (first, last) = (reports[0].validation.unwrap(), reports[reports.len() - 1].validation.unwrap());
    assert!(last < 0.6 * first, "{reports:?}");

    let test = customers(500, 3);
    let predictor = model.predictor(&Device::flex()).unwrap();
    let predicted = predictor.run(test.clone()).unwrap().rows;
    let churn = predicted.column_by_name("churn").unwrap().as_struct().column(0).as_boolean().clone();
    let truth = test.column_by_name("churn").unwrap().as_boolean();
    let right = churn.iter().zip(truth.iter()).filter(|(a, b)| a == b).count();
    assert!(right > 450, "{right} of 500 right");

    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("model.safetensors");
    model.save(&path, "").unwrap();
    let again = Model::load(&path).unwrap().0.predictor(&Device::flex()).unwrap().run(test).unwrap().rows;
    assert_eq!(again, predicted);
}

#[test]
fn training_with_dropout_ends_elsewhere_than_without() {
    let trained = |rate: f64| {
        let mut model = Model::new(dropped(rate)).unwrap();
        let fit = Fit { epochs: 1, steps: Some(10), seed: 4, ..Fit::default() };
        model.fit(&source(customers(300, 1)), None, &fit, &mut ()).unwrap();
        model.ready().unwrap().values.concat()
    };
    assert_ne!(trained(0.1), trained(0.0));
}

#[test]
fn training_repeats_with_its_seed() {
    // Several parts, so that several readers interleave them.
    let rows = customers(1000, 1);
    let parts = (0..rows.num_rows()).step_by(150).map(|start| rows.slice(start, 150.min(rows.num_rows() - start)));
    let parts = Source::new(Arc::new(Memory { schema: rows.schema(), batches: parts.collect() }));
    let run = |seed: u64, busy: Option<usize>| {
        let mut model = Model::new(declaration()).unwrap();
        let fit = Fit { epochs: 2, steps: Some(20), seed, shuffle: 300, workers: busy.unwrap_or(1), ..Fit::default() };
        model.fit(&Source { readers: busy, ..parts.clone() }, None, &fit, &mut ()).unwrap();
        model.ready().unwrap().values.concat()
    };
    let first = run(4, None);
    // Bit for bit, as batches this small are summed in one order.
    let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&first), bits(&run(4, None)));
    let crowded = run(4, Some(3));
    assert_eq!(bits(&crowded), bits(&run(4, Some(3))));
    assert_ne!(first, run(5, None));
}

#[test]
fn a_batch_whose_lists_are_all_empty_reads_as_empty_lists_beside_full_ones() {
    empty_lists_read_the_same(&Device::flex(), 0.0);
}

#[cfg(feature = "cuda")]
#[test]
fn a_card_reads_a_batch_whose_lists_are_all_empty() {
    empty_lists_read_the_same(&Device::cuda(0), 1e-2);
}

/// Whether empty lists read the same with full ones beside them as without, when the batch then has no cell at all.
fn empty_lists_read_the_same(device: &Device, rough: f64) {
    use common::{list, parse};
    use relflow::schema::{BranchShape, Declaration, Decoder, Node};
    use serde_json::json;

    let reading = arrow::datatypes::Field::new("reading", arrow::datatypes::DataType::Float64, true);
    let columns = || {
        let total = arrow::datatypes::Field::new("total", arrow::datatypes::DataType::Float64, true);
        vec![list("views", vec![reading.clone()]), total]
    };
    let views = Node::Branch {
        source: None,
        name: "views".into(),
        fields: vec![Node::leaf("reading", "number")],
        length: Some(2),
        overflow: Default::default(),
        shape: BranchShape::default(),
        description: None,
        policy: Default::default(),
    };
    let declaration = Declaration {
        source: None,
        name: "Viewer".into(),
        width: 16,
        fields: vec![views, Node::target("total", "number")],
        shape: BranchShape { heads: 2, ..BranchShape::default() },
        decoder: Decoder { heads: 2, expand: 2 },
        policy: Default::default(),
    };
    let rows: Vec<_> = (0..32).map(|at| json!({"views": [{"reading": at as f64}], "total": at as f64})).collect();
    let mut model = Model::new(declaration).unwrap();
    let fit = Fit { epochs: 1, steps: Some(2), ..Fit::default() };
    model.fit(&source(parse(columns(), &rows)), None, &fit, &mut ()).unwrap();
    let predictor = model.predictor(device).unwrap();
    let predict = |rows: &[serde_json::Value]| {
        let batch = predictor.run(parse(columns(), rows)).unwrap().rows;
        floats(batch.column_by_name("total").unwrap(), &["value"])
    };
    let full = json!({"views": [{"reading": 3.0}]});
    for empty in [json!({"views": []}), json!({"views": [null]}), json!({"views": null})] {
        let alone = predict(&[empty.clone(), empty.clone()]);
        let beside = predict(&[empty, full.clone()]);
        assert!((alone[0] - beside[0]).abs() <= rough * (1.0 + beside[0].abs()), "{} and {}", alone[0], beside[0]);
    }
}

#[test]
fn rows_need_the_columns_a_model_reads_in_types_it_reads() {
    use arrow::datatypes::{DataType as Arrow, Field, Schema};
    use std::sync::Arc;

    let mut model = Model::new(declaration()).unwrap();
    let rows = customers(3, 7);
    model.encode(&source(rows.clone()), true, 0).unwrap();
    let predictor = model.predictor(&Device::flex()).unwrap();
    let schema = rows.schema();
    let without = |name: &str| {
        rows.project(&(0..rows.num_columns()).filter(|&at| schema.field(at).name() != name).collect::<Vec<_>>())
            .unwrap()
    };
    // A target may be missing from rows to predict, never from rows to train on.
    predictor.run(without("churn")).unwrap();
    let missing = format!("{:#}", model.encode(&source(without("churn")), true, 0).unwrap_err());
    assert!(missing.contains("/churn"), "{missing}");
    assert!(format!("{:#}", predictor.run(without("age")).err().unwrap()).contains("/age"));

    let at = schema.index_of("age").unwrap();
    let (mut fields, mut columns) = (schema.fields().to_vec(), rows.columns().to_vec());
    fields[at] = Arc::new(Field::new("age", Arrow::Utf8, true));
    columns[at] = arrow::compute::cast(&columns[at], &Arrow::Utf8).unwrap();
    let wrong = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    let refused = format!("{:#}", predictor.run(wrong).err().unwrap());
    assert!(refused.contains("'/age' reads") && refused.contains("Utf8"), "{refused}");
}

/// Customers whose plans are these, in this order.
fn planned(plans: &[&str]) -> arrow::array::RecordBatch {
    let mut rng = StdRng::seed_from_u64(9);
    let rows: Vec<serde_json::Value> = plans
        .iter()
        .map(|plan| {
            let mut row = common::customer(&mut rng);
            row["plan"] = serde_json::json!(plan);
            row
        })
        .collect();
    common::parse(common::columns(), &rows)
}

/// Four batches of 64 plans: one label, two new ones, five new ones, and one more beside an old one.
fn waves() -> Vec<&'static str> {
    let mut plans = vec!["a"; 64];
    plans.extend((0..64).map(|at| ["b", "c"][at % 2]));
    plans.extend((0..64).map(|at| ["d", "e", "f", "g", "h"][at % 5]));
    plans.extend((0..64).map(|at| if at == 10 { "i" } else { "a" }));
    plans
}

/// The labels `/plan` has admitted, and its room.
fn plan_vocabulary(network: &relflow::model::network::Network) -> (Vec<serde_json::Value>, usize) {
    let at = network.encoder.schema.leaves.iter().position(|leaf| leaf.address == "/plan").unwrap();
    let vocabulary = network.encoder.codecs[at].vocabulary().unwrap();
    (vocabulary.labels(), vocabulary.capacity())
}

/// The first wave of [`waves`], which holds only `a`.
fn first_wave() -> SampleSize {
    SampleSize::Rows(64)
}

#[test]
fn a_profile_admits_every_label_it_reads_so_that_training_grows_nothing() {
    let mut model = Model::new(declaration()).unwrap();
    let train = source(planned(&waves()));
    model.adopt(model.profile(&train, SampleSize::All, 1).unwrap(), 1).unwrap();
    let (labels, counts, room) = plan_counts(&model.ready().unwrap().network);
    let names: Vec<&str> = labels.iter().map(|label| label.as_str().unwrap()).collect();
    assert_eq!(
        (names, counts, room),
        (vec!["a", "b", "c", "d", "e", "f", "g", "h", "i"], vec![127, 32, 32, 13, 13, 13, 13, 12, 1], 16)
    );
    let fit = Fit { epochs: 1, batch_size: 64, shuffle: 0, ..Fit::default() };
    let mut rooms = Vec::new();
    model
        .fit(&train, None, &fit, &mut |step: &TrainingStep| {
            rooms.push(plan_vocabulary(step.network).1);
            Ok(true)
        })
        .unwrap();
    assert_eq!(rooms, [16; 4]);
    // Training counts what it reads too.
    assert_eq!(plan_counts(&model.ready().unwrap().network).1, [254, 64, 64, 26, 26, 26, 26, 24, 2]);
}

#[test]
fn a_profile_reads_as_much_as_its_take_says_drawn_from_its_seed() {
    let train = source(planned(&waves()));
    let measured = |take: SampleSize, seed: u64| {
        let model = Model::new(declaration()).unwrap();
        model.profile(&train, take, seed).unwrap().rows
    };
    assert_eq!(measured(SampleSize::All, 1), 256);
    assert_eq!(measured(first_wave(), 1), 64);
    let drawn = measured(SampleSize::Share(0.5), 1);
    assert!((96..160).contains(&drawn), "{drawn} of 256 rows");
    assert_eq!(measured(SampleSize::Share(0.5), 1), drawn);
}

#[test]
fn training_admits_labels_as_they_come_and_grows_to_hold_them() {
    let mut model = Model::new(declaration()).unwrap();
    let train = source(planned(&waves()));
    // Measuring the first wave admits only its label: the others come as training reads them.
    model.adopt(model.profile(&train, first_wave(), 1).unwrap(), 1).unwrap();
    assert_eq!(plan_vocabulary(&model.ready().unwrap().network), (vec!["a".into()], 1));
    let fit = Fit { epochs: 1, batch_size: 64, shuffle: 0, ..Fit::default() };
    let mut seen = Vec::new();
    model
        .fit(&train, None, &fit, &mut |step: &TrainingStep| {
            let (labels, room) = plan_vocabulary(step.network);
            let shape = step.network.specs.iter().flat_map(|spec| &spec.parts).find(|part| part.name == "label");
            seen.push((labels.len(), room, shape.unwrap().shape.clone()));
            Ok(true)
        })
        .unwrap();
    let width = model.schema.declared.width;
    let rows = |room: usize| vec![room, width];
    // An order's channel and an item's kind read their labels in the same table, eight between them, so that it has
    // more room than `/plan` asks.
    assert_eq!(seen, vec![(1, 1, rows(16)), (3, 4, rows(16)), (8, 8, rows(16)), (9, 16, rows(32))]);
    let ready = model.ready().unwrap();
    let names: Vec<String> =
        plan_vocabulary(&ready.network).0.iter().map(|label| label.as_str().unwrap().to_string()).collect();
    assert_eq!(names, ["a", "b", "c", "d", "e", "f", "g", "h", "i"]);
    // Every row started from a draw as the table grew, those to spare too.
    let (part, table) = relflow::nn::weights::parts(&ready.network.specs, &ready.values)
        .find(|(part, _)| part.name == "label")
        .unwrap();
    let zero: Vec<bool> = table.chunks(width).map(|row| row.iter().all(|&value| value == 0.0)).collect();
    assert_eq!((part.shape[0], zero), (32, vec![false; 32]));

    // What it admitted is saved and read back, and labels it never saw read as unknown.
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("model.safetensors");
    model.save(&path, "").unwrap();
    let again = Model::load(&path).unwrap().0;
    assert_eq!(plan_vocabulary(&again.ready().unwrap().network), plan_vocabulary(&model.ready().unwrap().network));
    let test = planned(&["a", "i", "never"]);
    let ours = model.predictor(&Device::flex()).unwrap().run(test.clone()).unwrap().rows;
    assert_eq!(again.predictor(&Device::flex()).unwrap().run(test).unwrap().rows, ours);
}

#[test]
fn encoding_for_training_admits_labels_and_other_strata_do_not() {
    let mut model = Model::new(declaration()).unwrap();
    let data = source(planned(&waves()));
    model.encode(&data, false, 0).unwrap_err();
    model.encode(&data, true, 0).unwrap();
    let (labels, room) = plan_vocabulary(&model.ready().unwrap().network);
    assert_eq!((labels.len(), room), (9, 16));
    let before = model.ready().unwrap().values.clone();
    model.encode(&source(planned(&["new", "newer"])), false, 0).unwrap();
    assert_eq!(plan_vocabulary(&model.ready().unwrap().network).0.len(), 9);
    assert_eq!(model.ready().unwrap().values, before);
}

/// What `/plan` has admitted, with how often the profile and training read each label, and its room.
fn plan_counts(network: &relflow::model::network::Network) -> (Vec<serde_json::Value>, Vec<u64>, usize) {
    let at = network.encoder.schema.leaves.iter().position(|leaf| leaf.address == "/plan").unwrap();
    let vocabulary = network.encoder.codecs[at].vocabulary().unwrap();
    (vocabulary.labels(), vocabulary.counts(), vocabulary.capacity())
}

/// Weights as bits, to compare them exactly.
fn bits(model: &Model) -> Vec<u32> {
    model.ready().unwrap().values.concat().iter().map(|value| value.to_bits()).collect()
}

/// Labels admitted and room after each step of a run, and the model it trained.
fn grow(fit: &Fit) -> (Vec<(usize, usize)>, Model) {
    let mut model = Model::new(declaration()).unwrap();
    let train = source(planned(&waves()));
    model.adopt(model.profile(&train, first_wave(), 1).unwrap(), 1).unwrap();
    let mut seen = Vec::new();
    model
        .fit(&train, None, fit, &mut |step: &TrainingStep| {
            let (labels, room) = plan_vocabulary(step.network);
            seen.push((labels.len(), room));
            Ok(true)
        })
        .unwrap();
    (seen, model)
}

#[test]
fn several_devices_admit_a_step_s_labels_in_the_order_of_the_devices() {
    // Batches of 32: every step on two devices, or accumulating two batches, reads what one batch of 64
    // does, and admits its labels in the order of the batches, as relflow's ranks gather them.
    let base = Fit { epochs: 1, batch_size: 32, shuffle: 0, seed: 3, ..Fit::default() };
    let (devices, spread) = grow(&Fit { replicas: vec![Device::flex()], ..base.clone() });
    let (accumulating, alone) = grow(&Fit { accumulate: Some(2), ..base.clone() });
    let (whole, _) = grow(&Fit { batch_size: 64, ..base.clone() });
    assert_eq!(devices, [(1, 1), (3, 4), (8, 8), (9, 16)]);
    assert_eq!(accumulating, devices);
    assert_eq!(whole, devices);
    let vocabulary = plan_counts(&spread.ready().unwrap().network);
    assert_eq!(plan_counts(&alone.ready().unwrap().network), vocabulary);
    // The profile read `a` 64 times, and training 127.
    assert_eq!(vocabulary.1, [191, 32, 32, 13, 13, 13, 13, 12, 1]);
    // The rows of labels admitted start once for the step, so the weights are the same bit for bit.
    assert_eq!(bits(&alone), bits(&spread));
}

#[test]
fn a_step_adds_up_its_batches_gradients_when_only_the_second_brings_new_labels() {
    // The table grows for the labels of both before either runs, so that their gradients have one shape.
    let mut plans = vec!["a"; 32];
    plans.extend((0..32).map(|at| ["b", "c", "d", "e", "f"][at % 5]));
    let train = source(planned(&plans));
    let run = |fit: &Fit| {
        let mut model = Model::new(declaration()).unwrap();
        model.adopt(model.profile(&train, SampleSize::Rows(32), 1).unwrap(), 1).unwrap();
        model.fit(&train, None, fit, &mut ()).unwrap();
        plan_counts(&model.ready().unwrap().network)
    };
    let base = Fit { epochs: 2, batch_size: 32, shuffle: 0, seed: 3, ..Fit::default() };
    let accumulating = run(&Fit { accumulate: Some(2), ..base.clone() });
    assert_eq!(accumulating, run(&Fit { batch_size: 64, ..base }));
    assert_eq!(accumulating.0.len(), 6);
}

#[test]
fn labels_come_in_the_order_batches_train_however_many_threads_read_and_encode_them() {
    // Parts of 24 rows, so that several readers interleave them, as relflow's workers prefetch.
    let rows = planned(&waves());
    let parts = (0..rows.num_rows()).step_by(24).map(|start| rows.slice(start, 24.min(rows.num_rows() - start)));
    let parts = Source::new(Arc::new(Memory { schema: rows.schema(), batches: parts.collect() }));
    let run = |threads: usize| {
        let parts = Source { readers: Some(threads), ..parts.clone() };
        let mut model = Model::new(declaration()).unwrap();
        model.adopt(model.profile(&parts, first_wave(), 1).unwrap(), 1).unwrap();
        let fit = Fit { epochs: 1, batch_size: 32, shuffle: 0, seed: 3, workers: threads, ..Fit::default() };
        model.fit(&parts, None, &fit, &mut ()).unwrap();
        model
    };
    let alone = run(1);
    let busy = run(3);
    let names = |model: &Model| plan_vocabulary(&model.ready().unwrap().network).0;
    let first: Vec<serde_json::Value> = ["a", "b", "c", "d", "e", "f", "g", "h", "i"].map(Into::into).into();
    assert_eq!(names(&alone), first);
    assert_eq!(plan_counts(&busy.ready().unwrap().network), plan_counts(&alone.ready().unwrap().network));
    assert_eq!(bits(&busy), bits(&alone));
}

#[test]
fn a_run_resumed_while_its_vocabularies_grow_carries_on_as_if_it_had_never_stopped() {
    let folder = tempfile::tempdir().unwrap();
    let checkpoint = Checkpoint { path: Some(folder.path().to_path_buf()), resume: true, ..Checkpoint::default() };
    // 8 batches an epoch: by step 3 three labels are in; d to h and i come after the cut.
    let fit = Fit { epochs: 2, batch_size: 32, shuffle: 0, seed: 3, ..Fit::default() };
    let (_, whole) = grow(&fit);
    let (seen, _) = grow(&Fit { steps: Some(3), checkpoint: checkpoint.clone(), ..fit.clone() });
    assert_eq!(seen.last(), Some(&(3, 4)));
    let mut again = Model::new(declaration()).unwrap();
    again.fit(&source(planned(&waves())), None, &Fit { checkpoint, ..fit }, &mut ()).unwrap();
    assert_eq!(plan_counts(&again.ready().unwrap().network), plan_counts(&whole.ready().unwrap().network));
    assert_eq!(bits(&again), bits(&whole));
}

#[test]
fn rollback_keeps_the_vocabularies_of_the_best_epoch() {
    // Half the rows each epoch: labels the first epoch missed come in the second, and rollback to the
    // first, whose loss is highest, takes its vocabulary back, as relflow's best checkpoint holds it.
    let strata = SplitSamples { train: SampleSize::Share(0.5), ..SplitSamples::default() };
    let folder = tempfile::tempdir().unwrap();
    let checkpoint = Checkpoint {
        path: Some(folder.path().to_path_buf()),
        monitor: "loss".into(),
        mode: Some(Mode::Max),
        keep: Keep::Best,
        ..Checkpoint::default()
    };
    let fit = Fit { epochs: 2, batch_size: 32, shuffle: 0, seed: 1, sample: strata, checkpoint, ..Fit::default() };
    let mut model = Model::new(declaration()).unwrap();
    let train = source(planned(&waves()));
    model.adopt(model.profile(&train, first_wave(), 1).unwrap(), 1).unwrap();
    let mut ends = Vec::new();
    model
        .fit(&train, None, &fit, &mut |step: &TrainingStep| {
            ends.resize(step.epoch + 1, None);
            ends[step.epoch] = Some(plan_counts(step.network));
            Ok(true)
        })
        .unwrap();
    let [Some(first), Some(last)] = &ends[..] else { panic!("{ends:?}") };
    assert!(first.0.len() < last.0.len(), "{first:?} {last:?}");
    assert_eq!(&plan_counts(&model.ready().unwrap().network), first);
    // The best checkpoint holds the same model.
    let best = Model::load(&folder.path().join("best.rf")).unwrap().0;
    assert_eq!(&plan_counts(&best.ready().unwrap().network), first);
    assert_eq!(bits(&best), bits(&model));
}

#[test]
fn a_category_it_predicts_learns_the_labels_it_admits() {
    use arrow::datatypes::{DataType as Arrow, Field as Column};
    use relflow::schema::{BranchShape, Declaration, Decoder, Node};

    let columns = || vec![Column::new("x", Arrow::Float64, true), Column::new("label", Arrow::Utf8, true)];
    let rows = |count: usize, seed: u64| {
        let mut rng = StdRng::seed_from_u64(seed);
        let rows: Vec<_> = (0..count)
            .map(|_| {
                let x: f64 = rand::Rng::random_range(&mut rng, -1.0..1.0);
                serde_json::json!({"x": x, "label": if x < 0.0 { "below" } else { "above" }})
            })
            .collect();
        common::parse(columns(), &rows)
    };
    let declaration = Declaration {
        source: None,
        name: "Side".into(),
        width: 16,
        fields: vec![Node::leaf("x", "number"), Node::target("label", "category")],
        shape: BranchShape { heads: 2, ..BranchShape::default() },
        decoder: Decoder { heads: 2, expand: 2 },
        policy: Default::default(),
    };
    let mut model = Model::new(declaration).unwrap();
    let fit = Fit {
        epochs: 4,
        batch_size: 64,
        optimizer: AdamSettings { learning_rate: 1e-2, ..AdamSettings::default() },
        ..Fit::default()
    };
    model.fit(&source(rows(1024, 1)), None, &fit, &mut ()).unwrap();
    let test = rows(200, 2);
    let predicted = model.predictor(&Device::flex()).unwrap().run(test.clone()).unwrap().rows;
    let found = predicted.column_by_name("label").unwrap().as_struct().column_by_name("value").unwrap().clone();
    let (found, truth) = (found.as_string::<i32>(), test.column_by_name("label").unwrap().as_string::<i32>());
    let right = found.iter().zip(truth.iter()).filter(|(a, b)| a == b).count();
    assert!(right > 190, "{right} of 200 right");
}

/// The customers' model with its plan read through three groups.
fn grouped() -> Model {
    let mut declared = declaration();
    for field in &mut declared.fields {
        if let relflow::schema::Node::Leaf { name, kind, options, .. } = field
            && name == "plan"
        {
            *kind = "group".into();
            options.insert("groups".into(), serde_json::json!(3));
        }
    }
    let mut model = Model::new(declared).unwrap();
    model.encode(&source(planned(&["free", "pro", "team"])), true, 0).unwrap();
    model
}

/// The group each label of `/plan` leans to most, and how much to each.
fn leaning(model: &Model) -> (Vec<usize>, Vec<Vec<f32>>) {
    let found = model.assignments("/plan").unwrap();
    (found.groups, found.probabilities)
}

#[test]
fn labels_are_pinned_to_a_group_and_an_override_puts_them_back() {
    use relflow::model::Overridden;
    use serde_json::json;
    let mut model = grouped();
    let labels = |model: &Model| plan_vocabulary(&model.ready().unwrap().network);
    assert_eq!(labels(&model), (vec![json!("free"), json!("pro"), json!("team")], 4));

    // A label learned keeps its place, a new one takes the next, and one past the room makes more. A pinned label
    // leans to its group by e / (e + 2), and every other as it did.
    let pinned = |group: usize| -> Vec<f32> {
        let (e, near) = (1f32.exp(), |own| if own == group { 1f32.exp() } else { 1.0 });
        (0..3).map(|own| near(own) / (e + 2.0)).collect()
    };
    let close = |found: &[f32], want: &[f32]| found.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6);
    let first = leaning(&model).1;
    assert_eq!(model.assign("/plan", &json!("pro"), 2).unwrap(), 1);
    assert_eq!(leaning(&model).0[1], 2);
    assert!(close(&leaning(&model).1[1], &pinned(2)), "{:?}", leaning(&model).1[1]);
    assert_eq!((&leaning(&model).1[0], &leaning(&model).1[2]), (&first[0], &first[2]));
    assert_eq!(model.assign("/plan", &json!("gold"), 0).unwrap(), 3);
    let before = leaning(&model);
    assert_eq!(model.assign("/plan", &json!(7), 1).unwrap(), 4);
    let after = leaning(&model);
    assert_eq!((after.0.len(), &after.1[..4], after.0[4]), (5, &before.1[..], 1));
    assert_eq!(labels(&model).1, 8);
    let counts = plan_counts(&model.ready().unwrap().network).1;
    assert_eq!(&counts[3..], [0, 0], "a label pinned is not counted");

    // What is refused changes nothing.
    let refused = |model: &mut Model, address: &str, token: serde_json::Value, group: usize| {
        model.assign(address, &token, group).unwrap_err().to_string()
    };
    assert_eq!(refused(&mut model, "/plan", json!("x"), 3), "group must be in [0, 3); got 3");
    assert_eq!(refused(&mut model, "/nobody", json!("x"), 0), "no field at address '/nobody'");
    assert_eq!(refused(&mut model, "/age", json!("x"), 0), "address '/age' is not a Group field (got number)");
    assert!(refused(&mut model, "/plan", json!(null), 0).contains("is not a label"));
    assert_eq!((labels(&model).0.len(), leaning(&model)), (5, after.clone()));

    // An override pins labels until it ends, and refuses what relflow refuses meanwhile.
    let rows = planned(&["pro", "gold", "new", "never"]);
    let predict = |model: &Model| model.predictor(&Device::flex()).unwrap().run(rows.clone()).unwrap().rows;
    let (predicted, values) = (predict(&model), model.ready().unwrap().values.clone());
    // Four new labels make five of them past the room of eight.
    let pins = [(json!("pro"), 0), (json!("new"), 2), (json!("newer"), 1), (json!("newest"), 0), (json!(8.5), 2)];
    let folder = tempfile::tempdir().unwrap();
    model.begin_override("/plan", &pins).unwrap();
    let busy = |error: anyhow::Error| error.downcast_ref::<Overridden>().copied();
    assert_eq!(busy(model.assign("/plan", &json!("x"), 0).unwrap_err()), Some(Overridden::Assign));
    assert_eq!(busy(model.begin_override("/plan", &[(json!("x"), 0)]).unwrap_err()), Some(Overridden::Assign));
    let saved = model.save(&folder.path().join("overridden.rf"), "");
    assert_eq!(saved.unwrap_err().to_string(), Overridden::Save.to_string());
    let within = (labels(&model), leaning(&model), predict(&model));
    model.end_override().unwrap();
    assert_eq!(within.0.0.len(), 9);
    assert_eq!((within.0.1, within.1.0[1], within.1.0[5]), (16, 0, 2));
    assert!(close(&within.1.1[1], &pinned(0)) && close(&within.1.1[5], &pinned(2)), "{:?}", within.1.1);
    assert_ne!(within.2, predicted);
    assert!(!folder.path().join("overridden.rf").exists());
    // After it, all is as it was.
    assert_eq!((labels(&model).0.len(), labels(&model).1), (5, 8));
    assert_eq!(leaning(&model), after);
    assert_eq!(predict(&model), predicted);
    assert_eq!(model.ready().unwrap().values, values);

    // A model with pinned labels saves them.
    let path = folder.path().join("pinned.rf");
    model.save(&path, "").unwrap();
    let again = Model::load(&path).unwrap().0;
    assert_eq!((labels(&again), leaning(&again)), (labels(&model), leaning(&model)));
    assert_eq!(predict(&again), predicted);

    // A model bound to another's profile starts from its labels, but not from what was pinned there.
    let mut other = Model::new(again.schema.declared.clone()).unwrap();
    other.adopt(again.profiled().unwrap(), 5).unwrap();
    assert_eq!(labels(&other).0, labels(&again).0);
    assert!(!close(&leaning(&other).1[1], &pinned(2)), "{:?}", leaning(&other).1[1]);
}
