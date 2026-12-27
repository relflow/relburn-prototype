//! Changing a model that has learned: what is kept, what starts over, and what a file holds of it.
// Its models read the shop's customers, whose fields are Numbers, Categories and Booleans.
mod common;

use arrow::array::RecordBatch;
use burn::tensor::Device;
use common::{customers, declaration, source};
use relflow::data::load::SampleSize;
use relflow::model::Model;
use relflow::model::fit::Fit;
use relflow::model::mutate::{Change, KeptNodes};
use relflow::schema::{Declaration, Node};
use std::collections::{BTreeMap, BTreeSet};

fn trained() -> Model {
    let mut model = Model::new(declaration()).unwrap();
    let fit = Fit { epochs: 1, steps: Some(6), batch_size: 32, ..Fit::default() };
    model.fit(&source(customers(300, 1)), None, &fit, &mut ()).unwrap();
    model
}

fn predict(model: &Model, rows: &RecordBatch) -> RecordBatch {
    model.predictor(&Device::flex()).unwrap().run(rows.clone()).unwrap().rows
}

/// The fields and branches of a model that no data was read of, by address.
fn unread(model: &Model) -> BTreeSet<String> {
    let profile = model.profiled().unwrap();
    let (fields, lists) = profile.unread();
    let fields = fields.into_iter().map(|field| profile.fields[field].address.clone());
    fields.chain(lists.into_iter().map(|branch| profile.lists[branch].address.clone())).collect()
}

/// Every weight by name, those kept aside included, a `Cross` weight as one block for each slot.
fn every(model: &Model) -> BTreeMap<String, Vec<f32>> {
    model.weights().unwrap().into_iter().map(|(name, (_, values))| (name, values)).collect()
}

/// The field at a path of names.
fn at<'a>(declared: &'a mut Declaration, path: &[&str]) -> &'a mut Node {
    let mut fields = &mut declared.fields;
    let (last, above) = path.split_last().unwrap();
    for name in above {
        let Node::Branch { fields: inner, .. } = fields.iter_mut().find(|field| field.name() == *name).unwrap() else {
            panic!("{name} is no branch")
        };
        fields = inner;
    }
    fields.iter_mut().find(|field| field.name() == *last).unwrap()
}

fn active(declared: &mut Declaration, path: &[&str], on: bool) {
    let Node::Leaf { active, .. } = at(declared, path) else { panic!("not a leaf") };
    *active = on;
}

fn change(model: &mut Model, declared: Declaration, reset: &[&str]) {
    let reset = reset.iter().map(|address| address.to_string()).collect();
    model.change(Change { declared, reset, seed: 7 }).unwrap();
}

#[test]
fn a_branch_put_to_sleep_wakes_as_it_was_and_survives_a_file() {
    let mut model = trained();
    let rows = customers(40, 3);
    let (before, weights, profile) = (predict(&model, &rows), every(&model), model.profiled().unwrap());
    let mut declared = model.schema.declared.clone();
    for leaf in ["price", "kind", "gift"] {
        active(&mut declared, &["orders", "items", leaf], false);
    }
    change(&mut model, declared.clone(), &[]);
    assert_ne!(predict(&model, &rows), before);
    assert_eq!(every(&model), weights);
    let kept = model.kept();
    let leaves: Vec<&str> = kept.leaves.keys().map(String::as_str).collect();
    assert_eq!(leaves, ["/orders/items/gift", "/orders/items/kind", "/orders/items/price"]);
    assert_eq!(kept.branches.keys().collect::<Vec<_>>(), ["/orders/items"]);
    assert!(unread(&model).is_empty());

    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("asleep.safetensors");
    model.save(&path, "").unwrap();
    let (mut loaded, _) = Model::load(&path).unwrap();
    assert_eq!(loaded.kept(), model.kept());
    assert_eq!(every(&loaded), weights);

    for model in [&mut model, &mut loaded] {
        let mut awake = declared.clone();
        for leaf in ["price", "kind", "gift"] {
            active(&mut awake, &["orders", "items", leaf], true);
        }
        change(model, awake, &[]);
        assert_eq!(predict(model, &rows), before);
        assert_eq!(model.profiled().unwrap(), profile);
        assert_eq!(*model.kept(), KeptNodes::default());
    }
}

#[test]
fn a_new_leaf_starts_fresh_and_is_measured_when_training_starts() {
    let mut model = trained();
    let weights = every(&model);
    let mut declared = model.schema.declared.clone();
    let Node::Branch { fields, .. } = at(&mut declared, &["orders"]) else { panic!() };
    let mut again = Node::leaf("again", "number");
    let Node::Leaf { source: columns, .. } = &mut again else { panic!() };
    *columns = vec!["amount".into()];
    fields.push(again);
    change(&mut model, declared, &[]);
    assert_eq!(unread(&model), BTreeSet::from(["/orders/again".to_string()]));
    let now = every(&model);
    assert!(weights.iter().all(|(name, values)| now.get(name) == Some(values)));
    assert!(now.keys().any(|name| name.starts_with("/orders/again.")));
    let profile = model.profiled().unwrap();
    let again = model.schema.leaves.iter().position(|leaf| leaf.address == "/orders/again").unwrap();
    assert_eq!(profile.fields[again].states.truths(), [0; 5]);

    let still = Fit { epochs: 1, steps: Some(1), batch_size: 32, optimizer: Default::default(), ..Fit::default() };
    model.measure(&source(customers(300, 1)), SampleSize::All, still.seed).unwrap();
    assert!(unread(&model).is_empty());
    let measured = model.profiled().unwrap();
    let amount = model.schema.leaves.iter().position(|leaf| leaf.address == "/orders/amount").unwrap();
    assert_eq!(measured.fields[again].states, measured.fields[amount].states);
    assert_eq!(measured.fields[again].learned, measured.fields[amount].learned);
    let records =
        |profile: &relflow::data::profile::Profile| profile.lists.iter().map(|lists| lists.records).collect::<Vec<_>>();
    assert_eq!(records(&measured), records(&profile));
    let after = every(&model);
    assert!(now.iter().all(|(name, values)| after.get(name) == Some(values)));
}

#[test]
fn a_reset_draws_again_only_what_it_names() {
    let mut model = trained();
    let weights = every(&model);
    let declared = model.schema.declared.clone();
    change(&mut model, declared, &["/orders/items", "/plan"]);
    let now = every(&model);
    let mine = |name: &str| name.starts_with("/orders/items.") || name.starts_with("/plan.");
    for (name, values) in &weights {
        assert_eq!(&now[name] == values, !mine(name), "{name}");
    }
    assert_eq!(unread(&model), BTreeSet::from(["/orders/items", "/plan"].map(String::from)));
}

#[test]
fn a_refused_change_leaves_the_model_as_it_was() {
    let mut model = trained();
    let (weights, declared) = (every(&model), model.schema.declared.clone());
    let mut broken = declared.clone();
    let Node::Leaf { kind, .. } = at(&mut broken, &["age"]) else { panic!() };
    *kind = "no such type".into();
    assert!(model.change(Change { declared: broken, reset: BTreeSet::new(), seed: 0 }).is_err());
    let reset = BTreeSet::from(["/orders/placed".to_string()]);
    let error = model.change(Change { declared: declared.clone(), reset, seed: 0 }).unwrap_err();
    assert_eq!(error.to_string(), "there is no leaf or branch '/orders/placed' to reset");
    assert_eq!((every(&model), &model.schema.declared), (weights, &declared));
}

#[test]
fn a_target_turned_input_loses_its_head_and_keeps_its_embedding_when_turned_back() {
    let mut model = trained();
    let weights = every(&model);
    let mut declared = model.schema.declared.clone();
    let role = |declared: &mut Declaration, on: bool| {
        let Node::Leaf { predict, .. } = at(declared, &["spend"]) else { panic!() };
        *predict = on;
    };
    role(&mut declared, false);
    change(&mut model, declared.clone(), &[]);
    let input = every(&model);
    let gone: Vec<&String> = weights.keys().filter(|name| !input.contains_key(*name)).collect();
    assert!(!gone.is_empty() && gone.iter().all(|name| name.starts_with("/spend.") && !name.contains(".embed.")));
    let embedding: BTreeMap<&String, &Vec<f32>> =
        input.iter().filter(|(name, _)| name.starts_with("/spend.embed.")).collect();
    assert!(!embedding.is_empty());
    role(&mut declared, true);
    change(&mut model, declared.clone(), &[]);
    assert!(embedding.keys().all(|name| model.kept().weights.contains_key(*name)));
    role(&mut declared, false);
    change(&mut model, declared, &[]);
    let again = every(&model);
    assert!(embedding.iter().all(|(name, values)| &again[*name] == *values));
}
