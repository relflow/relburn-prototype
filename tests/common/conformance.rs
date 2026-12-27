//! What every data type must do.
//!
//! [`check`] declares fields of a type in small models and takes them through everything a model does: profiling,
//! training, predicting and a round trip through a file, at the root and inside a list, as an input and, when the type
//! has a head, as a target and as a field a task hides and reconstructs. Profiles of two halves of some rows must merge
//! into the profile of them all, and a profile must not drift from itself. Along the way it feeds the type nulls,
//! columns of nothing but nulls, empty lists, dictionaries and empty batches, and it checks that a row is predicted the
//! same alone as in a batch, and that a target's metrics are the same in batches of any size. It trains two fields of the
//! type in one model, and checks that each predicts as it does in a batch of its own: given a second field whose options
//! change its layers or what it computes ([`Sample::beside`]), that finds a type whose `Field::alike` leaves out what
//! tells fields apart.

use anyhow::{Context, Result, ensure};
use arrow::array::RecordBatch;
use arrow::compute::cast;
use arrow::datatypes::{DataType as Arrow, Field as Column, Schema as Columns};
use arrow::json::{ArrayWriter, ReaderBuilder};
use burn::tensor::Device;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use relflow::connect::Memory;
use relflow::data::load::{SampleSize, Source};
use relflow::leaftypes;
use relflow::model::Model;
use relflow::model::fit::Fit;
use relflow::schema::policy::{Reconstruct, Task};
use relflow::schema::rules::Split;
use relflow::schema::{BranchShape, Declaration, Decoder, Node};
use relflow::settings::Options;

/// A few values of a type, and how to declare a field of it.
#[derive(Clone, Debug)]
pub struct Sample {
    /// The field's options.
    pub options: Options,
    /// The Arrow type of its column.
    pub kind: Arrow,
    /// Values as JSON, as Arrow's JSON reader reads them into `kind`. Include a null; the suite
    /// cycles through them for as many rows as it needs.
    pub values: Vec<Value>,
    /// A second field of the type, to train beside the first. `None` declares the first twice.
    pub beside: Option<Box<Sample>>,
}

impl Sample {
    pub fn new(kind: Arrow, values: Vec<Value>) -> Self {
        Self { options: Options::new(), kind, values, beside: None }
    }

    /// The same sample with these options.
    pub fn with(mut self, options: Value) -> Self {
        self.options = options.as_object().cloned().unwrap_or_default();
        self
    }

    /// The same sample with a second field of the type beside it, whose options change the shapes
    /// of its layers or what it computes, with values that suit them. The core batches the two
    /// together unless their layers or [`Field::alike`](leaftypes::Field::alike) tell them apart, and
    /// the suite checks that each predicts as it does in a batch of its own.
    pub fn beside(mut self, other: Sample) -> Self {
        self.beside = Some(Box::new(other));
        self
    }
}

/// Run every check on a type, and name the checks it passed. A check that does not apply, such as
/// those of targets for a type without a head, is left out. The first failure is the error.
pub fn check(kind: &str, sample: &Sample) -> Result<Vec<&'static str>> {
    ensure!(!sample.values.is_empty(), "a sample needs values");
    let declared = leaftypes::find(kind, "")?;
    let described = declared.describe();
    ensure!(described.get("description").is_some(), "the type's settings have no doc comment");
    let options = described.get("properties").and_then(Value::as_object).cloned().unwrap_or_default();
    for (name, option) in &options {
        ensure!(option.get("description").is_some(), "the option '{name}' has no doc comment");
    }
    if let Some(positional) = described.get("positional").and_then(Value::as_str) {
        ensure!(options.contains_key(positional), "'{positional}' may be given in order, and is no option");
    }
    let mut passed = vec!["describes itself and each of its options"];
    declared.check(&sample.options).context("the sample's options do not pass the type's check")?;
    let arrow = declared.arrow(&sample.options);
    ensure!(declared.accepts(&arrow), "arrow() names {arrow}, which accepts() refuses");
    passed.push("accepts the column it names");

    let suite = Suite { kind, sample };
    suite.input().context("as an input at the root")?;
    passed.push("trains and predicts as an input, a row alone as in a batch");
    suite.nested().context("as an input inside a list")?;
    passed.push("trains and predicts inside a list, with empty and missing lists");
    suite.nulls().context("with a column of nothing but nulls")?;
    passed.push("trains on a column of nulls");
    suite.profiles().context("profiled in halves and whole")?;
    passed.push("profiles of halves merge into the profile of the whole");
    passed.push("a profile does not drift from itself");
    suite.pair().context("as two fields of one model")?;
    passed.push("batches two fields of the type together, each predicting as it does alone");
    if suite.dictionary().context("with its column dictionary-encoded")? {
        passed.push("reads a dictionary as its values");
    }
    if suite.target().context("as a target")? {
        passed.push("trains and predicts as a target, a row alone as in a batch");
        passed.push("predicts the same after a round trip through a file");
        passed.push("measures the same in batches of any size");
        suite.reconstructed().context("as a field a task reconstructs")?;
        passed.push("trains with its values hidden, and reconstructs them where a query asks");
    }
    Ok(passed)
}

struct Suite<'a> {
    kind: &'a str,
    sample: &'a Sample,
}

/// How many rows each small model trains on.
const ROWS: usize = 48;

impl Suite<'_> {
    fn leaf(&self, name: &str, target: bool) -> Node {
        let mut field = if target { Node::target(name, self.kind) } else { Node::leaf(name, self.kind) };
        if let Node::Leaf { options, .. } = &mut field {
            options.clone_from(&self.sample.options);
        }
        field
    }

    fn value(&self, row: usize) -> &Value {
        &self.sample.values[row % self.sample.values.len()]
    }

    fn column(&self, name: &str) -> Column {
        Column::new(name, self.sample.kind.clone(), true)
    }

    /// A model that reads one field of the type, `x`.
    fn one(&self) -> Result<Case> {
        Case::new(vec![self.leaf("x", false)], vec![self.column("x")], |row| json!({"x": self.value(row)}))
    }

    fn input(&self) -> Result<()> {
        let case = self.one()?;
        let model = case.trained()?;
        case.alone(&model)?;
        let none = case.predict(&model, &[])?;
        ensure!(none.is_empty(), "an empty batch predicted {} rows", none.len());
        Ok(())
    }

    fn nested(&self) -> Result<()> {
        let items = Node::branch("items", Some(3), vec![self.leaf("x", false)]);
        let item = Column::new("item", Arrow::Struct(vec![self.column("x")].into()), true);
        let case = Case::new(
            vec![items],
            vec![Column::new_list("items", item, true)],
            |row| json!({"items": (0..row % 4).map(|at| json!({"x": self.value(row + at)})).collect::<Vec<_>>()}),
        )?;
        let model = case.trained()?;
        let odd = [json!({"items": []}), json!({"items": null}), json!({"items": [null]})];
        let (alone, beside) = (case.predict(&model, &odd[..1])?, case.predict(&model, &odd)?);
        ensure!(beside.len() == odd.len(), "{} predictions for {} rows", beside.len(), odd.len());
        ensure!(
            agree(&alone[0], &beside[0]),
            "an empty list predicts {} alone, and {} beside missing lists",
            alone[0],
            beside[0]
        );
        Ok(())
    }

    /// A profile does not drift from itself, and profiles of two halves of the rows merge into the
    /// profile of them all, as far as drift can tell, which a model binds to.
    fn profiles(&self) -> Result<()> {
        let case = self.one()?;
        let mut model = Model::new(case.declared.clone())?;
        let profile = |rows: &[Value]| model.profile(&case.source(rows)?, SampleSize::All, 0);
        let whole = profile(&case.rows)?;
        for drifted in whole.drift(&whole)? {
            ensure!(drifted.score == 0.0, "a profile drifts from itself: {drifted:?}");
        }
        let (first, second) = case.rows.split_at(ROWS / 2);
        let mut merged = profile(first)?;
        merged.merge(&profile(second)?)?;
        for (own, theirs) in merged.fields.iter().zip(&whole.fields) {
            let (own, theirs, address) = (own.states, theirs.states, &own.address);
            ensure!(own == theirs, "'{address}' counts {own:?} in halves and {theirs:?} whole");
        }
        for drifted in merged.drift(&whole)? {
            ensure!(drifted.score < 1e-9, "a profile merged of halves drifts from the whole: {drifted:?}");
        }
        model.adopt(merged, 0).context("binding to a merged profile")
    }

    fn nulls(&self) -> Result<()> {
        let mut case = self.one()?;
        let valued = case.rows.clone();
        case.rows.iter_mut().for_each(|row| row["x"] = Value::Null);
        case.predict(&case.trained()?, &valued).context("predicting values after training on none")?;
        Ok(())
    }

    /// Two fields of the type beside a number to predict: the sample's, and the one
    /// [`Sample::beside`] gives, or the sample's again. Fields that share a batch are embedded by the
    /// first of them, so whatever batches the core puts them in, each must predict as it does in a
    /// batch of its own.
    fn pair(&self) -> Result<()> {
        let other = Suite { kind: self.kind, sample: self.sample.beside.as_deref().unwrap_or(self.sample) };
        let fields = vec![self.leaf("a", false), other.leaf("b", false)];
        let case = Case::new(
            fields,
            vec![self.column("a"), other.column("b")],
            |row| json!({"a": self.value(row), "b": other.value(row + 1)}),
        )?;
        let model = case.trained()?;
        let batched = case.predict(&model, &case.rows)?;
        let alone = predictions(&model.alone(&Device::flex())?.run(case.batch(&case.rows)?)?.rows)?;
        for (row, (batched, alone)) in batched.iter().zip(&alone).enumerate() {
            ensure!(
                batched == alone,
                "row {row} predicts {batched} with the two fields batched as the core batches them, and {alone} \
                 with each in a batch of its own. Fields of one batch are embedded by the first of them: say \
                 what else tells them apart in Field::alike"
            );
        }
        Ok(())
    }

    /// Whether the type reads a dictionary of its values, and if it does, that it reads it as them.
    fn dictionary(&self) -> Result<bool> {
        let dictionary = Arrow::Dictionary(Box::new(Arrow::Int32), Box::new(self.sample.kind.clone()));
        if !leaftypes::find(self.kind, "")?.accepts(&dictionary) {
            return Ok(false);
        }
        let case = self.one()?;
        let model = case.trained()?;
        let plain = case.batch(&case.rows)?;
        let mut columns = plain.columns().to_vec();
        columns[0] = cast(&columns[0], &dictionary)?;
        let kinds = Columns::new(vec![Column::new("x", dictionary, true), case.columns[1].clone()]);
        let encoded = RecordBatch::try_new(Arc::new(kinds), columns)?;
        let encoded = predictions(&model.predictor(&Device::flex())?.run(encoded)?.rows)?;
        for (plain, encoded) in case.predict(&model, &case.rows)?.iter().zip(&encoded) {
            ensure!(agree(plain, encoded), "a dictionary predicts {encoded}, and its values {plain}");
        }
        Ok(true)
    }

    /// Whether the type can be a target, and if it can, that it trains, predicts a row the same alone
    /// as in a batch, and predicts the same after a round trip through a file. A number is predicted
    /// beside it, so these hold of every prediction, also for types that write nothing.
    fn target(&self) -> Result<bool> {
        if !leaftypes::find(self.kind, "")?.predicts() {
            return Ok(false);
        }
        let case = Case::new(
            vec![Node::leaf("z", "number"), self.leaf("x", true)],
            vec![Column::new("z", Arrow::Float64, true), self.column("x")],
            |row| json!({"z": -(row as f64), "x": self.value(row)}),
        )?;
        let model = case.trained()?;
        case.alone(&model)?;
        let path = scratch();
        model.save(&path, "")?;
        let loaded = Model::load(&path);
        std::fs::remove_file(&path).ok();
        ensure!(
            case.predict(&loaded?.0, &case.rows)? == case.predict(&model, &case.rows)?,
            "predictions changed after a round trip through a file"
        );
        self.measured(&model, &case.source(&case.rows)?)?;
        Ok(true)
    }

    /// That the type's own metrics of its target come out the same whatever batches the rows come in, as they do when
    /// [`Head::tally`](leaftypes::Head::tally) gives counts and sums, and that their names do not depend on the data.
    fn measured(&self, model: &Model, source: &Source) -> Result<()> {
        let encoder = &model.ready()?.network.encoder;
        let target = encoder.schema.targets().find(|&leaf| encoder.schema.leaves[leaf].name == "x");
        let head = target.and_then(|leaf| encoder.codecs[leaf].head()).context("the target has no head")?;
        let found = |batch_size: usize| -> Result<_> {
            let fit = Fit { batch_size, ..Fit::default() };
            Ok(model.evaluate(source, &fit, Split::Validate)?.metrics)
        };
        let (whole, parts) = (found(ROWS)?, found(7)?);
        for (key, _) in head.metrics(&leaftypes::Sums::default()) {
            let name = format!(".x/validate.{key}");
            let value = |metrics: &[(String, f64)]| {
                let found = metrics.iter().find(|(own, _)| *own == name).map(|(_, value)| *value);
                found.with_context(|| format!("metrics() names '{key}' of no data, and not of some"))
            };
            let (one, other) = (value(&whole)?, value(&parts)?);
            ensure!(
                (one - other).abs() <= 1e-4 * (1.0 + one.abs()) || one.is_nan() && other.is_nan(),
                "'{key}' is {one} in one batch and {other} in batches of 7. Tally counts and sums, not means"
            );
        }
        Ok(())
    }

    /// That a field of the type trains with some of its values hidden at random, and that predictions
    /// reconstruct it where a Boolean column asks, a row alone as in a batch. Only a type with a head
    /// can be reconstructed.
    fn reconstructed(&self) -> Result<()> {
        let mut field = self.leaf("x", false);
        if let Node::Leaf { policy, .. } = &mut field {
            let drawn = Reconstruct { rate: Some(0.5), ..Reconstruct::default() };
            let asked = Reconstruct { query: Some("ask".into()), ..Reconstruct::default() };
            policy.task = vec![Task::Reconstruct(drawn), Task::Reconstruct(asked)];
        }
        let columns =
            vec![Column::new("z", Arrow::Float64, true), self.column("x"), Column::new("ask", Arrow::Boolean, true)];
        let case = Case::new(
            vec![Node::leaf("z", "number"), field],
            columns,
            |row| json!({"z": -(row as f64), "x": self.value(row), "ask": row % 3 == 0}),
        )?;
        case.alone(&case.trained()?)
    }
}

/// A small model to declare, and rows to train it on.
struct Case {
    declared: Declaration,
    columns: Vec<Column>,
    rows: Vec<Value>,
}

impl Case {
    /// These fields and columns, with a number to predict beside them, `y`, and a row for each number below [`ROWS`].
    fn new(mut fields: Vec<Node>, mut columns: Vec<Column>, row: impl Fn(usize) -> Value) -> Result<Self> {
        fields.push(Node::target("y", "number"));
        columns.push(Column::new("y", Arrow::Float64, true));
        let mut rows: Vec<Value> = (0..ROWS).map(row).collect();
        rows.iter_mut().enumerate().for_each(|(at, row)| row["y"] = json!(at as f64));
        let shape = BranchShape { heads: 2, ..BranchShape::default() };
        let decoder = Decoder { heads: 2, expand: 2 };
        let (name, policy) = ("Conformance".into(), Default::default());
        Ok(Self {
            declared: Declaration { name, width: 16, source: None, fields, shape, decoder, policy },
            columns,
            rows,
        })
    }

    /// Read rows as JSON into a batch of the case's columns.
    fn batch(&self, rows: &[Value]) -> Result<RecordBatch> {
        let schema = Arc::new(Columns::new(self.columns.clone()));
        let text: String = rows.iter().map(|row| format!("{row}\n")).collect();
        let mut reader = ReaderBuilder::new(schema.clone()).with_batch_size(ROWS).build(text.as_bytes())?;
        let read = reader.next().transpose().context("the sample's values do not read into its type")?;
        Ok(read.unwrap_or_else(|| RecordBatch::new_empty(schema)))
    }

    fn source(&self, rows: &[Value]) -> Result<Source> {
        let rows = self.batch(rows)?;
        Ok(Source::new(Arc::new(Memory { schema: rows.schema(), batches: vec![rows] })))
    }

    /// The model, after two steps.
    fn trained(&self) -> Result<Model> {
        let mut model = Model::new(self.declared.clone())?;
        let fit = Fit { epochs: 1, steps: Some(2), batch_size: 16, ..Fit::default() };
        model.fit(&self.source(&self.rows)?, None, &fit, &mut ())?;
        Ok(model)
    }

    fn predict(&self, model: &Model, rows: &[Value]) -> Result<Vec<Value>> {
        predictions(&model.predictor(&Device::flex())?.run(self.batch(rows)?)?.rows)
    }

    /// Check that every row is predicted, and that a few predict alone what they predict in a batch of all of them.
    fn alone(&self, model: &Model) -> Result<()> {
        let whole = self.predict(model, &self.rows)?;
        ensure!(whole.len() == ROWS, "{} predictions for {ROWS} rows", whole.len());
        for row in [0, ROWS / 2, ROWS - 1] {
            let (alone, beside) = (&self.predict(model, &self.rows[row..=row])?[0], &whole[row]);
            ensure!(agree(alone, beside), "row {row} predicts {alone} alone and {beside} in a batch");
        }
        Ok(())
    }
}

/// Each row of a prediction as JSON.
fn predictions(batch: &RecordBatch) -> Result<Vec<Value>> {
    let mut writer = ArrayWriter::new(Vec::new());
    writer.write(batch)?;
    writer.finish()?;
    Ok(serde_json::from_slice(&writer.into_inner())?)
}

/// Whether two predictions agree: their numbers within 1e-4 of each other, as those of one row in different batches
/// are, rounded differently, and the rest alike.
fn agree(one: &Value, other: &Value) -> bool {
    match (one, other) {
        (Value::Number(one), Value::Number(other)) => {
            let [one, other] = [one, other].map(|number| number.as_f64().unwrap_or(f64::NAN));
            (one - other).abs() <= 1e-4 * (1.0 + one.abs().max(other.abs()))
        }
        (Value::Array(one), Value::Array(other)) => {
            one.len() == other.len() && one.iter().zip(other).all(|(one, other)| agree(one, other))
        }
        (Value::Object(one), Value::Object(other)) => {
            one.len() == other.len()
                && one.iter().all(|(name, one)| other.get(name).is_some_and(|other| agree(one, other)))
        }
        (one, other) => one == other,
    }
}

/// A file to save a model to for a moment.
fn scratch() -> std::path::PathBuf {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let count = COUNT.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("relflow-conformance-{}-{count}.safetensors", std::process::id()))
}
