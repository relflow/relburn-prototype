//! What each type's head measures, against relflow 0.7's own numbers.

use anyhow::{Context, Result, ensure};
use arrow::array::{Array, ArrayRef, Float64Array, RecordBatch};
use arrow::datatypes::{DataType as Arrow, Field, Schema};
use arrow::json::ReaderBuilder;
use burn::tensor::{Device, Tensor, TensorData};
use relflow::leaftypes::{self, Cells, Column, Options, Sums};
use relflow::nn::cells::{Bundle, Contents};
use relflow::nn::weights::Weights;
use relflow::tensors::Bounds;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Truths and outputs of two batches of every type, and what a validation pass of relflow measures of them.
/// `tests/python/test_metrics.py` wrote them, and checks that relflow still gives them.
const FIXTURE: &str = include_str!("fixtures/metrics.json");

#[derive(Deserialize)]
struct Case {
    #[serde(rename = "type")]
    kind: String,
    arrow: String,
    options: Options,
    learned: Value,
    batches: Vec<Batch>,
    /// `None` is NaN.
    metrics: BTreeMap<String, Option<f64>>,
}

#[derive(Deserialize)]
struct Batch {
    rows: Vec<Value>,
    outputs: BTreeMap<String, Vec<Vec<f32>>>,
}

fn column(rows: &[Value], arrow: &str) -> Result<ArrayRef> {
    let list = |item: Arrow| Arrow::List(Arc::new(Field::new_list_field(item, true)));
    let kind = match arrow {
        // JSON has no NaN and no infinity, so the fixture writes them as text.
        "float64" => {
            let number = |row: &Value| row.as_f64().or_else(|| row.as_str().and_then(|text| text.parse().ok()));
            return Ok(Arc::new(rows.iter().map(number).collect::<Float64Array>()));
        }
        "int64" => Arrow::Int64,
        "date32" => Arrow::Int32,
        "bool" => Arrow::Boolean,
        "utf8" => Arrow::Utf8,
        "list<float64>" => list(Arrow::Float64),
        "list<utf8>" => list(Arrow::Utf8),
        other => anyhow::bail!("no column of {other}"),
    };
    let schema = Arc::new(Schema::new(vec![Field::new("x", kind, true)]));
    let text: String = rows.iter().map(|row| format!("{}\n", json!({"x": row}))).collect();
    let mut reader = ReaderBuilder::new(schema).with_batch_size(rows.len()).build(text.as_bytes())?;
    let batch: RecordBatch = reader.next().context("no rows")??;
    let array = batch.column(0).clone();
    Ok(if arrow == "date32" { arrow::compute::cast(&array, &Arrow::Date32)? } else { array })
}

/// What a pass over the batches of a case measures, with the mean of its batches' content losses.
fn measured(case: &Case) -> Result<BTreeMap<String, f64>> {
    let codec = leaftypes::find(&case.kind, "")?.bind(&case.options, &case.learned, 8)?;
    let head = codec.head().context("a target has a head")?;
    let device = Device::flex();
    let weights = Weights::new(&Vec::new(), &device);
    let bundle = Bundle::default();
    let (mut sums, mut means) = (Sums::default(), Vec::new());
    for batch in &case.batches {
        let array = column(&batch.rows, &case.arrow)?;
        let present: Vec<u32> = (0..array.len() as u32).filter(|&row| array.is_valid(row as usize)).collect();
        let values = arrow::compute::filter(&array, &arrow::compute::is_not_null(&array)?)?;
        let truth = head.truth(&Column::new("/x", &[values]))?;
        ensure!(truth.faults.is_empty(), "{:?}", truth.faults);
        let covered = truth.cells.unwrap_or_else(|| (0..present.len() as u32).collect());
        let contents = Contents::new(truth.content, &device);
        let bounds = Bounds::one(covered.len());
        let cells = Cells { weights: &weights, bundle: &bundle, bounds: &bounds, contents: &contents };
        ensure!(batch.outputs.len() == 1, "a head answers with one tensor");
        let rows =
            batch.outputs.values().flat_map(|rows| covered.iter().map(|&cell| &rows[present[cell as usize] as usize]));
        let rows: Vec<f32> = rows.flatten().copied().collect();
        let width = rows.len() / covered.len();
        let answer = Tensor::<2>::from_data(TensorData::new(rows, [covered.len(), width]), &device);
        let loss = f64::from(head.loss(&cells, answer.clone())?.into_scalar::<f32>());
        let tally = head.tally(&cells, answer)?.context("the head tallies nothing")?;
        let tally: Vec<f32> = tally.into_data().try_into_vec().expect("float32 tallies");
        sums.valued += (present.len() - truth.others.len() - truth.nulls.len()) as f64;
        sums.cells += covered.len() as f64;
        sums.loss += loss * covered.len() as f64;
        sums.tally.resize(tally.len(), 0.0);
        sums.tally.iter_mut().zip(tally).for_each(|(sum, more)| *sum += f64::from(more));
        means.push(loss);
    }
    let mean = means.iter().sum::<f64>() / means.len() as f64;
    let mut found = BTreeMap::from([("loss.content".to_string(), mean)]);
    found.extend(head.metrics(&sums));
    Ok(found)
}

#[test]
fn metrics_are_relflows() {
    #[derive(Deserialize)]
    struct Fixture {
        cases: Vec<Case>,
    }
    let Fixture { cases } = serde_json::from_str(FIXTURE).unwrap();
    let (mut compared, mut differ) = (0, Vec::new());
    for case in cases.iter().filter(|case| leaftypes::find(&case.kind, "").is_ok()) {
        let ours = measured(case).with_context(|| case.kind.clone()).unwrap();
        assert_eq!(ours.keys().collect::<Vec<_>>(), case.metrics.keys().collect::<Vec<_>>(), "{}", case.kind);
        for (name, theirs) in &case.metrics {
            // The loss weighs a rare answer up. relflow's logit has these weights in it and ours is that of the true
            // chance, so on one logit the two losses differ. A test of its own holds a Boolean's loss.
            if (&*case.kind, &**name) == ("boolean", "loss.content") {
                continue;
            }
            compared += 1;
            let (ours, theirs) = (ours[name], theirs.unwrap_or(f64::NAN));
            let alike = (ours - theirs).abs() <= 1e-5 * theirs.abs() + 1e-7 || ours.is_nan() && theirs.is_nan();
            if !alike {
                differ.push(format!("{} {}: relflow {theirs}, ours {ours}", case.kind, name));
            }
        }
    }
    eprintln!("{compared} metrics compared, {} differ", differ.len());
    assert!(differ.is_empty(), "{} of {compared} metrics differ: {differ:#?}", differ.len());
}

/// AUROC is read off a histogram. Exact ranks give this.
#[test]
fn auroc_off_a_histogram_is_within_a_hair_of_exact() {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use rand_distr::{Distribution, Normal};

    let codec = leaftypes::find("boolean", "").unwrap().bind(&Options::new(), &json!({"counts": [1, 1]}), 8).unwrap();
    let head = codec.head().unwrap();
    let device = Device::flex();
    let weights = Weights::new(&Vec::new(), &device);
    let bundle = Bundle::default();
    // Balanced and rare answers, logits far apart and all but the same.
    for (share, gap, spread) in
        [(0.5, 1.0, 1.0), (0.01, 0.8, 0.5), (0.3, 0.1, 0.05), (0.01, 0.02, 0.02), (0.2, 4.0, 6.0)]
    {
        let mut rng = StdRng::seed_from_u64(7);
        let noise = Normal::new(0.0, spread).unwrap();
        let cells: Vec<(bool, f32)> = (0..40_000)
            .map(|_| {
                let yes = rng.random_bool(share);
                (yes, (f64::ln(share / (1.0 - share)) + gap * f64::from(u8::from(yes)) + noise.sample(&mut rng)) as f32)
            })
            .collect();
        let mut ranked = cells.clone();
        ranked.sort_by(|left, right| left.1.total_cmp(&right.1));
        let (mut below, mut won) = (0.0, 0.0);
        for &(yes, _) in &ranked {
            if yes { won += below } else { below += 1.0 }
        }
        let exact = won / (below * (cells.len() as f64 - below));

        let array: ArrayRef = Arc::new(cells.iter().map(|cell| Some(cell.0)).collect::<arrow::array::BooleanArray>());
        let contents = Contents::new(head.truth(&Column::new("/x", &[array])).unwrap().content, &device);
        let bounds = Bounds::one(cells.len());
        let logits: Vec<f32> = cells.iter().map(|cell| cell.1).collect();
        let logits = Tensor::<2>::from_data(TensorData::new(logits, [cells.len(), 1]), &device);
        let cells = Cells { weights: &weights, bundle: &bundle, bounds: &bounds, contents: &contents };
        let tally = head.tally(&cells, logits).unwrap().unwrap();
        let tally = tally.into_data().try_into_vec::<f32>().unwrap().into_iter().map(f64::from).collect();
        let sums = Sums { valued: 40_000.0, cells: 40_000.0, loss: 0.0, tally };
        let found = head.metrics(&sums).into_iter().find(|(name, _)| name == "auc.content").unwrap().1;
        assert!((found - exact).abs() < 1e-4, "share {share}, gap {gap}, spread {spread}: {found}, exactly {exact}");
    }
}
