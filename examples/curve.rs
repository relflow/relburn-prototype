//! Time one request at a time in process, JSON included: `curve <model.rf> <requests.jsonl> [threads]`.
//!
//! The first five requests warm up. Each other one is timed once. Prints the median and mean in ms.

use anyhow::Result;
use burn::tensor::Device;
use relflow::model::Model;
use relflow::serve::json::{self, JsonReader};
use std::path::Path;
use std::time::Instant;

const WARM: usize = 5;

fn main() -> Result<()> {
    let given: Vec<String> = std::env::args().skip(1).collect();
    let (model, _) = Model::load(Path::new(&given[0]))?;
    let predictor = model.predictor(&Device::flex())?;
    let columns = json::columns(&predictor.encoder, model.ready()?.columns());
    let reader = JsonReader::new(columns, false)?;
    let text = std::fs::read_to_string(&given[1])?;
    let threads = given.get(2).map_or(Ok(1), |count| count.parse())?;
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global()?;
    let mut spent = Vec::new();
    for (at, line) in text.lines().enumerate() {
        let begun = Instant::now();
        let body = reader.read(line.as_bytes())?;
        let predicted = predictor.run(body.batches[0].clone())?;
        anyhow::ensure!(predicted.faults.is_empty(), "request {at} failed: {}", predicted.faults[0].message);
        if at >= WARM {
            spent.push(begun.elapsed().as_secs_f64() * 1e3);
        }
    }
    spent.sort_by(f64::total_cmp);
    let mean = spent.iter().sum::<f64>() / spent.len() as f64;
    println!("{{\"p50\": {:.3}, \"mean\": {mean:.3}, \"requests\": {}}}", spent[spent.len() / 2], spent.len());
    Ok(())
}
