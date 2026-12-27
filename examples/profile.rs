//! Predict one request at a time in process, for profilers: `profile <model.rf> <requests.jsonl> <seconds>`.

use anyhow::Result;
use burn::tensor::Device;
use relflow::model::Model;
use relflow::serve::json::{self, JsonReader};
use std::path::Path;
use std::time::{Duration, Instant};

fn main() -> Result<()> {
    let given: Vec<String> = std::env::args().skip(1).collect();
    let (model, _) = Model::load(Path::new(&given[0]))?;
    let predictor = model.predictor(&Device::flex())?;
    let columns = json::columns(&predictor.encoder, model.ready()?.columns());
    let reader = JsonReader::new(columns, false)?;
    let text = std::fs::read_to_string(&given[1])?;
    let length = Duration::from_secs_f64(given[2].parse()?);
    let (mut count, start) = (0, Instant::now());
    let mut spent = [Duration::ZERO; 2];
    while start.elapsed() < length {
        for line in text.lines() {
            let begun = Instant::now();
            let body = reader.read(line.as_bytes())?;
            let read = Instant::now();
            predictor.run(body.batches[0].clone())?;
            spent[0] += read - begun;
            spent[1] += read.elapsed();
            count += 1;
        }
    }
    let each = |spent: Duration| spent.as_secs_f64() * 1e6 / f64::from(count);
    println!("{count} requests: {:.1} us to read JSON, {:.1} us to predict", each(spent[0]), each(spent[1]));
    Ok(())
}
