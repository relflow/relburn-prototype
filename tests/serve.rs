//! What the server answers, over HTTP as any client sees it. Nothing here knows which framework serves it.
// Its models read the shop's customers, whose fields are Numbers, Categories and Booleans.
#![cfg(feature = "serve")]

mod common;

use anyhow::{Result, bail, ensure};
use arrow::array::{Array, ArrayRef, AsArray, Float64Array, RecordBatch};
use arrow::datatypes::Float32Type;
use arrow::ipc::{reader::StreamReader, writer::StreamWriter};
use burn::tensor::Device;
use common::{customer, customers, declaration, parse, source};
use rand::SeedableRng;
use rand::rngs::StdRng;
use relflow::data::load::BatchStep;
use relflow::data::load::SampleSize;
use relflow::model::Model;
use relflow::serve::workers::{Limits, Pipeline};
use relflow::serve::{Server, ServerOptions};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

const JSON: &str = "application/json";
const ARROW: &str = "application/vnd.apache.arrow.stream";

struct Fixture {
    model: Model,
    pipeline: Pipeline,
}

fn fixture() -> Fixture {
    let mut model = Model::new(declaration()).unwrap();
    model.adopt(model.profile(&source(customers(200, 0)), SampleSize::All, 1).unwrap(), 1).unwrap();
    let predictor = Arc::new(model.predictor(&Device::flex()).unwrap());
    let version = Some("9.9.9".to_string());
    let report = Arc::new(|error| panic!("{error:#}"));
    let pipeline = Pipeline { predictor, before: Vec::new(), after: Vec::new(), retain: Vec::new(), version, report };
    Fixture { model, pipeline }
}

impl Fixture {
    fn serve(&self, limits: Limits, strict: bool) -> Server {
        let options = ServerOptions { address: "127.0.0.1:0".into(), limits, strict, signals: false };
        Server::start(&self.pipeline, self.model.ready().unwrap().columns(), options).unwrap()
    }
}

fn limits(threads: usize, queue: usize) -> Limits {
    Limits { threads, queue }
}

fn rows(count: usize, seed: u64) -> Vec<Value> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..count).map(|_| customer(&mut rng)).collect()
}

/// An answer: its status, its headers by lowercase name, and its body.
struct Answer {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

/// One request on a connection of its own. No content type is sent if `kind` is empty.
fn call(server: SocketAddr, method: &str, path: &str, kind: &str, body: &[u8]) -> Answer {
    let mut client = TcpStream::connect(server).unwrap();
    let kind = if kind.is_empty() { String::new() } else { format!("content-type: {kind}\r\n") };
    let length = body.len();
    write!(
        client,
        "{method} {path} HTTP/1.1\r\nhost: here\r\nconnection: close\r\n{kind}content-length: {length}\r\n\r\n"
    )
    .unwrap();
    client.write_all(body).unwrap();
    let mut answer = Vec::new();
    client.read_to_end(&mut answer).unwrap();
    let end = answer.windows(4).position(|window| window == b"\r\n\r\n").expect("a head");
    let head = String::from_utf8(answer[..end].to_vec()).unwrap();
    let mut lines = head.split("\r\n");
    let status = lines.next().unwrap().split(' ').nth(1).unwrap().parse().unwrap();
    let headers: HashMap<String, String> = lines
        .map(|line| line.split_once(':').unwrap())
        .map(|(name, value)| (name.to_ascii_lowercase(), value.trim().to_string()))
        .collect();
    let body = answer.split_off(end + 4);
    let length: usize = headers.get("content-length").expect(&head).parse().unwrap();
    // An answer to HEAD gives the length of the body it leaves out.
    assert_eq!(body.len(), if method == "HEAD" { 0 } else { length }, "{head}");
    Answer { status, headers, body }
}

fn post(server: SocketAddr, kind: &str, body: impl AsRef<[u8]>) -> Answer {
    call(server, "POST", "/predict", kind, body.as_ref())
}

fn get(server: SocketAddr, path: &str) -> Answer {
    call(server, "GET", path, "", &[])
}

fn ask(server: SocketAddr, body: &Value) -> (u16, Value) {
    let answer = post(server, JSON, body.to_string());
    assert_eq!(answer.headers["content-type"], JSON);
    (answer.status, serde_json::from_slice(&answer.body).unwrap())
}

fn churn(rows: &RecordBatch) -> Vec<f64> {
    let churn = rows.column_by_name("churn").unwrap().as_struct().column_by_name("probability").unwrap().clone();
    churn.as_primitive::<Float32Type>().iter().map(|value| f64::from(value.unwrap())).collect()
}

fn check(answer: &Value, want: f64) {
    let got =
        answer["predictions"]["churn"]["probability"].as_f64().unwrap_or_else(|| panic!("no prediction in {answer}"));
    assert!((got - want).abs() < 1e-5 && answer["error"].is_null(), "{answer}, not {want}");
}

#[test]
fn every_format_gets_the_same_answers() {
    let fixture = fixture();
    let asked = rows(20, 3);
    let batch = parse(common::columns(), &asked);
    let want = fixture.pipeline.predictor.run(batch.clone()).unwrap().rows;
    let truth = churn(&want);
    // Batches of 7 rows, so that a body is split and put together again.
    let server = fixture.serve(limits(3, 64), false);
    let at = server.address;
    for (row, &truth) in asked.iter().zip(&truth) {
        let (status, answer) = ask(at, row);
        assert_eq!(status, 200);
        check(&answer, truth);
    }
    let (status, answer) = ask(at, &json!(asked));
    assert_eq!((status, answer.as_array().unwrap().len()), (200, 20));
    answer.as_array().unwrap().iter().zip(&truth).for_each(|(answer, &truth)| check(answer, truth));
    // Targets inside a branch come back as nested as they went in.
    let late = |answer: &Value| answer["predictions"]["orders"].as_array().map_or(0, Vec::len);
    let orders = |row: &Value| row["orders"].as_array().unwrap().len().min(5);
    answer.as_array().unwrap().iter().zip(&asked).for_each(|(answer, row)| assert_eq!(late(answer), orders(row)));

    let mut writer = StreamWriter::try_new(Vec::new(), batch.schema_ref()).unwrap();
    writer.write(&batch).unwrap();
    let Answer { status, headers, body } = post(at, ARROW, writer.into_inner().unwrap());
    assert_eq!((status, headers["content-type"].as_str()), (200, ARROW));
    assert_eq!(headers["x-relflow-model-version"], "9.9.9");
    let read: Vec<RecordBatch> = StreamReader::try_new(&body[..], None).unwrap().map(Result::unwrap).collect();
    assert_eq!(read[0].schema().metadata()["relflow.model_version"], "9.9.9");
    let found: Vec<f64> = read.iter().flat_map(churn).collect();
    assert!(found.len() == 20 && found.iter().zip(&truth).all(|(a, b)| (a - b).abs() < 1e-5), "{found:?}");
    assert!(read.iter().all(|rows| rows.column_by_name("error").unwrap().null_count() == rows.num_rows()));

    assert_eq!(ask(at, &json!([])), (200, json!([])));
}

#[test]
fn a_bad_row_fails_alone() {
    let fixture = fixture();
    let server = fixture.serve(limits(2, 64), false);
    let at = server.address;
    let body = json!([{"age": 30}, {"age": "old"}, 7, {"age": 40, "orders": null, "new": 1}]);
    let (status, answer) = ask(at, &body);
    assert_eq!(status, 200);
    let failed: Vec<bool> = answer.as_array().unwrap().iter().map(|row| row["predictions"].is_null()).collect();
    assert_eq!(failed, [false, true, true, false]);
    assert_eq!(answer[1]["error"]["status_code"], 422);
    assert!(answer[1]["error"]["message"].as_str().unwrap().contains("old"), "{}", answer[1]);

    let (status, answer) = ask(at, &body[1]);
    assert_eq!((status, answer["error"]["status_code"].as_u64()), (422, Some(422)));
    assert_eq!(post(at, JSON, "{\"age\": 3").status, 400);
    let Answer { status, headers, .. } = post(at, "text/csv", "age\n3");
    assert_eq!(status, 415);
    assert!(headers["accept"].contains(ARROW));
    assert_eq!(post(at, ARROW, "not arrow").status, 400);

    let strict = fixture.serve(limits(2, 64), true);
    let (status, answer) = ask(strict.address, &json!({"age": 40, "ages": 1}));
    assert_eq!(status, 422);
    assert!(answer["error"]["message"].as_str().unwrap().contains("ages"), "{answer}");
}

/// Fails in another way for one row, for two and for three.
struct Broken;

impl BatchStep for Broken {
    fn apply(&self, rows: RecordBatch) -> Result<RecordBatch> {
        match rows.num_rows() {
            1 => bail!("a table is gone"),
            2 => panic!("a table is lost"),
            3 => Ok(rows.slice(0, 1)),
            _ => Ok(rows),
        }
    }
}

#[test]
fn what_fails_in_the_server_is_reported_and_not_told() {
    let mut fixture = fixture();
    let reported = Arc::new(Mutex::new(Vec::new()));
    let reports = reported.clone();
    fixture.pipeline.report = Arc::new(move |error| reports.lock().unwrap().push(format!("{error:#}")));
    fixture.pipeline.after = vec![Arc::new(Broken)];
    let server = fixture.serve(limits(1, 4), false);
    assert!(reported.lock().unwrap().is_empty(), "the rows of the warm-up are nobody's request");
    for (count, why) in [(1, "is gone"), (2, "is lost"), (3, "turned the 3 row(s) of a request into 1")] {
        let (status, answer) = ask(server.address, &json!(vec![json!({"age": 30}); count]));
        assert_eq!((status, &answer["error"]["status_code"]), (500, &json!(500)));
        assert!(!answer.to_string().contains("table") && !answer.to_string().contains("row(s)"), "{answer}");
        let reported = std::mem::take(&mut *reported.lock().unwrap());
        assert!(reported.len() == 1 && reported[0].contains(why), "{reported:?}");
    }
    assert_eq!(ask(server.address, &json!(vec![json!({"age": 30}); 4])).0, 200);
}

/// Holds whoever passes until it is opened, and fails for rows of the age 13.
#[derive(Default)]
struct Gate {
    open: Mutex<bool>,
    opened: Condvar,
    /// Rows of every batch that came.
    seen: Mutex<Vec<usize>>,
}

impl Gate {
    fn open(&self) {
        *self.open.lock().unwrap() = true;
        self.opened.notify_all();
    }

    fn close(&self) {
        *self.open.lock().unwrap() = false;
        self.seen.lock().unwrap().clear();
    }

    fn seen(&self, batches: usize) -> Vec<usize> {
        for _ in 0..500 {
            let seen = self.seen.lock().unwrap().clone();
            if seen.len() >= batches {
                return seen;
            }
            thread::sleep(Duration::from_millis(10));
        }
        panic!("{batches} batches never came");
    }
}

impl BatchStep for Gate {
    fn apply(&self, rows: RecordBatch) -> Result<RecordBatch> {
        self.seen.lock().unwrap().push(rows.num_rows());
        drop(self.opened.wait_while(self.open.lock().unwrap(), |open| !*open).unwrap());
        let ages = rows.column_by_name("age").unwrap().as_primitive::<arrow::datatypes::Float64Type>().clone();
        ensure!(ages.iter().all(|age| age != Some(13.0)), "nobody is 13");
        Ok(rows)
    }
}

fn gated() -> (Fixture, Arc<Gate>) {
    let mut fixture = fixture();
    let gate = Arc::new(Gate::default());
    // Warm-up passes an open gate.
    gate.open();
    fixture.pipeline.before = vec![gate.clone()];
    (fixture, gate)
}

#[test]
fn a_busy_server_lets_some_wait_and_then_turns_away() {
    let (fixture, gate) = gated();
    let server = fixture.serve(limits(1, 4), false);
    let at = server.address;
    gate.close();
    let send = |age: usize| thread::spawn(move || ask(at, &json!({"age": age})));
    let mut sent = vec![send(50)];
    assert_eq!(gate.seen(1), [1]);
    let waiting = || serde_json::from_slice::<Value>(&get(at, "/health").body).unwrap()["waiting"].as_u64().unwrap();
    for (count, age) in [13, 51, 52, 53].into_iter().enumerate() {
        sent.push(send(age));
        while waiting() < count as u64 + 1 {
            thread::sleep(Duration::from_millis(2));
        }
    }
    // One at work and four waiting is all it takes on.
    let Answer { status, headers, .. } = post(at, JSON, "{\"age\": 54}");
    assert_eq!((status, headers["retry-after"].as_str()), (503, "1"));
    gate.open();
    let answers: Vec<(u16, Value)> = sent.into_iter().map(|sent| sent.join().unwrap()).collect();
    assert_eq!(gate.seen(5), [1; 5]);
    let failed: Vec<bool> = answers.iter().map(|(status, _)| *status != 200).collect();
    assert_eq!(failed, [false, true, false, false, false]);
    assert!(answers[1].1["error"]["message"].as_str().unwrap().contains("nobody is 13"), "{}", answers[1].1);
    let alone = fixture.pipeline.predictor.run(parse(common::columns(), &[json!({"age": 52})])).unwrap();
    check(&answers[3].1, churn(&alone.rows)[0]);
}

#[test]
fn what_answers_get_answers_head() {
    let fixture = fixture();
    let server = fixture.serve(limits(2, 64), true);
    for path in ["/health", "/schema", "/openapi.json", "/docs", "/docs/logo.svg"] {
        let whole = get(server.address, path);
        let head = call(server.address, "HEAD", path, "", &[]);
        assert_eq!((head.status, &head.headers["content-length"]), (200, &whole.body.len().to_string()), "{path}");
    }
}

#[test]
fn the_docs_describe_what_the_model_takes_and_gives() {
    let fixture = fixture();
    let server = fixture.serve(limits(2, 64), true);
    let at = server.address;
    let Answer { status, headers, body } = get(at, "/openapi.json");
    assert_eq!((status, headers["content-type"].as_str()), (200, JSON));
    let document: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!((&document["openapi"], &document["info"]["title"]), (&json!("3.1.0"), &json!("Customer")));
    let schemas = &document["components"]["schemas"];
    let names = |schema: &Value| schema["properties"].as_object().unwrap().keys().cloned().collect::<Vec<_>>();
    // A request may hold every column the model reads, nested as it is, and nothing else when strict.
    let asked = rows(1, 5).remove(0);
    let columns = names(&schemas["Record"]);
    assert!(asked.as_object().unwrap().keys().all(|name| columns.contains(name)), "{columns:?}");
    assert_eq!(schemas["Record"]["additionalProperties"], false);
    let items = &schemas["Record"]["properties"]["orders"]["items"]["properties"]["items"]["items"];
    assert_eq!(items["properties"]["price"]["type"], json!(["number", "null"]));
    // Every reference points at a schema the document has.
    let text = document.to_string();
    for name in text.split("#/components/schemas/").skip(1).map(|rest| &rest[..rest.find('"').unwrap()]) {
        assert!(schemas[name].is_object(), "no schema {name}");
    }
    // An answer holds what the document says it does.
    assert_eq!(schemas["RowAnswer"]["required"], json!(["predictions", "error"]));
    let (status, answer) = ask(at, &asked);
    assert_eq!(status, 200);
    let predicted: Vec<String> = answer["predictions"].as_object().unwrap().keys().cloned().collect();
    assert_eq!(predicted, names(&schemas["Predictions"]));
    assert!(schemas["Predictions"]["properties"]["churn"]["properties"]["probability"].is_object());

    // The page needs nothing from outside the server.
    let Answer { status, headers, body } = get(at, "/docs");
    assert_eq!((status, headers["content-type"].as_str()), (200, "text/html; charset=utf-8"));
    let page = String::from_utf8(body).unwrap();
    assert!(page.contains("url: \"openapi.json\"") && !page.contains("//cdn."));
    for file in ["docs/swagger-ui-bundle.js", "docs/swagger-ui.css"] {
        assert!(page.contains(file) && get(at, &format!("/{file}")).status == 200, "{file}");
    }
    // Above the routes stand the model's fields, those of its lists beneath them, and which are predicted.
    let about = document["info"]["description"].as_str().unwrap();
    assert!(about.contains("\n  - `items`: up to ") && about.contains("- `churn`: boolean, **predicted**"), "{about}");
    for picture in ["/docs/logo.svg", "/docs/favicon.svg"] {
        let Answer { status, headers, body } = get(at, picture);
        assert_eq!((status, headers["content-type"].as_str()), (200, "image/svg+xml"));
        assert!(String::from_utf8(body).unwrap().contains("<svg"));
    }
}

struct Double;

impl BatchStep for Double {
    fn apply(&self, rows: RecordBatch) -> Result<RecordBatch> {
        let twice: Float64Array = churn(&rows).into_iter().map(|value| Some(2.0 * value)).collect();
        let ids = rows.column_by_name("who").unwrap().clone();
        Ok(RecordBatch::try_from_iter([("who", ids), ("twice", Arc::new(twice) as ArrayRef)])?)
    }
}

#[test]
fn kept_columns_and_steps_shape_the_answer() {
    let mut fixture = fixture();
    let want = churn(&fixture.pipeline.predictor.run(customers(1, 9)).unwrap().rows)[0];
    fixture.pipeline.retain = vec![("who".into(), "plan".into())];
    fixture.pipeline.after = vec![Arc::new(Double)];
    let server = fixture.serve(limits(2, 64), false);
    let mut asked = rows(1, 9).remove(0);
    asked["plan"] = json!("pro");
    let want = match asked["plan"] == rows(1, 9)[0]["plan"] {
        true => want,
        false => churn(&fixture.pipeline.predictor.run(parse(common::columns(), &[asked.clone()])).unwrap().rows)[0],
    };
    let (status, answer) = ask(server.address, &asked);
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["predictions"]["who"], "pro");
    assert!((answer["predictions"]["twice"].as_f64().unwrap() - 2.0 * want).abs() < 1e-5, "{answer}");
    assert_eq!(answer["predictions"].as_object().unwrap().len(), 2);
    // The document knows the answer's columns from the steps, not from the model alone.
    let document: Value = serde_json::from_slice(&get(server.address, "/openapi.json").body).unwrap();
    let predictions = document["components"]["schemas"]["Predictions"]["properties"].as_object().unwrap();
    assert_eq!(predictions.keys().collect::<Vec<_>>(), ["who", "twice"]);
}

#[test]
fn a_stopped_server_still_answers_what_it_took() {
    let (fixture, gate) = gated();
    let mut server = fixture.serve(limits(2, 8), false);
    gate.close();
    let mut client = TcpStream::connect(server.address).unwrap();
    let body = "{\"age\": 33}";
    let head = "POST /predict HTTP/1.1\r\nhost: here\r\ncontent-type: application/json\r\nconnection: close";
    write!(client, "{head}\r\ncontent-length: {}\r\n\r\n{body}", body.len()).unwrap();
    gate.seen(1);
    let address = server.address;
    let stopping = thread::spawn(move || {
        server.stop().unwrap();
        server
    });
    thread::sleep(Duration::from_millis(50));
    assert!(!stopping.is_finished());
    gate.open();
    let mut answer = String::new();
    client.read_to_string(&mut answer).unwrap();
    assert!(answer.starts_with("HTTP/1.1 200") && answer.contains("\"churn\""), "{answer}");
    assert!(!stopping.join().unwrap().is_running());
    assert!(TcpStream::connect(address).is_err());
}
