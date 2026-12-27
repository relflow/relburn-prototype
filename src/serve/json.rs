//! JSON bodies as record batches, and predictions as JSON.

use actix_web::http::StatusCode;
use anyhow::{Context, Result};
use arrow::array::RecordBatch;
use arrow::datatypes::{DataType as Arrow, Field, FieldRef, Fields, Schema as Columns, SchemaRef};
use arrow::error::ArrowError;
use arrow::json::reader::ReaderBuilder;
use arrow::json::writer::{LineDelimited, WriterBuilder};
use hashbrown::HashMap;
use serde::Serialize;
use serde_json::value::RawValue;
use std::sync::Arc;
use utoipa::ToSchema;

use crate::data::encode::BatchEncoder;
use crate::model::predict::Predicted;
use crate::serve::docs::PredictedRecord;

/// Reads JSON objects into the columns the model was trained on.
pub struct JsonReader {
    columns: SchemaRef,
    /// Refuse names that are no columns instead of ignoring them.
    strict: bool,
}

/// The rows of one body, in order.
#[derive(Debug, Default)]
pub struct Body {
    pub batches: Vec<RecordBatch>,
    /// Rows that could not be read, with why. They are in no batch.
    pub bad: Vec<(usize, String)>,
    /// The body was one object instead of an array.
    pub single: bool,
}

impl JsonReader {
    pub fn new(columns: SchemaRef, strict: bool) -> Result<Self> {
        let reader = Self { columns, strict };
        reader.decode(b"[]").context("the columns the model was trained on cannot be read from JSON")?;
        Ok(reader)
    }

    /// Read an object, or an array of them. Fails if the body is no JSON at all.
    pub fn read(&self, body: &[u8]) -> Result<Body> {
        let single = !body.trim_ascii_start().starts_with(b"[");
        if let Ok(batches) = self.decode(body)
            && (!single || batches.iter().map(RecordBatch::num_rows).sum::<usize>() == 1)
        {
            return Ok(Body { batches, bad: Vec::new(), single });
        }
        // Something is wrong somewhere. Take the rows one at a time to tell which.
        let rows: Vec<&RawValue> =
            if single { vec![serde_json::from_slice(body)?] } else { serde_json::from_slice(body)? };
        let (mut good, mut bad) = (Vec::with_capacity(body.len()), Vec::new());
        for (at, row) in rows.iter().enumerate() {
            let text = row.get().as_bytes();
            let read = if text.starts_with(b"{") {
                self.decode(text).map_err(|error| error.to_string())
            } else {
                Err("a row must be a JSON object".to_string())
            };
            match read {
                Ok(_) => good.extend_from_slice(text),
                Err(why) => bad.push((at, why)),
            }
        }
        Ok(Body { batches: self.decode(&good)?, bad, single })
    }

    fn decode(&self, text: &[u8]) -> Result<Vec<RecordBatch>, ArrowError> {
        let reader = ReaderBuilder::new(self.columns.clone())
            .with_strict_mode(self.strict)
            .with_coerce_primitive(true)
            .with_flatten(true);
        reader.build(text)?.collect()
    }
}

/// Columns to read JSON into, given those the model was trained on.
///
/// Numbers that were whole in training need not stay so, and text fields take anything that has a
/// text. Every other column keeps its type, so dates and times are read from their usual notation.
pub fn columns(encoder: &BatchEncoder, trained: &Columns) -> SchemaRef {
    let leaves = encoder.schema.leaves.iter().zip(&encoder.types).enumerate();
    let wanted = leaves.flat_map(|(leaf, (node, kind))| {
        let arrow = kind.arrow(&node.options);
        encoder.schema.columns(leaf, false).map(move |address| (address, arrow.clone())).collect::<Vec<_>>()
    });
    Arc::new(Columns::new(readable(trained.fields(), "", &wanted.collect())))
}

/// The same columns for rows that pass through steps first. Steps see the types they were trained on.
pub fn raw(trained: &Columns) -> SchemaRef {
    Arc::new(Columns::new(readable(trained.fields(), "", &HashMap::new())))
}

/// The fields of a record at the address `above`, each of a type that JSON is read into: the one a leaf wants at its
/// address, as far as JSON can tell them apart, and otherwise its own.
fn readable(fields: &Fields, above: &str, wanted: &HashMap<String, Arrow>) -> Fields {
    let field = |field: &FieldRef| {
        let address = format!("{above}/{}", field.name());
        Field::new(field.name(), readable_type(field.data_type(), &address, wanted), true)
    };
    fields.iter().map(field).collect()
}

fn readable_type(kind: &Arrow, address: &str, wanted: &HashMap<String, Arrow>) -> Arrow {
    let inside =
        |item: &FieldRef| Arc::new(Field::new(item.name(), readable_type(item.data_type(), address, wanted), true));
    match (kind, wanted.get(address)) {
        (Arrow::Dictionary(_, values), _) => readable_type(values, address, wanted),
        (Arrow::Null, Some(want)) => want.clone(),
        (kind, Some(want)) if want.is_floating() && (kind.is_integer() || kind.is_decimal()) => want.clone(),
        // A field that reads elements of a list, or members of its records, says what those are and not the list.
        (kind, Some(want)) if want.is_string() && !kind.is_nested() => want.clone(),
        (Arrow::Struct(fields), _) => Arrow::Struct(readable(fields, address, wanted)),
        (Arrow::List(item) | Arrow::ListView(item), _) => Arrow::List(inside(item)),
        (Arrow::LargeList(item) | Arrow::LargeListView(item), _) => Arrow::LargeList(inside(item)),
        (Arrow::FixedSizeList(item, size), _) => Arrow::FixedSizeList(inside(item), *size),
        _ => kind.clone(),
    }
}

/// The answer to one record: its predictions, or why there are none.
#[derive(Debug, Serialize, ToSchema)]
pub struct RowAnswer {
    #[schema(required, value_type = Option<PredictedRecord>)]
    predictions: Option<Box<RawValue>>,
    #[schema(required)]
    pub error: Option<ErrorDetail>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ErrorDetail {
    status_code: u16,
    message: String,
}

impl RowAnswer {
    /// The answer to a record that gets no predictions.
    pub fn refused(status: StatusCode, message: impl Into<String>) -> Self {
        Self { predictions: None, error: Some(ErrorDetail { status_code: status.as_u16(), message: message.into() }) }
    }
}

/// The answers to a batch, one for each of its rows.
pub fn answers(predicted: &Predicted) -> Result<Vec<RowAnswer>> {
    let mut writer = WriterBuilder::new().with_explicit_nulls(true).build::<_, LineDelimited>(Vec::new());
    writer.write(&predicted.rows)?;
    writer.finish()?;
    let text = String::from_utf8(writer.into_inner())?;
    let answer = |row: &str| Ok(RowAnswer { predictions: Some(RawValue::from_string(row.into())?), error: None });
    let mut answers = text.lines().map(answer).collect::<Result<Vec<_>>>()?;
    // Of several faults in a row, the first is told.
    for fault in predicted.faults.iter().rev() {
        answers[fault.row] = RowAnswer::refused(StatusCode::UNPROCESSABLE_ENTITY, &fault.message);
    }
    Ok(answers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::frame::Fault;
    use arrow::array::{Array, AsArray};
    use arrow::datatypes::Float64Type;
    use serde_json::json;

    fn reader(strict: bool) -> JsonReader {
        let order = Arrow::Struct(vec![Field::new("amount", Arrow::Float64, true)].into());
        let columns = Columns::new(vec![
            Field::new("age", Arrow::Float64, true),
            Field::new("encoder", Arrow::Utf8, true),
            Field::new("at", Arrow::Timestamp(arrow::datatypes::TimeUnit::Millisecond, None), true),
            Field::new("orders", Arrow::List(Arc::new(Field::new_list_field(order, true))), true),
        ]);
        JsonReader::new(Arc::new(columns), strict).unwrap()
    }

    #[test]
    fn objects_and_arrays_are_read() {
        let body =
            reader(false).read(br#" {"age": 3, "encoder": 7, "at": "2026-01-02T03:04:05", "other": []}"#).unwrap();
        assert!(body.single && body.bad.is_empty());
        let rows = &body.batches[0];
        assert_eq!(rows.num_rows(), 1);
        assert_eq!(rows.column(0).as_primitive::<Float64Type>().value(0), 3.0);
        assert_eq!(rows.column(1).as_string::<i32>().value(0), "7");
        assert!(!rows.column(2).is_null(0) && rows.column(3).is_null(0));
        let body = reader(false).read(br#"[{"age": 1}, {"age": 2}, {}]"#).unwrap();
        assert!(!body.single);
        assert_eq!(body.batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
        assert!(reader(false).read(b"[]").unwrap().batches.is_empty());
    }

    #[test]
    fn a_bad_row_is_found_among_good_ones() {
        let reader = reader(false);
        let text = br#"[{"age": 1}, {"orders": [{"amount": "much"}]}, 5, {"age": "4"}]"#;
        let body = reader.read(text).unwrap();
        assert_eq!(body.bad.iter().map(|(at, _)| *at).collect::<Vec<_>>(), [1, 2]);
        assert!(body.bad[0].1.contains("amount") && body.bad[0].1.contains("much"), "{}", body.bad[0].1);
        let ages = body.batches[0].column(0).as_primitive::<Float64Type>();
        assert_eq!(ages.values(), &[1.0, 4.0]);
        assert!(reader.read(b"{\"age\": ").is_err());
        assert!(reader.read(b"").is_err());
    }

    #[test]
    fn unknown_names_are_refused_if_asked() {
        let body = reader(true).read(br#"[{"age": 1}, {"aeg": 1}]"#).unwrap();
        assert_eq!(body.bad.len(), 1);
        assert!(body.bad[0].1.contains("aeg"), "{}", body.bad[0].1);
    }

    #[test]
    fn every_row_gets_an_answer() {
        let body = reader(false).read(br#"[{"age": 1, "encoder": "no \"object\"\n"}, {"age": 2}]"#).unwrap();
        let rows = body.batches[0].project(&[0, 1]).unwrap();
        let fault = |message: &str| Fault { row: 1, message: message.into() };
        let predicted = Predicted { rows, faults: vec![fault("odd"), fault("odder")] };
        let found = serde_json::to_value(answers(&predicted).unwrap()).unwrap();
        let want = json!([
            {"predictions": {"age": 1.0, "encoder": "no \"object\"\n"}, "error": null},
            {"predictions": null, "error": {"status_code": 422, "message": "odd"}},
        ]);
        assert_eq!(found, want);
    }
}
