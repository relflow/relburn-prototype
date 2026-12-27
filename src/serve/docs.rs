//! The document of the server's routes in OpenAPI, and the page that shows it in Swagger UI.
//!
//! `utoipa` makes the document of the handlers and of what they answer with. The columns of a record and of its
//! predictions differ from model to model, so [`openapi`] adds those when the server starts.

use arrow::datatypes::{DataType as Arrow, Fields};
use std::fmt::Write;
use utoipa::openapi::schema::{
    AdditionalProperties, Array, KnownFormat, ObjectBuilder, Schema, SchemaFormat, SchemaType, Type,
};
use utoipa::openapi::{Info, OpenApi};
use utoipa::{OpenApi as _, ToSchema};

use crate::schema::{Declaration, Node};

/// The page at `/docs`: relflow's bar over Swagger UI, whose own files `utoipa-swagger-ui` brings.
pub const PAGE: &str = include_str!("docs/index.html");
/// relflow's header logo for dark backgrounds, and its favicon (see `docs/README.md`).
pub const LOGO: &str = include_str!("docs/logo.svg");
pub const FAVICON: &str = include_str!("docs/favicon.svg");

/// The routes, for any model.
#[derive(utoipa::OpenApi)]
#[openapi(
    paths(super::predict, super::health, super::schema),
    tags(
        (name = "Predictions", description = "What the model answers"),
        (name = "Server", description = "Whether it is up, and what it reads and writes"),
    ),
)]
struct Document;

/// A record as the model reads it. Any field may be null or left out.
#[derive(ToSchema)]
pub struct Record {}

/// What the model says of a record.
#[derive(ToSchema)]
#[schema(as = Predictions)]
pub struct PredictedRecord {}

/// One of them, or an array.
#[derive(ToSchema)]
#[serde(untagged)]
#[expect(dead_code, reason = "it only describes a body")]
pub enum OneOrArray<T: ToSchema> {
    One(T),
    Many(Vec<T>),
}

/// An Arrow IPC stream.
#[derive(ToSchema)]
#[schema(value_type = String, format = Binary)]
pub struct ArrowStream(());

/// The document of the routes, for one model: what was declared, the version that saved it, the columns of a request,
/// and those of an answer where they are known. Names that are no columns are refused if `strict`.
pub fn openapi(
    declared: &Declaration,
    version: Option<&str>,
    inputs: &Fields,
    predictions: Option<&Fields>,
    strict: bool,
) -> OpenApi {
    let mut document = Document::openapi();
    let mut about = "A relflow model. Its records hold:\n\n".to_string();
    outline(&declared.fields, 0, &mut about);
    document.info = Info::new(declared.name.to_string(), version.map_or_else(crate::version, str::to_string));
    document.info.description = Some(about);
    let schemas = &mut document.components.get_or_insert_default().schemas;
    schemas.insert("Record".into(), record(inputs, strict).build().into());
    if let Some(columns) = predictions {
        schemas.insert("Predictions".into(), record(columns, false).build().into());
    }
    document
}

/// The model's fields as a Markdown list, with the fields of a list of records beneath it.
fn outline(fields: &[Node], depth: usize, out: &mut String) {
    for field in fields {
        let about = match field {
            Node::Leaf { kind, predict: true, .. } => format!("{kind}, **predicted**"),
            Node::Leaf { kind, active: false, .. } => format!("{kind}, not read"),
            Node::Leaf { kind, .. } => kind.clone(),
            Node::Index { .. } => "where the record sits in its list".into(),
            Node::Branch { length: Some(most), .. } => format!("up to {most} records of"),
            Node::Branch { length: None, .. } => "records of".into(),
        };
        let note = field.description().map(|note| format!(" ({note})")).unwrap_or_default();
        let _ = writeln!(out, "{}- `{}`: {about}{note}", "  ".repeat(depth), field.name());
        if let Node::Branch { fields, .. } = field {
            outline(fields, depth + 1, out);
        }
    }
}

/// A record of columns, any of which may be null or left out. A strict one holds no other names.
fn record(fields: &Fields, strict: bool) -> ObjectBuilder {
    let object = ObjectBuilder::new().additional_properties(strict.then_some(AdditionalProperties::FreeForm(false)));
    fields.iter().fold(object, |object, field| object.property(field.name(), column(field.data_type(), strict)))
}

/// The JSON of a column, or null.
fn column(kind: &Arrow, strict: bool) -> Schema {
    let value = |kind: Type, format: Option<KnownFormat>| {
        let object = ObjectBuilder::new().schema_type(SchemaType::from_iter([kind, Type::Null]));
        object.format(format.map(SchemaFormat::KnownFormat)).into()
    };
    match kind {
        Arrow::Boolean => value(Type::Boolean, None),
        kind if kind.is_integer() => value(Type::Integer, None),
        kind if kind.is_floating() || kind.is_decimal() => value(Type::Number, None),
        kind if kind.is_string() => value(Type::String, None),
        Arrow::Date32 | Arrow::Date64 => value(Type::String, Some(KnownFormat::Date)),
        Arrow::Timestamp(..) => value(Type::String, Some(KnownFormat::DateTime)),
        Arrow::Time32(_) | Arrow::Time64(_) => value(Type::String, Some(KnownFormat::Time)),
        Arrow::Dictionary(_, values) => column(values, strict),
        Arrow::List(item) | Arrow::LargeList(item) | Arrow::FixedSizeList(item, _) => {
            Array::new_nullable(column(item.data_type(), strict)).into()
        }
        Arrow::Struct(fields) => {
            record(fields, strict).schema_type(SchemaType::from_iter([Type::Object, Type::Null])).into()
        }
        // Whatever Arrow's JSON reader and writer make of it, such as a duration's count of its unit.
        _ => ObjectBuilder::new().schema_type(SchemaType::AnyValue).into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::{Field as Column, TimeUnit};
    use serde_json::json;
    use std::sync::Arc;

    #[test]
    fn every_column_has_its_type() {
        let order = Arrow::Struct(vec![Column::new("amount", Arrow::Decimal128(9, 2), true)].into());
        let columns = Fields::from(vec![
            Column::new("plan", Arrow::Dictionary(Box::new(Arrow::Int32), Box::new(Arrow::Utf8)), true),
            Column::new("joined", Arrow::Timestamp(TimeUnit::Millisecond, None), true),
            Column::new("orders", Arrow::List(Arc::new(Column::new_list_field(order, true))), true),
        ]);
        let want = json!({
            "type": "object",
            "properties": {
                "plan": {"type": ["string", "null"]},
                "joined": {"type": ["string", "null"], "format": "date-time"},
                "orders": {"type": ["array", "null"], "items": {
                    "type": ["object", "null"],
                    "properties": {"amount": {"type": ["number", "null"]}},
                    "additionalProperties": false,
                }},
            },
            "additionalProperties": false,
        });
        assert_eq!(serde_json::to_value(record(&columns, true).build()).unwrap(), want);
        assert!(!serde_json::to_string(&record(&columns, false).build()).unwrap().contains("additionalProperties"));
    }

    #[test]
    fn the_outline_nests_the_fields_of_lists() {
        let mut tier = Node::leaf("tier", "mypackage.types:Tier");
        if let Node::Leaf { active, description, .. } = &mut tier {
            (*active, *description) = (false, Some("as sold".into()));
        }
        let orders = vec![Node::index("placed", None), Node::leaf("price", "number")];
        let fields = [tier, Node::branch("orders", Some(3), orders), Node::target("churn", "boolean")];
        let mut found = String::new();
        outline(&fields, 0, &mut found);
        let want = [
            "- `tier`: mypackage.types:Tier, not read (as sold)",
            "- `orders`: up to 3 records of",
            "  - `placed`: where the record sits in its list",
            "  - `price`: number",
            "- `churn`: boolean, **predicted**",
        ];
        assert_eq!(found.lines().collect::<Vec<_>>(), want);
    }
}
