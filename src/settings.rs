//! Settings that callers give by name: the options of a data type, how to train, what a task asks.
//!
//! A struct of settings is an ordinary serde struct with two derives more. [`Validate`] checks the limits of its
//! numbers, and [`JsonSchema`] says what its settings are: their types, defaults and doc comments. Python builds its
//! classes from these schemas, so a new setting needs no Python of its own.
//!
//! ```
//! use relflow::settings::{JsonSchema, Validate, parse, schema};
//! use serde::Deserialize;
//! use serde_json::json;
//!
//! /// Readings of a dial, scored by how far they are off.
//! #[derive(Deserialize, JsonSchema, Validate)]
//! #[serde(deny_unknown_fields)]
//! #[garde(allow_unvalidated)]
//! struct Settings {
//!     /// How many marks the dial has.
//!     #[garde(range(min = 1))]
//!     marks: usize,
//!     /// Whether the dial turns past its last mark to its first.
//!     #[serde(default)]
//!     wraps: bool,
//! }
//!
//! let described = schema::<Settings>();
//! assert_eq!(described.pointer("/properties/marks/minimum"), Some(&json!(1)));
//! assert_eq!(described.pointer("/properties/wraps/default"), Some(&json!(false)));
//!
//! let read = |given: serde_json::Value| parse::<Settings>(given.as_object().unwrap());
//! assert_eq!(read(json!({"marks": 12})).unwrap().marks, 12);
//! assert_eq!(read(json!({"marks": 0})).err().unwrap().to_string(), "marks: lower than 1, got 0");
//! let wrong = read(json!({"marks": "twelve"})).err().unwrap();
//! assert_eq!(wrong.to_string(), "marks: invalid type: string \"twelve\", expected usize");
//! ```

use anyhow::{Result, anyhow};
pub use garde::Validate;
pub use garde::error::Error as Invalid;
use garde::rules::length::HasSimpleLength;
use schemars::generate::SchemaSettings;
pub use schemars::{JsonSchema, Schema};
use schemars::{SchemaGenerator, json_schema};
use serde::de::{DeserializeOwned, Error as _};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::borrow::Cow;
use std::ops::Deref;

use crate::query;

/// Settings by name, as a declaration or another language gives them.
pub type Options = serde_json::Map<String, Value>;

/// Read settings and check their limits. An error starts with the name of the setting that is wrong, and says which number
/// was given for it.
pub fn parse<T: DeserializeOwned + Validate<Context = ()>>(options: &Options) -> Result<T> {
    let settings: T = serde_path_to_error::deserialize(options)?;
    let Err(report) = settings.validate() else { return Ok(settings) };
    let given = Value::Object(options.clone());
    let told = report.iter().map(|(name, why)| {
        // What is called `betas[0]` is at `/betas/0`.
        let place = format!("/{name}").replace(['.', '['], "/").replace(']', "");
        match given.pointer(&place) {
            Some(Value::Number(number)) => format!("{name}: {why}, got {number}"),
            _ => format!("{name}: {why}"),
        }
    });
    Err(anyhow!(told.collect::<Vec<_>>().join("\n")))
}

/// Check the limits of settings that a program made itself.
pub fn check(settings: &impl Validate<Context = ()>) -> Result<()> {
    settings.validate().map_err(|report| anyhow!("{}", report.to_string().trim_end()))
}

/// Whether [`parse`] refused a setting for its type, such as text for a number, rather than for its value. Serde tells
/// the two apart in words alone.
pub fn mistyped(error: &(dyn std::error::Error + 'static)) -> bool {
    let error = error.downcast_ref::<serde_path_to_error::Error<serde_json::Error>>();
    error.is_some_and(|error| error.inner().to_string().starts_with("invalid type"))
}

/// What a struct of settings says of itself, as a JSON Schema without references.
pub fn schema<T: JsonSchema>() -> Schema {
    let inline = SchemaSettings::default().with(|settings| {
        settings.inline_subschemas = true;
        settings.meta_schema = None;
    });
    inline.into_generator().into_root_schema_for::<T>()
}

/// For `#[garde(custom(below_one))]`: a share that leaves something, such as the chance of hiding a value.
pub fn below_one(value: &f64, _: &()) -> garde::Result {
    if *value < 1.0 { Ok(()) } else { Err(Invalid::new("must be below 1")) }
}

/// For `#[garde(custom(above_zero))]`: a number of something there has to be some of.
pub fn above_zero(value: &f64, _: &()) -> garde::Result {
    if *value > 0.0 { Ok(()) } else { Err(Invalid::new("must be above 0")) }
}

/// For `#[garde(custom(names))]`: names of which none is empty and none comes twice.
pub fn names(names: &[String], _: &()) -> garde::Result {
    for (at, name) in names.iter().enumerate() {
        if name.is_empty() {
            return Err(Invalid::new("holds an empty name"));
        }
        if names[..at].contains(name) {
            return Err(Invalid::new(format!("names '{name}' twice")));
        }
    }
    Ok(())
}

/// For `#[garde(custom(readable(Query::parse)))]`: text that this reads as a query.
pub fn readable<T>(read: fn(&str) -> Result<T>) -> impl FnOnce(&String, &()) -> garde::Result {
    move |written, _| read(written).map(drop).map_err(|why| Invalid::new(query::refusal(written, &why)))
}

/// For `#[garde(custom(needs(self.path.is_some(), "a path")))]`: a setting that means nothing without another.
pub fn needs<T: Default + PartialEq>(met: bool, what: &str) -> impl FnOnce(&T, &()) -> garde::Result {
    move |given, _| if met || *given == T::default() { Ok(()) } else { Err(Invalid::new(format!("needs {what}"))) }
}

/// A list that callers may also give as its only item.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OneOrMany<T>(pub Vec<T>);

impl<T> Default for OneOrMany<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T> Deref for OneOrMany<T> {
    type Target = Vec<T>;

    fn deref(&self) -> &Vec<T> {
        &self.0
    }
}

impl<T> HasSimpleLength for OneOrMany<T> {
    fn length(&self) -> usize {
        self.0.len()
    }
}

impl<'de, T: DeserializeOwned> Deserialize<'de> for OneOrMany<T> {
    fn deserialize<D: Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        let items = match Value::deserialize(from)? {
            Value::Array(items) => items,
            item => vec![item],
        };
        items.into_iter().map(T::deserialize).collect::<Result<_, _>>().map(Self).map_err(D::Error::custom)
    }
}

impl<T: JsonSchema> JsonSchema for OneOrMany<T> {
    fn schema_name() -> Cow<'static, str> {
        format!("OneOrMany{}", T::schema_name()).into()
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let item = generator.subschema_for::<T>();
        json_schema!({"anyOf": [item, {"type": "array", "items": item}]})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[derive(Debug, Default, Deserialize, JsonSchema, Validate)]
    #[serde(default, deny_unknown_fields)]
    #[garde(allow_unvalidated)]
    struct Given {
        /// Names.
        #[garde(custom(names))]
        several: OneOrMany<String>,
        #[garde(inner(custom(above_zero), custom(below_one)))]
        share: Option<f64>,
        #[garde(custom(needs(self.share.is_some(), "a share")))]
        half: bool,
    }

    #[test]
    fn one_item_is_a_list_of_it() {
        let several = |given: Value| parse::<Given>(given.as_object().unwrap()).unwrap().several.0;
        assert_eq!(several(json!({"several": "a"})), ["a"]);
        assert_eq!(several(json!({"several": ["a", "b"]})), ["a", "b"]);
        let described = schema::<Given>();
        let ways = json!([{"type": "string"}, {"type": "array", "items": {"type": "string"}}]);
        assert_eq!(described.pointer("/properties/several/anyOf"), Some(&ways));
    }

    #[test]
    fn an_error_names_the_setting_and_a_wrong_type_is_told_from_a_wrong_value() {
        for (given, why, wrong_type) in [
            (json!({"several": ["a", ""]}), "several: holds an empty name", false),
            (json!({"several": ["a", "a"]}), "several: names 'a' twice", false),
            (json!({"share": 1}), "share: must be below 1, got 1", false),
            (json!({"share": 0.0}), "share: must be above 0, got 0.0", false),
            (json!({"half": true}), "half: needs a share", false),
            (json!({"half": 1}), "half: invalid type: integer `1`, expected a boolean", true),
            (json!({"several": 3}), "several: invalid type: integer `3`, expected a string", true),
            (json!({"colour": 1}), "colour: unknown field `colour`, expected one of `several`, `share`, `half`", false),
        ] {
            let error = parse::<Given>(given.as_object().unwrap()).unwrap_err();
            assert_eq!((error.to_string().as_str(), error.chain().any(mistyped)), (why, wrong_type));
        }
    }
}
