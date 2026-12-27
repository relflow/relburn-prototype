//! The query language: a path from a record to what a field reads, such as `../orders[-1].total` or
//! `/customers/["display name"]`. [`Query::parse`] reads one, whose grammar is in `query.pest`, and [`Path::read`]
//! reads the data, cast to [`plain`] types first.
//!
//! A query has an optional scope, a first member and any number of steps:
//! - the scope is `../`, once or more, or `/` and branch names each followed by `/`;
//! - the first member is a name or a quoted name, `["any name"]`;
//! - a step is `.name`, `["name"]`, `[integer]`, `[true]` or `[false]`, `[*]`, or `[start:stop]`.
//!
//! What a bracket's literal means waits for the Arrow type it meets: a member of a struct, an element of a list or
//! a key of a map.

mod parse;
mod run;

pub use run::{Missing, Projection};

use std::sync::Arc;

use arrow::array::{Array, ArrayRef};
use arrow::compute::cast;
use arrow::datatypes::{DataType as Arrow, FieldRef};
use arrow::error::ArrowError;

/// A query as written, parsed: whose record it starts from, and its path.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Query {
    /// As written, scope included.
    pub written: String,
    pub scope: Scope,
    pub path: Path,
}

/// Whose record a query starts from.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Scope {
    /// `../`, this many times: the record of the branch this many levels up. 0 is the field's own record.
    Up(usize),
    /// `/a/b/`: the root's record, then these branches by name. `/x` starts from the root.
    Absolute(Vec<String>),
}

/// The part of a query after its scope.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Path {
    /// As written, as messages quote it.
    pub text: String,
    pub steps: Vec<PathStep>,
}

/// One step of a path, with the text that wrote it, as messages quote it: `name`, `["a b"]`, `[-1]`, `[*]`, `[1:]`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PathStep {
    pub kind: StepKind,
    pub segment: String,
}

impl Path {
    /// The path to the member called `name`, whatever it holds.
    pub fn named(name: &str) -> Self {
        let segment = member(name);
        Self { text: segment.clone(), steps: vec![PathStep { kind: StepKind::Member(name.into()), segment }] }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum StepKind {
    /// A member by name: the first name, or `.name`.
    Member(String),
    /// What a bracket holds. The type it meets decides what it reads: a member, an element or a map's key.
    Literal(Atom),
    /// `[*]`: every element of a list.
    Traverse,
    /// `[start:stop]`: the elements Python's slice takes, without a step.
    Slice { start: Option<i64>, stop: Option<i64> },
}

/// A bracket's literal.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Atom {
    Text(String),
    Integer(i64),
    Boolean(bool),
}

/// An array as queries read it, with one kind of list at any depth, Arrow's plain one, in place of its large ones, its
/// views and those of a fixed size, and with maps whose keys are of one integer type or one text type.
pub fn plain(array: &ArrayRef) -> Result<ArrayRef, ArrowError> {
    fn kind(own: &Arrow) -> Arrow {
        let field = |own: &FieldRef| Arc::new(own.as_ref().clone().with_data_type(kind(own.data_type())));
        match own {
            Arrow::List(item)
            | Arrow::LargeList(item)
            | Arrow::ListView(item)
            | Arrow::LargeListView(item)
            | Arrow::FixedSizeList(item, _) => Arrow::List(field(item)),
            Arrow::Struct(fields) => Arrow::Struct(fields.iter().map(field).collect()),
            Arrow::Map(entries, sorted) => {
                let Arrow::Struct(parts) = entries.data_type() else { unreachable!("a map has entries") };
                let keys = match parts[0].data_type() {
                    Arrow::LargeUtf8 | Arrow::Utf8View => Arrow::Utf8,
                    keys if keys.is_integer() && *keys != Arrow::UInt64 => Arrow::Int64,
                    keys => keys.clone(),
                };
                let parts = vec![Arc::new(parts[0].as_ref().clone().with_data_type(keys)), field(&parts[1])];
                Arrow::Map(Arc::new(entries.as_ref().clone().with_data_type(Arrow::Struct(parts.into()))), *sorted)
            }
            own => own.clone(),
        }
    }
    cast(array, &kind(array.data_type()))
}

/// A name as one member of a query: itself where the grammar reads it so, and otherwise in quotes, `["display name"]`.
fn member(name: &str) -> String {
    let plain = name.starts_with(|first: char| first.is_ascii_alphabetic())
        && name.chars().all(|ch| ch.is_ascii_alphanumeric() || ch == '_');
    if plain { name.into() } else { format!("[{}]", serde_json::Value::from(name)) }
}

/// Why `written` cannot be read, and which query reads the column if it is the name of one, such as `job code`.
pub fn refusal(written: &str, why: &anyhow::Error) -> String {
    let path = written.trim_start_matches("../");
    let name = !path.contains(['/', '[']) && path.split('.').all(|part| !part.is_empty());
    let hint = Some(named(written)).filter(|query| name && query != written);
    let hint = hint.map(|query| format!(". To read a column of that name, write '{query}'")).unwrap_or_default();
    format!("{why:#}{hint}")
}

/// The query that reads the columns `names` names: `../`, once or more, to climb, then names split at each `.`, which
/// may hold anything else. It is `names` itself where that is a query of the same.
pub fn named(names: &str) -> String {
    if !names.contains('[') && Query::parse(names).is_ok() {
        return names.to_string();
    }
    let path = names.trim_start_matches("../");
    let mut query = names[..names.len() - path.len()].to_string();
    for (place, name) in path.split('.').enumerate() {
        let name = member(name);
        if place > 0 && !name.starts_with('[') {
            query.push('.');
        }
        query.push_str(&name);
    }
    query
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn members_are_written_as_queries_read_them() {
        for (name, written) in [
            ("amount", "amount"),
            ("A1_b", "A1_b"),
            ("display name", "[\"display name\"]"),
            ("_hidden", "[\"_hidden\"]"),
            ("1st", "[\"1st\"]"),
            ("éclair", "[\"éclair\"]"),
            ("a\"b\\c", "[\"a\\\"b\\\\c\"]"),
            ("tab\there", "[\"tab\\there\"]"),
            ("bell\u{7}", "[\"bell\\u0007\"]"),
            ("smile😀", "[\"smile😀\"]"),
            ("", "[\"\"]"),
        ] {
            assert_eq!(member(name), written, "{name:?}");
        }
    }

    #[test]
    fn names_become_the_query_that_reads_them() {
        for (names, query) in [
            ("amount", "amount"),
            ("../billing.total", "../billing.total"),
            ("éclair.x", "éclair.x"),
            ("job code", "[\"job code\"]"),
            ("../../a-b.c", "../../[\"a-b\"].c"),
            ("billing.job code.x", "billing[\"job code\"].x"),
            ("a[0]", "[\"a[0]\"]"),
            ("2x", "[\"2x\"]"),
        ] {
            assert_eq!(named(names), query, "{names}");
            assert!(Query::parse(query).is_ok(), "{query}");
        }
    }
}
