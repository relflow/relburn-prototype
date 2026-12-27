//! Reading a path from Arrow data, step by step. The type a bracket meets decides what it reads: a member of a struct, an
//! element of a list or a key of a map.
//!
//! A read gives values, and where the path reaches: presence. Presence starts true for every row. A member of a null
//! struct, an element past the end of its list or in a null list, and a key a map does not hold are absent: presence
//! false and the value null. A null the path reaches is present.

use std::sync::Arc;

use anyhow::{Result, anyhow, bail, ensure};
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, BooleanBufferBuilder, Int64Array, ListArray, MapArray, Scalar, StringArray,
    StructArray,
};
use arrow::buffer::{BooleanBuffer, NullBuffer, OffsetBuffer};
use arrow::compute::kernels::cmp::eq;
use arrow::compute::kernels::nullif::nullif;
use arrow::compute::take;
use arrow::datatypes::{DataType as Arrow, Field};
use itertools::Itertools;

use super::{Atom, Path, PathStep, StepKind};

/// What a query reads.
#[derive(Clone, Debug)]
pub struct Projection {
    /// A value for each row, null where there is none.
    pub values: ArrayRef,
    /// The rows in which the path reaches something, though that may be null. Through every element of a list, it
    /// reaches the list.
    pub present: BooleanBuffer,
}

/// A query names a member its struct does not have. Callers that treat a missing member apart find it with
/// `downcast_ref::<Missing>()`.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct Missing {
    pub message: String,
    /// The members that the struct has.
    pub members: Vec<String>,
}

impl Path {
    /// Read the path in every one of `records`, which are of [`plain`](super::plain) types. `address` names the field it
    /// is read for in messages.
    pub fn read(&self, records: &ArrayRef, address: Option<&str>) -> Result<Projection> {
        self.select(records.clone(), BooleanBuffer::new_set(records.len()), &self.steps, address)
    }

    /// Read the steps one after another, each in what the last found.
    fn select(
        &self,
        values: ArrayRef,
        present: BooleanBuffer,
        steps: &[PathStep],
        address: Option<&str>,
    ) -> Result<Projection> {
        let Some((step, rest)) = steps.split_first() else { return Ok(Projection { values, present }) };
        let refused = |reason: String| {
            let address = address.map(|address| format!(" for address '{address}'")).unwrap_or_default();
            format!("query '{}'{address} cannot apply segment '{}': {reason}", self.text, step.segment)
        };
        let kind = values.data_type();
        let (values, found) = match (&step.kind, kind) {
            // A slice of a null is a null. What else a column of nulls would hold, nothing says: it is out of reach.
            (StepKind::Slice { .. }, Arrow::Null) => (values, BooleanBuffer::new_set(present.len())),
            (_, Arrow::Null) => (values, BooleanBuffer::new_unset(present.len())),
            (StepKind::Member(name) | StepKind::Literal(Atom::Text(name)), Arrow::Struct(fields)) => {
                let mut places = fields.iter().positions(|field| field.name() == name);
                let Some(place) = places.next() else {
                    let message = refused(format!("field '{name}' is absent from {kind}"));
                    return Err(Missing {
                        message,
                        members: fields.iter().map(|field| field.name().clone()).collect(),
                    }
                    .into());
                };
                ensure!(places.next().is_none(), refused(format!("field '{name}' is ambiguous in {kind}")));
                (member(values.as_struct(), place)?, valid(&values))
            }
            (&StepKind::Literal(Atom::Integer(position)), Arrow::List(_)) => index(values.as_list(), position)?,
            (&StepKind::Slice { start, stop }, Arrow::List(_)) => {
                (Arc::new(slice(values.as_list(), start, stop)?) as ArrayRef, BooleanBuffer::new_set(present.len()))
            }
            (StepKind::Literal(key), Arrow::Map(..)) => {
                lookup(values.as_map(), key).map_err(|error| anyhow!(refused(error.to_string())))?
            }
            (StepKind::Traverse, Arrow::List(_)) => {
                let lists: &ListArray = values.as_list();
                let present = &present & &valid(lists);
                // Each element is where its list is, and the rest of the path is read in them all.
                let mut inner = BooleanBufferBuilder::new(lists.values().len());
                let (first, last) = (lists.offsets().first(), lists.offsets().last());
                let lengths = lists.offsets().lengths().enumerate();
                lengths.for_each(|(row, length)| inner.append_n(length, present.value(row)));
                let elements = lists.values().slice(first as usize, (last - first) as usize);
                let elements = self.select(elements, inner.finish(), rest, address)?.values;
                let item = Arc::new(Field::new_list_field(elements.data_type().clone(), true));
                let offsets = lists.offsets().clone().subtract(first);
                let values = ListArray::try_new(item, offsets, elements, Some(NullBuffer::new(present.clone())))?;
                return Ok(Projection { values: Arc::new(values), present });
            }
            (StepKind::Member(_), other) => bail!(refused(format!("expected a struct, got {}", other))),
            (StepKind::Traverse | StepKind::Slice { .. }, other) => {
                bail!(refused(format!("expected a list, got {}", other)))
            }
            (StepKind::Literal(_), other) => {
                bail!(refused(format!("bracket literal is invalid for {}", other)))
            }
        };
        self.select(values, &present & &found, rest, address)
    }
}

/// The rows of an array that are not null.
fn valid(array: &dyn Array) -> BooleanBuffer {
    array.nulls().map_or_else(|| BooleanBuffer::new_set(array.len()), |nulls| nulls.inner().clone())
}

/// A struct's member, null where the struct is.
fn member(parent: &StructArray, place: usize) -> Result<ArrayRef> {
    let child = parent.column(place);
    match parent.nulls().filter(|nulls| nulls.null_count() > 0) {
        Some(nulls) => Ok(nullif(child, &BooleanArray::new(!nulls.inner(), None))?),
        None => Ok(child.clone()),
    }
}

/// The value at a key in every map, and which maps are there and hold it. A map that holds the key twice is refused.
fn lookup(maps: &MapArray, key: &Atom) -> Result<(ArrayRef, BooleanBuffer)> {
    let key: ArrayRef = match key {
        Atom::Integer(key) => Arc::new(Int64Array::from(vec![*key])),
        Atom::Text(key) => Arc::new(StringArray::from(vec![key.as_str()])),
        Atom::Boolean(key) => Arc::new(BooleanArray::from(vec![*key])),
    };
    let (kind, keys) = (key.data_type(), maps.keys().data_type());
    // Every other width of integers is cast to int64 already, which cannot hold all of uint64's.
    ensure!(kind == keys, "the map's keys are {keys}, and this is a key of {kind}. Cast one to the other");
    let hits = eq(maps.keys(), &Scalar::new(key))?;
    let entry = |(row, ends): (usize, &[i32])| {
        let mut held = (ends[0]..ends[1]).filter(|&entry| maps.is_valid(row) && hits.value(entry as usize));
        let found = held.next().map(i64::from);
        ensure!(held.next().is_none(), "a map holds this key twice");
        Ok(found)
    };
    let found: Int64Array = maps.offsets().windows(2).enumerate().map(entry).collect::<Result<_>>()?;
    Ok((take(maps.values(), &found, None)?, valid(&found)))
}

/// The element at `position` of every list, counted from the end when negative, and which lists are there and have one.
fn index(lists: &ListArray, position: i64) -> Result<(ArrayRef, BooleanBuffer)> {
    let element = |(row, ends): (usize, &[i32])| {
        let (first, end) = (i64::from(ends[0]), i64::from(ends[1]));
        let at = if position < 0 { end + position } else { first.saturating_add(position) };
        (lists.is_valid(row) && (first..end).contains(&at)).then_some(at)
    };
    let found: Int64Array = lists.offsets().windows(2).enumerate().map(element).collect();
    Ok((take(lists.values(), &found, None)?, valid(&found)))
}

/// Python's half-open slice of every list, null where the list is.
fn slice(lists: &ListArray, start: Option<i64>, stop: Option<i64>) -> Result<ListArray> {
    let (mut taken, mut lengths) = (Vec::new(), Vec::with_capacity(lists.len()));
    for ends in lists.offsets().windows(2) {
        let first = i64::from(ends[0]);
        let (lower, upper) = bounds(i64::from(ends[1]) - first, start, stop);
        taken.extend(first + lower..first + upper);
        lengths.push((upper - lower) as usize);
    }
    let elements = take(lists.values(), &Int64Array::from(taken), None)?;
    let (Arrow::List(item), nulls) = (lists.data_type(), lists.nulls().cloned()) else { unreachable!("it is a list") };
    Ok(ListArray::try_new(item.clone(), OffsetBuffer::from_lengths(lengths), elements, nulls)?)
}

/// Python's `slice(start, stop).indices(length)`, with the stop never before the start.
fn bounds(length: i64, start: Option<i64>, stop: Option<i64>) -> (i64, i64) {
    let resolve = |bound: i64| if bound < 0 { (bound + length).max(0) } else { bound.min(length) };
    let lower = start.map_or(0, resolve);
    (lower, stop.map_or(length, resolve).max(lower))
}

#[cfg(test)]
mod tests {
    use arrow::array::new_empty_array;
    use arrow::datatypes::{Fields, Int64Type, Schema};
    use arrow::json::ReaderBuilder;
    use serde_json::{Value, json};

    use super::*;
    use crate::query::{Query, plain};

    fn list(item: Arrow) -> Arrow {
        Arrow::List(Arc::new(Field::new("item", item, true)))
    }

    fn structure(fields: Vec<(&str, Arrow)>) -> Arrow {
        Arrow::Struct(fields.into_iter().map(|(name, datatype)| Field::new(name, datatype, true)).collect())
    }

    fn map(values: Arrow) -> Arrow {
        keyed(Arrow::Utf8, values)
    }

    /// A map as pyarrow makes one: `key` that may not be null, then `value`.
    fn keyed(keys: Arrow, values: Arrow) -> Arrow {
        let parts = vec![Field::new("key", keys, false), Field::new("value", values, true)];
        Arrow::Map(Arc::new(Field::new("entries", Arrow::Struct(parts.into()), false)), false)
    }

    /// Rows written as JSON lines, read with `fields` into one struct array.
    fn records(fields: Vec<(&str, Arrow)>, rows: &str) -> ArrayRef {
        let Arrow::Struct(fields) = structure(fields) else { unreachable!() };
        let mut reader = ReaderBuilder::new(Arc::new(Schema::new(fields))).build(rows.as_bytes()).unwrap();
        Arc::new(StructArray::from(reader.next().unwrap().unwrap()))
    }

    /// An array's rows as JSON values.
    fn shown(array: &dyn Array) -> Value {
        Value::Array((0..array.len()).map(|row| cell(array, row)).collect())
    }

    fn cell(array: &dyn Array, row: usize) -> Value {
        if array.is_null(row) {
            return Value::Null;
        }
        match array.data_type() {
            Arrow::Int64 => json!(array.as_primitive::<Int64Type>().value(row)),
            Arrow::Boolean => json!(array.as_boolean().value(row)),
            Arrow::Utf8 => json!(array.as_string::<i32>().value(row)),
            Arrow::List(_) => shown(array.as_list::<i32>().value(row).as_ref()),
            other => panic!("no test shows {other}"),
        }
    }

    fn read(records: &ArrayRef, text: &str) -> (Value, Value) {
        let Projection { values, present } = Query::local(text).unwrap().read(records, None).unwrap();
        (shown(values.as_ref()), present.iter().collect())
    }

    #[test]
    fn paths_enter_structs_and_lists() {
        let data = records(
            vec![("events", list(Arrow::Int64)), ("s", structure(vec![("x", Arrow::Int64)]))],
            r#"{"events": [0, 1, 2, 3], "s": {"x": 1}}
               {"events": [4], "s": null}
               {"events": null, "s": {"x": null}}
               {"events": [], "s": {"x": 4}}"#,
        );
        let all = json!([true, true, true, true]);
        for (text, values, present) in [
            ("events[0]", json!([0, 4, null, null]), json!([true, true, false, false])),
            ("events[5]", json!([null, null, null, null]), json!([false, false, false, false])),
            ("events[-2:]", json!([[2, 3], [4], null, []]), all.clone()),
            ("events[:0]", json!([[], [], null, []]), all.clone()),
            ("events[:-1]", json!([[0, 1, 2], [], null, []]), all.clone()),
            ("events[9:20]", json!([[], [], null, []]), all.clone()),
            ("events[3:1]", json!([[], [], null, []]), all.clone()),
            ("events[1:][0]", json!([1, null, null, null]), json!([true, false, false, false])),
            ("events[*]", json!([[0, 1, 2, 3], [4], null, []]), json!([true, true, false, true])),
            ("s.x", json!([1, null, null, 4]), json!([true, false, true, true])),
        ] {
            assert_eq!(read(&data, text), (values, present), "{text}");
        }
        // The same rows from an offset.
        let sliced = data.slice(1, 3);
        assert_eq!(read(&sliced, "events[-1]"), (json!([4, null, null]), json!([true, false, false])));
        assert_eq!(read(&sliced, "events[*]"), (json!([[4], null, []]), json!([true, false, true])));
    }

    #[test]
    fn paths_run_through_every_element_of_a_list() {
        let item = structure(vec![("v", Arrow::Int64), ("tags", list(Arrow::Utf8)), ("m", map(Arrow::Int64))]);
        let data = records(
            vec![("items", list(item))],
            r#"{"items": [{"v": 1, "tags": ["a", "b"], "m": {"k": 1}}, null, {"v": null, "tags": null, "m": null}]}
               {"items": null}
               {"items": []}
               {"items": [{"v": 5, "tags": [], "m": {}}]}"#,
        );
        let lists = json!([true, false, true, true]);
        for (text, values, present) in [
            ("items[*].v", json!([[1, null, null], null, [], [5]]), &lists),
            ("items[*].tags[*]", json!([[["a", "b"], null, null], null, [], [[]]]), &lists),
            ("items[*].tags[0]", json!([["a", null, null], null, [], [null]]), &lists),
            ("items[*].tags[-1:]", json!([[["b"], null, null], null, [], [[]]]), &lists),
            (r#"items[*].m["k"]"#, json!([[1, null, null], null, [], [null]]), &lists),
            ("items[1:][*].v", json!([[null, null], null, [], []]), &lists),
            ("items[0].v", json!([1, null, null, 5]), &json!([true, false, false, true])),
            ("items[-1].tags", json!([null, null, null, []]), &json!([true, false, false, true])),
        ] {
            assert_eq!(read(&data, text), (values, present.clone()), "{text}");
        }
    }

    #[test]
    fn maps_tell_absent_from_null_and_refuse_a_key_held_twice() {
        let data = records(
            vec![("attributes", map(Arrow::Utf8))],
            r#"{"attributes": {"country": "US"}}
               {"attributes": {"country": null}}
               {"attributes": {"region": "EU"}}
               {"attributes": null}"#,
        );
        let expected = (json!(["US", null, null, null]), json!([true, true, false, false]));
        assert_eq!(read(&data, r#"attributes["country"]"#), expected);

        let entries = StructArray::from(vec![
            (
                Arc::new(Field::new("key", Arrow::Utf8, false)),
                Arc::new(StringArray::from(vec!["country"; 2])) as ArrayRef,
            ),
            (
                Arc::new(Field::new("value", Arrow::Utf8, true)),
                Arc::new(StringArray::from(vec!["US", "CA"])) as ArrayRef,
            ),
        ]);
        let Arrow::Map(field, _) = map(Arrow::Utf8) else { unreachable!() };
        let twice = MapArray::try_new(field, OffsetBuffer::new(vec![0, 2].into()), entries, None, false).unwrap();
        let field = Field::new("attributes", twice.data_type().clone(), true);
        let data: ArrayRef = Arc::new(StructArray::new(Fields::from(vec![field]), vec![Arc::new(twice)], None));
        let refused = Query::local(r#"attributes["country"]"#).unwrap().read(&data, Some("/country")).unwrap_err();
        let message = concat!(
            r#"query 'attributes["country"]' for address '/country' cannot apply segment '["country"]': "#,
            "a map holds this key twice"
        );
        assert_eq!(refused.to_string(), message);
    }

    /// Every kind of list there is reads alike, once it is made plain, and so does a map with keys of another width.
    #[test]
    fn lists_and_maps_of_every_kind_read_alike() {
        let data = records(
            vec![("l", list(Arrow::Int64))],
            r#"{"l": [1, 2]}
               {"l": null}
               {"l": [3, null]}"#,
        );
        let item = Arc::new(Field::new("item", Arrow::Int64, true));
        let lists = data.as_struct().column(0);
        for kind in [
            Arrow::LargeList(item.clone()),
            Arrow::ListView(item.clone()),
            Arrow::LargeListView(item.clone()),
            Arrow::FixedSizeList(item, 2),
        ] {
            let other = StructArray::from(vec![(
                Arc::new(Field::new("l", kind.clone(), true)),
                arrow::compute::cast(lists, &kind).unwrap(),
            )]);
            let other = plain(&(Arc::new(other) as ArrayRef)).unwrap();
            for text in ["l[-1]", "l[:1]", "l[*]", "l"] {
                assert_eq!(read(&other, text), read(&data, text), "{text} of {kind}");
            }
        }
        let parts = vec![Field::new("key", Arrow::Int16, false), Field::new("value", Arrow::Utf8, true)];
        let entries = Field::new("entries", Arrow::Struct(parts.into()), false);
        let wide = records(vec![("m", map(Arrow::Utf8))], r#"{"m": {"7": "a", "8": null}}"#);
        let narrow = arrow::compute::cast(wide.as_struct().column(0), &Arrow::Map(Arc::new(entries), false)).unwrap();
        let field = Arc::new(Field::new("m", narrow.data_type().clone(), true));
        let narrow = plain(&(Arc::new(StructArray::from(vec![(field, narrow)])) as ArrayRef)).unwrap();
        assert_eq!(read(&narrow, "m[7]"), (json!(["a"]), json!([true])));
        assert_eq!(read(&narrow, "m[8]"), (json!([null]), json!([true])));
        assert_eq!(read(&narrow, "m[9]"), (json!([null]), json!([false])));
    }

    #[test]
    fn what_cannot_be_read_says_which_segment_and_why() {
        let refused = |text: &str, address: Option<&str>| {
            let record = Arrow::Struct(Fields::from(vec![
                Field::new("value", Arrow::Int64, true),
                Field::new("s", structure(vec![("x", Arrow::Int64)]), true),
                Field::new("flags", keyed(Arrow::Boolean, Arrow::Int64), true),
                Field::new("m", keyed(Arrow::Int64, Arrow::Int64), true),
                Field::new("t", keyed(Arrow::Utf8, Arrow::Int64), true),
                Field::new("a", Arrow::Int64, true),
                Field::new("a", Arrow::Utf8, true),
                Field::new("events", list(Arrow::Int64), true),
            ]));
            Query::local(text).unwrap().read(&new_empty_array(&record), address).unwrap_err()
        };
        for (text, address, message) in [
            (
                "value[*]",
                Some("/value"),
                "query 'value[*]' for address '/value' cannot apply segment '[*]': expected a list, got Int64",
            ),
            ("value.x", None, "query 'value.x' cannot apply segment 'x': expected a struct, got Int64"),
            (
                "s[0]",
                None,
                "query 's[0]' cannot apply segment '[0]': bracket literal is invalid for Struct(\"x\": Int64)",
            ),
            ("events.x", None, "query 'events.x' cannot apply segment 'x': expected a struct, got List(Int64)"),
            (
                r#"events["x"]"#,
                None,
                r#"query 'events["x"]' cannot apply segment '["x"]': bracket literal is invalid for List(Int64)"#,
            ),
            (
                "events[true]",
                None,
                "query 'events[true]' cannot apply segment '[true]': bracket literal is invalid for List(Int64)",
            ),
            (
                "flags[1]",
                None,
                "query 'flags[1]' cannot apply segment '[1]': the map's keys are Boolean, and this is a key of Int64. Cast \
                 one to the other",
            ),
            (
                "events[0][0]",
                None,
                "query 'events[0][0]' cannot apply segment '[0]': bracket literal is invalid for Int64",
            ),
            (
                "events[*].x",
                Some("/events/x"),
                "query 'events[*].x' for address '/events/x' cannot apply segment 'x': expected a struct, got Int64",
            ),
        ] {
            assert_eq!(refused(text, address).to_string(), message);
        }
        let ambiguous = refused("a", None).to_string();
        assert!(
            ambiguous
                .starts_with("query 'a' cannot apply segment 'a': field 'a' is ambiguous in Struct(\"value\": Int64, ")
        );
        for (text, segment) in [("s.y", "'y'"), (r#"s["y"]"#, r#"'["y"]'"#)] {
            let missing = refused(text, None);
            let message =
                format!("query '{text}' cannot apply segment {segment}: field 'y' is absent from Struct(\"x\": Int64)");
            assert_eq!(missing.downcast_ref::<Missing>().map(ToString::to_string), Some(message));
        }
    }

    #[test]
    fn slices_take_pythons_bounds() {
        for (length, start, stop, taken) in [
            (4, None, None, (0, 4)),
            (4, Some(-2), None, (2, 4)),
            (4, None, Some(-1), (0, 3)),
            (4, Some(9), Some(20), (4, 4)),
            (4, Some(3), Some(1), (3, 3)),
            (1, Some(-5), Some(i64::MAX), (0, 1)),
            (0, Some(i64::MIN), Some(-1), (0, 0)),
        ] {
            assert_eq!(bounds(length, start, stop), taken, "{length} {start:?} {stop:?}");
        }
    }
}
