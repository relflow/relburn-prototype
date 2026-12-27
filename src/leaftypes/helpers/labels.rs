//! Labels: the values that Category, Set and Group learn, and that Enum and Ordinal declare.
//!
//! Labels are equal as Python's `==` has it, so `1`, `1.0` and `True` are one label, and `1` is not `"1"`. Text matches
//! to the letter: trimming or lowercasing it is the caller's to do. [`labelled`] says whether a column could hold
//! labels at all.

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{Array, ArrayRef, AsArray, BinaryArray, StringArray, new_empty_array};
use arrow::compute::cast;
use arrow::datatypes::{ArrowPrimitiveType, DataType as Arrow, Float64Type, Int64Type, UInt64Type};
use indexmap::IndexSet;
use itertools::Itertools;
use serde::{Deserialize, Serialize};
use serde_json::{Number, Value};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::leaftypes::{Cell, Column, Encoded};
use crate::settings::JsonSchema;

/// Whether a column could hold labels: booleans, integers, floats, text or bytes, or a dictionary of them. A type that
/// reads labels answers [`Kind::accepts`](crate::leaftypes::Kind::accepts) with it.
pub fn labelled(kind: &Arrow) -> bool {
    match kind {
        Arrow::Dictionary(_, value) => labelled(value),
        Arrow::Boolean | Arrow::Null => true,
        kind => kind.is_integer() || kind.is_floating() || kind.is_string() || kind.is_binary(),
    }
}

/// One label, as callers give it and as a profile and a model file hold it, in JSON.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
#[schemars(extend("format" = "label"))]
pub(crate) enum Label {
    Bool(bool),
    Number(Number),
    Text(String),
    /// JSON has no bytes, so these are `{"bytes": "00ff"}`.
    Bytes {
        #[serde(with = "hex::serde")]
        #[schemars(with = "String")]
        bytes: Vec<u8>,
    },
}

/// What equal labels have in common.
#[derive(PartialEq, Eq, Hash)]
enum Key<'a> {
    /// A number without a fraction, whatever its type. True is 1.
    Whole(i128),
    /// The bits of any other number.
    Float(u64),
    Text(&'a str),
    Bytes(&'a [u8]),
}

impl Label {
    /// Read a label that a caller gives as JSON.
    pub(crate) fn read(value: &Value) -> Result<Self> {
        Self::deserialize(value)
            .ok()
            .with_context(|| format!("{value} is not a label. Labels are booleans, integers, floats, text or bytes"))
    }

    fn key(&self) -> Key<'_> {
        match self {
            Self::Bool(flag) => Key::Whole((*flag).into()),
            Self::Number(number) => match (number.as_i128(), number.as_f64()) {
                (Some(whole), _) => Key::Whole(whole),
                (None, Some(float)) if float.fract() == 0.0 && float.abs() < 1e38 => Key::Whole(float as i128),
                (None, float) => Key::Float(float.map_or(0, f64::to_bits)),
            },
            Self::Text(text) => Key::Text(text),
            Self::Bytes { bytes } => Key::Bytes(bytes),
        }
    }

    /// The type of Arrow that holds labels like this one, which tells a whole number from a float.
    fn kind(&self) -> Arrow {
        match self {
            Self::Bool(_) => Arrow::Boolean,
            Self::Number(number) if number.is_f64() => Arrow::Float64,
            Self::Number(_) => Arrow::Int64,
            Self::Text(_) => Arrow::Utf8,
            Self::Bytes { .. } => Arrow::Binary,
        }
    }
}

impl PartialEq for Label {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl Eq for Label {}

impl Hash for Label {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key().hash(state);
    }
}

impl fmt::Display for Label {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Bool(flag) => write!(f, "{flag}"),
            Self::Number(number) => write!(f, "{number}"),
            Self::Text(text) => f.write_str(text),
            Self::Bytes { bytes } => write!(f, "b'{}'", bytes.escape_ascii()),
        }
    }
}

/// Every cell of an array as a label, or `None` where it holds a null, NaN or an infinity, which are no labels.
fn read(values: &ArrayRef) -> Result<Vec<Option<Label>>> {
    fn numbers<T: ArrowPrimitiveType>(
        values: &ArrayRef,
        number: impl Fn(T::Native) -> Option<Number>,
    ) -> Result<Vec<Option<Label>>> {
        let values = cast(values, &T::DATA_TYPE)?;
        Ok(values.as_primitive::<T>().iter().map(|value| number(value?).map(Label::Number)).collect())
    }
    let text = |text: Option<&str>| text.map(|text| Label::Text(text.into()));
    let bytes = |bytes: Option<&[u8]>| bytes.map(|bytes| Label::Bytes { bytes: bytes.into() });
    Ok(match values.data_type() {
        Arrow::Dictionary(_, kind) => read(&cast(values, kind)?)?,
        Arrow::Null => vec![None; values.len()],
        Arrow::Boolean => values.as_boolean().iter().map(|flag| flag.map(Label::Bool)).collect(),
        kind if kind.is_unsigned_integer() => numbers::<UInt64Type>(values, |value| Some(value.into()))?,
        kind if kind.is_integer() => numbers::<Int64Type>(values, |value| Some(value.into()))?,
        // One zero, whatever its sign.
        kind if kind.is_floating() => numbers::<Float64Type>(values, |value| Number::from_f64(value + 0.0))?,
        kind if kind.is_string() => cast(values, &Arrow::Utf8)?.as_string::<i32>().iter().map(text).collect(),
        kind if kind.is_binary() => cast(values, &Arrow::Binary)?.as_binary::<i32>().iter().map(bytes).collect(),
        kind => bail!("{kind} holds no labels. Labels are booleans, integers, floats, text or bytes"),
    })
}

/// The distinct labels of an array, in the order they first appear, and the place of each cell's among them, or −1
/// where a cell holds none.
pub(crate) fn distinct(values: &ArrayRef) -> Result<(IndexSet<Label>, Vec<i64>)> {
    let mut labels = IndexSet::new();
    let place = |label: Option<Label>| label.map_or(-1, |label| labels.insert_full(label).0 as i64);
    let places = read(values)?.into_iter().map(place).collect();
    Ok((labels, places))
}

/// The Arrow type that labels read from a column of `kind` are written in, or `None` where the labels alone say it,
/// as text, bytes and nulls do.
pub(crate) fn column(kind: &Arrow) -> Option<Arrow> {
    match kind {
        Arrow::Dictionary(_, value) => column(value),
        kind => (*kind == Arrow::Boolean || kind.is_integer() || kind.is_floating()).then(|| kind.clone()),
    }
}

/// Labels as an Arrow array: numbers and booleans in `kind`, the type of the column they came from, or where some do
/// not fit it, in one that holds them all. Labels that share no type are named as text.
pub(crate) fn array(labels: &IndexSet<Label>, kind: Option<&Arrow>) -> ArrayRef {
    if labels.is_empty() {
        return new_empty_array(kind.unwrap_or(&Arrow::Utf8));
    }
    let bytes = |label: &Label| if let Label::Bytes { bytes } = label { Some(bytes.clone()) } else { None };
    if let Some(bytes) = labels.iter().map(bytes).collect::<Option<Vec<_>>>() {
        return Arc::new(BinaryArray::from_iter_values(bytes));
    }
    let names: ArrayRef = Arc::new(StringArray::from_iter_values(labels.iter().map(ToString::to_string)));
    if labels.iter().any(|label| matches!(label, Label::Text(_) | Label::Bytes { .. })) {
        return names;
    }
    // Arrow reads each number and boolean back from its name.
    let found = kind.into_iter().chain([&Arrow::Int64, &Arrow::Float64]).find_map(|kind| {
        let read = cast(&names, kind).ok()?;
        (read.null_count() == 0).then_some(read)
    });
    found.unwrap_or(names)
}

/// The labels that a field declares, in order: all of one type, and no two of them equal.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(try_from = "Vec<Value>")]
#[schemars(!try_from)]
pub(crate) struct Declared(pub(super) IndexSet<Label>);

impl TryFrom<Vec<Value>> for Declared {
    type Error = anyhow::Error;

    fn try_from(values: Vec<Value>) -> Result<Self> {
        let read = values.iter().map(Label::read).collect::<Result<Vec<_>>>()?;
        let alike = read.iter().map(Label::kind).all_equal();
        ensure!(alike, "values must all have one scalar type: bool, int, float, str or bytes");
        let labels: IndexSet<Label> = read.into_iter().collect();
        ensure!(!labels.is_empty() && labels.len() == values.len(), "values must be a nonempty list of unique labels");
        Ok(Self(labels))
    }
}

impl Declared {
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    /// The labels as predictions write them.
    pub(crate) fn array(&self) -> ArrayRef {
        array(&self.0, self.0.first().map(Label::kind).as_ref())
    }

    /// The place of a label given as JSON.
    pub(crate) fn place(&self, label: &Value) -> Result<usize> {
        self.0.get_index_of(&Label::read(label)?).with_context(|| {
            let names: Vec<String> = self.0.iter().map(ToString::to_string).collect();
            format!("{label} is none of the declared values: {}", names.join(", "))
        })
    }

    /// The place of each cell's label among those declared. Any other value is a mistake.
    pub(crate) fn places(&self, column: &Column) -> Result<Encoded<Vec<i64>>> {
        let cell = |label: Option<Label>| {
            let Some(label) = label else { return Cell::Mistake("holds NaN, which is no label".into()) };
            match self.0.get_index_of(&label) {
                Some(place) => Cell::Known(place as i64),
                None => Cell::Mistake(format!("holds the undeclared value {label}. Declare it in values")),
            }
        };
        Ok(Encoded::sort(read(&column.sources[0])?.into_iter().map(cell)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{
        BooleanArray, DictionaryArray, Float32Array, Float64Array, Int64Array, ListArray, StringViewArray, UInt64Array,
    };
    use arrow::datatypes::Int32Type;
    use serde_json::json;

    fn labels(values: Value) -> IndexSet<Label> {
        serde_json::from_value(values).unwrap()
    }

    #[test]
    fn labels_are_written_in_the_type_of_their_column() {
        let kind = |values: Value, column: Option<Arrow>| array(&labels(values), column.as_ref()).data_type().clone();
        assert_eq!(kind(json!([2, 0, 1]), Some(Arrow::Int32)), Arrow::Int32);
        assert_eq!(kind(json!([0.5, 1.5]), Some(Arrow::Float32)), Arrow::Float32);
        assert_eq!(kind(json!([true, false]), Some(Arrow::Boolean)), Arrow::Boolean);
        // Without a column, or where a later label does not fit it, in a type that holds them all.
        assert_eq!(kind(json!([2, 0, 1]), None), Arrow::Int64);
        assert_eq!(kind(json!([2, 300]), Some(Arrow::UInt8)), Arrow::Int64);
        assert_eq!(kind(json!([2, 0.5]), Some(Arrow::Int32)), Arrow::Float64);
        assert_eq!(kind(json!([18446744073709551615u64, 3]), Some(Arrow::UInt64)), Arrow::UInt64);
        assert_eq!(kind(json!(["1", "2"]), None), Arrow::Utf8);
        assert_eq!(kind(json!([{"bytes": "00"}, {"bytes": "ff"}]), None), Arrow::Binary);
        assert_eq!((kind(json!([]), Some(Arrow::Int8)), kind(json!([]), None)), (Arrow::Int8, Arrow::Utf8));
        // Labels that share no type are named.
        let mixed = array(&labels(json!([1, "one", 2.5, {"bytes": "61ff"}])), Some(&Arrow::Int64));
        assert_eq!(mixed.as_string::<i32>().iter().flatten().collect::<Vec<_>>(), ["1", "one", "2.5", r"b'a\xff'"]);
    }

    #[test]
    fn declared_labels_have_one_type_and_are_all_different() {
        let refused = |values: Value| serde_json::from_value::<Declared>(values).unwrap_err().to_string();
        assert!(refused(json!([])).contains("nonempty"));
        assert!(refused(json!([1, "a"])).contains("one scalar type"));
        assert!(refused(json!([1, 1.5])).contains("one scalar type"), "an int and a float are two types");
        assert!(refused(json!([0.0, -0.0])).contains("unique"));
        assert!(refused(json!([null])).contains("null is not a label"));
        let declared: Declared = serde_json::from_value(json!(["Foo ", "foo", "Foo"])).unwrap();
        assert_eq!((declared.len(), declared.place(&json!("foo")).unwrap()), (3, 1), "text matches to the letter");
        assert!(declared.place(&json!("bar")).unwrap_err().to_string().contains("none of the declared values"));
    }

    #[test]
    fn labels_are_distinct_in_the_order_they_first_appear_and_found_as_python_finds_them() {
        let distinct = |values: ArrayRef| distinct(&values).unwrap();
        assert_eq!(
            distinct(Arc::new(StringViewArray::from(vec!["b", "a", "b"]))),
            (labels(json!(["b", "a"])), vec![0, 1, 0])
        );
        let (floats, places) = distinct(Arc::new(Float32Array::from(vec![0.5, -0.0, f32::NAN, 0.0])));
        assert_eq!((json!(floats).to_string(), places), ("[0.5,0.0]".into(), vec![0, 1, -1, 1]), "NaN is no label");
        let one = labels(json!([1]));
        assert_eq!(distinct(Arc::new(Float64Array::from(vec![1.0]))).0, one);
        assert_eq!(distinct(Arc::new(BooleanArray::from(vec![true]))).0, one);
        assert_eq!(distinct(Arc::new(Int64Array::from(vec![1, 1]))), (one.clone(), vec![0, 0]));
        assert_ne!(distinct(Arc::new(StringArray::from(vec!["1"]))).0, one);
        let (big, _) = distinct(Arc::new(UInt64Array::from(vec![u64::MAX])));
        assert_eq!(json!(big), json!([u64::MAX]));
        let words: DictionaryArray<Int32Type> = vec!["x", "y", "x"].into_iter().collect();
        assert_eq!(distinct(Arc::new(words)), (labels(json!(["x", "y"])), vec![0, 1, 0]));
        let lists = ListArray::from_iter_primitive::<Int64Type, _, _>(vec![Some(vec![Some(1)])]);
        assert!(super::distinct(&(Arc::new(lists) as ArrayRef)).is_err(), "a list holds no labels");
    }
}
