//! Data types: what a field's values mean to Arrow, to the network and to a prediction.
//!
//! The core knows records, states, tokens and losses in general, and everything about a value's meaning sits behind a
//! [`Kind`].
//!
//! The core owns what every type shares: nulls, the state embedding, the state loss, where cells sit in nested lists,
//! and batching. A type only ever sees the cells that hold a value, as one flat run. Fields of a type whose layers have
//! the same shapes are handed over together, so a type is batched across fields without knowing it.
//!
//! To add one, write its three parts as [`contract`] says, declare what goes from one method to the next with
//! [`tensors!`](crate::tensors!), add it to the list below, and hold it to
//! `tests/conformance.rs`.

pub mod contract;
pub mod erased;
pub mod helpers;
pub mod members;
mod values;

pub mod boolean;
pub mod category;
pub mod coordinates;
pub mod duration;
pub mod enums;
pub mod group;
pub mod hash;
pub mod number;
pub mod ordinal;
pub mod period;
pub mod sets;
pub mod text;
pub mod vector;

use anyhow::Context;
pub use anyhow::Result;
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

pub use crate::nn::cells::{Cells, Reads};
pub use crate::settings::{JsonSchema, Options, Validate};
pub use crate::tensors::{
    Bounds, Classes, Content, Floats, Host, Init, Layer, Layers, LinearLayer, Rooms, Rows, Size, TableLayer,
    VectorLayer, Wides,
};
pub use contract::{Field, FieldBuilder, Fingerprint, Head, Kind, Outline};
pub use erased::{AnyField, AnyHead, AnyKind, AnyLearner};
pub use helpers::drift::Drift;
pub use helpers::vocabulary::{Lexicon, Seen, Vocabulary};
pub use members::{Maybe, Member, NoTensors, OnDevice, OnHost, Placement, Tensors};
pub use values::{Cell, Column, Encoded, Skipped, Sums, Written};

/// The room a field's vocabulary has now, and the table it shares, which its layers sized [`Size::Room`]
/// take. A field without a vocabulary has none.
pub(crate) fn rooms(codec: &dyn AnyField) -> Rooms {
    codec.vocabulary().map_or(Rooms::default(), |vocabulary| Rooms {
        own: vocabulary.capacity(),
        shared: vocabulary.shared().map_or(0, |lexicon| lexicon.capacity()),
    })
}

/// Every data type, by name.
static TYPES: LazyLock<BTreeMap<&str, Arc<dyn AnyKind>>> = LazyLock::new(|| {
    BTreeMap::from([
        ("boolean", Arc::new(boolean::Boolean) as _),
        ("category", Arc::new(category::Category) as _),
        ("coordinates", Arc::new(coordinates::Coordinates) as _),
        ("duration", Arc::new(duration::Duration) as _),
        ("enum", Arc::new(enums::Enum) as _),
        ("group", Arc::new(group::Group) as _),
        ("hash", Arc::new(hash::Hash) as _),
        ("number", Arc::new(number::Number) as _),
        ("ordinal", Arc::new(ordinal::Ordinal) as _),
        ("period", Arc::new(period::Period) as _),
        ("set", Arc::new(sets::Set) as _),
        ("text", Arc::new(text::Text) as _),
        ("vector", Arc::new(vector::Vector) as _),
    ])
});

/// The names of every data type, in order.
pub fn names() -> Vec<String> {
    TYPES.keys().map(ToString::to_string).collect()
}

/// The data type called `name`, which the field at `address` has.
pub fn find(name: &str, address: &str) -> Result<Arc<dyn AnyKind>> {
    TYPES.get(name).cloned().with_context(|| {
        format!("field '{address}' has type '{name}', which there is not. Types are {}", names().join(", "))
    })
}
