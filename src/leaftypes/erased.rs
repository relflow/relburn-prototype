//! Data types as the core holds them, those of every kind side by side.
//!
//! The core cannot know the types of a type's parts, so it keeps settings and what was learned as JSON, and tensors by
//! name. Every [`Kind`], [`Field`] and [`Head`] becomes one of these by itself, which is the only place
//! where the two meet.

use anyhow::{Context, Result};
use arrow::array::ArrayRef;
use arrow::datatypes::DataType as Arrow;
use burn::tensor::Tensor;
use rand::RngCore;
use serde_json::Value;
use std::any::Any;
use std::sync::Arc;

use super::contract::{Field, FieldBuilder, Fingerprint, Head, Kind, Outline};
use super::helpers::drift::Drift;
use super::helpers::vocabulary::Vocabulary;
use super::members::Tensors;
use super::values::{Column, Encoded, Skipped, Sums, Written};
use crate::nn::cells::Cells;
use crate::settings::{Options, Schema, parse, schema};
use crate::tensors::{Floats, Layers};

/// A [`Kind`] of field, whichever it is.
pub trait AnyKind: Send + Sync {
    fn accepts(&self, column: &Arrow) -> bool;
    fn wants(&self) -> &'static str;
    fn predicts(&self) -> bool;
    /// What the type is and the options a field of it takes, for other languages to declare fields of it.
    fn describe(&self) -> Schema;
    fn check(&self, options: &Options) -> Result<()>;
    fn arrow(&self, options: &Options) -> Arrow;
    fn sources(&self, options: &Options, count: usize) -> Result<()>;
    fn previous(&self, options: &Options) -> bool;
    /// Start measuring a field for a profile.
    fn learner(&self, options: &Options) -> Result<Box<dyn AnyLearner>>;
    /// Fold `other`, what a profile of other rows learned of the same field, into `learned`.
    fn merge(&self, learned: &mut Value, other: &Value) -> Result<()>;
    fn drift(&self, reference: &Value, current: &Value) -> Result<Option<Drift>>;
    fn bind(&self, options: &Options, learned: &Value, width: usize) -> Result<Arc<dyn AnyField>>;
}

/// A field of any type while a profile measures it.
pub trait AnyLearner: Send {
    fn learn(&mut self, column: &Column) -> Result<Skipped>;
    /// What was learned of it.
    fn finish(self: Box<Self>) -> Result<Value>;
}

struct Learning<K: Kind> {
    settings: K::Settings,
    learned: K::Learned,
}

/// A [`Field`] of any type, with the weights it asked for.
pub trait AnyField: Any + Send + Sync {
    fn encode(&self, column: &Column, noise: Option<&mut dyn RngCore>) -> Result<Encoded>;
    fn layers(&self) -> &Layers;
    fn embed(&self, cells: &Cells) -> Result<Tensor<2>>;
    fn head(&self) -> Option<&dyn AnyHead>;
    /// Whether the other is a field of the same type that this one can embed the cells of.
    fn alike(&self, other: &dyn AnyField) -> bool;
    fn vocabulary(&self) -> Option<&Vocabulary>;
}

/// A [`Head`] of any type.
pub trait AnyHead: Send + Sync {
    fn outline(&self) -> &Outline;
    fn truth(&self, column: &Column) -> Result<Encoded>;
    fn decode(&self, cells: &Cells, pooled: Tensor<2>) -> Result<Tensor<2>>;
    fn loss(&self, cells: &Cells, answer: Tensor<2>) -> Result<Tensor<1>>;
    fn tally(&self, cells: &Cells, answer: Tensor<2>) -> Result<Option<Tensor<1>>>;
    fn metrics(&self, sums: &Sums) -> Vec<(String, f64)>;
    fn write(&self, answer: Floats, written: &Written) -> Result<Vec<ArrayRef>>;
}

/// A field, and what it asked for when it was bound.
struct BoundField<F> {
    field: F,
    builder: FieldBuilder,
}

/// What was learned of a field, as its type has it.
fn learned<K: Kind>(value: &Value) -> Result<K::Learned> {
    serde::Deserialize::deserialize(value).context("what was learned of it is not of its type")
}

impl<K: Kind> AnyKind for K {
    fn accepts(&self, column: &Arrow) -> bool {
        K::accepts(column)
    }

    fn wants(&self) -> &'static str {
        K::WANTS
    }

    fn predicts(&self) -> bool {
        K::Field::PREDICTS
    }

    fn describe(&self) -> Schema {
        schema::<K::Settings>()
    }

    fn check(&self, options: &Options) -> Result<()> {
        K::check(&parse(options)?)
    }

    fn arrow(&self, options: &Options) -> Arrow {
        parse(options).map_or(Arrow::Utf8, |settings| K::arrow(&settings))
    }

    fn sources(&self, options: &Options, count: usize) -> Result<()> {
        K::sources(&parse(options)?, count)
    }

    fn previous(&self, options: &Options) -> bool {
        parse(options).is_ok_and(|settings| K::previous(&settings))
    }

    fn learner(&self, options: &Options) -> Result<Box<dyn AnyLearner>> {
        Ok(Box::new(Learning::<K> { settings: parse(options)?, learned: K::Learned::default() }))
    }

    fn merge(&self, value: &mut Value, other: &Value) -> Result<()> {
        let mut own = learned::<K>(value)?;
        own.merge(learned::<K>(other)?);
        *value = serde_json::to_value(own)?;
        Ok(())
    }

    fn drift(&self, reference: &Value, current: &Value) -> Result<Option<Drift>> {
        Ok(learned::<K>(reference)?.drift(&learned::<K>(current)?))
    }

    fn bind(&self, options: &Options, value: &Value, width: usize) -> Result<Arc<dyn AnyField>> {
        let mut builder = FieldBuilder::new(width);
        let field = K::bind(parse(options)?, learned::<K>(value)?, &mut builder)?;
        Ok(Arc::new(BoundField { field, builder }))
    }
}

impl<K: Kind> AnyLearner for Learning<K> {
    fn learn(&mut self, column: &Column) -> Result<Skipped> {
        K::learn(&self.settings, &mut self.learned, column)
    }

    fn finish(self: Box<Self>) -> Result<Value> {
        Ok(serde_json::to_value(self.learned)?)
    }
}

impl<F: Field> AnyField for BoundField<F> {
    fn encode(&self, column: &Column, noise: Option<&mut dyn RngCore>) -> Result<Encoded> {
        Ok(self.field.encode(column, noise)?.map(F::Input::store))
    }

    fn layers(&self) -> &Layers {
        &self.builder.layers
    }

    fn embed(&self, cells: &Cells) -> Result<Tensor<2>> {
        self.field.embed(cells, F::Input::load(cells)?)
    }

    fn head(&self) -> Option<&dyn AnyHead> {
        F::PREDICTS.then_some(self as &dyn AnyHead)
    }

    fn alike(&self, other: &dyn AnyField) -> bool {
        let other: &dyn Any = other;
        other.downcast_ref::<Self>().is_some_and(|other| self.field.alike(&other.field))
    }

    fn vocabulary(&self) -> Option<&Vocabulary> {
        self.field.vocabulary()
    }
}

impl<F: Field> AnyHead for BoundField<F> {
    fn outline(&self) -> &Outline {
        &self.builder.head
    }

    fn truth(&self, column: &Column) -> Result<Encoded> {
        Ok(self.field.truth(column)?.map(Truth::<F>::store))
    }

    fn decode(&self, cells: &Cells, pooled: Tensor<2>) -> Result<Tensor<2>> {
        self.field.decode(cells, pooled)
    }

    fn loss(&self, cells: &Cells, answer: Tensor<2>) -> Result<Tensor<1>> {
        Ok(self.field.loss(Truth::<F>::load(cells)?, answer))
    }

    fn tally(&self, cells: &Cells, answer: Tensor<2>) -> Result<Option<Tensor<1>>> {
        Ok(self.field.tally(Truth::<F>::load(cells)?, answer))
    }

    fn metrics(&self, sums: &Sums) -> Vec<(String, f64)> {
        self.field.metrics(sums)
    }

    fn write(&self, answer: Floats, written: &Written) -> Result<Vec<ArrayRef>> {
        self.field.write(answer, written)
    }
}

type Truth<F> = <F as Head>::Truth;
