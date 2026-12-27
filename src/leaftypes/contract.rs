//! What a data type is, by the types of its parts.
//!
//! A type is three parts, which every built-in one names alike:
//! - `Settings`, the options a field of it takes, which describe themselves to Python;
//! - what a profile `Learned` of a field, a [`Fingerprint`] that is saved with the model;
//! - a [`Field`], bound to both, which reads values and, through its [`Head`], predicts them.
//!
//! [`Kind`] names the three. The core hands each over as it is, so a type parses no settings and reads no JSON.

use anyhow::{Result, ensure};
use arrow::array::ArrayRef;
use arrow::datatypes::{DataType as Arrow, Fields};
use burn::tensor::Tensor;
use rand::RngCore;
use serde::Serialize;
use serde::de::DeserializeOwned;

use super::helpers::drift::Drift;
use super::helpers::vocabulary::Vocabulary;
use super::members::Tensors;
use super::values::{Column, Encoded, Skipped, Sums, Written};
use crate::nn::cells::Cells;
use crate::settings::{JsonSchema, Validate};
use crate::tensors::{Floats, Layers};

/// One kind of field. With a name in the list of `leaftypes`, models can declare fields of it.
pub trait Kind: Send + Sync + 'static {
    /// The options a field of it takes, a struct with the derives that [`settings`](crate::settings) shows. Their doc
    /// comments are what Python shows.
    type Settings: DeserializeOwned + JsonSchema + Validate<Context = ()> + Send + 'static;
    /// What a profile learns of a field. `()` for a type that needs nothing measured.
    type Learned: Fingerprint;
    /// One field, ready to read and to predict.
    type Field: Field;

    /// What [`accepts`](Kind::accepts) wants, for errors: "a numeric column".
    const WANTS: &'static str;

    /// Whether a column of this Arrow type can be read. Dictionaries are asked about as they are.
    fn accepts(column: &Arrow) -> bool;

    /// The Arrow type to decode requests into when nothing says what the data looks like.
    fn arrow(settings: &Self::Settings) -> Arrow;

    /// Refuse settings that do not suit each other. Each by itself is checked as it is read.
    fn check(_settings: &Self::Settings) -> Result<()> {
        Ok(())
    }

    /// Add the cells of one more column to what was learned of a field, and say how many there was nothing to learn
    /// from.
    fn learn(_settings: &Self::Settings, _learned: &mut Self::Learned, _column: &Column) -> Result<Skipped> {
        Ok(Skipped::default())
    }

    /// Bind one field to its settings and what was learned of it. It asks `builder` for its weights, and keeps the
    /// handles that read them.
    fn bind(settings: Self::Settings, learned: Self::Learned, builder: &mut FieldBuilder) -> Result<Self::Field>;

    /// Check how many columns one field reads. Most types read one.
    fn sources(_settings: &Self::Settings, count: usize) -> Result<()> {
        ensure!(count == 1, "it reads one column, got {count}");
        Ok(())
    }

    /// Whether a field also reads its column in the record before each one in its list. Its first source is then that
    /// column one record earlier, and its own column comes second. The record before is the one before in the list as
    /// the data holds it, before the list is cropped to its length; a null record counts. A record first in its list
    /// has none, so its cell is null. Such a field sits in a branch and reads one column of its own records.
    fn previous(_settings: &Self::Settings) -> bool {
        false
    }
}

/// What a profile keeps of a field's values. Its default is that of a field nothing was read of. It is of a fixed size
/// however many rows are read, and saved with the model.
pub trait Fingerprint: Default + Serialize + DeserializeOwned + Send + 'static {
    /// Fold in what a profile of other rows learned of the same field, as if one had read both, so that profiles of
    /// shards or days add up. The order they come in must not matter, beyond the accuracy of what the type keeps.
    fn merge(&mut self, other: Self);

    /// How far a field's values moved from these to `current`'s. `None` when the type cannot tell. How many cells hold
    /// a value is compared apart, for every type.
    fn drift(&self, _current: &Self) -> Option<Drift> {
        None
    }
}

impl Fingerprint for () {
    fn merge(&mut self, (): ()) {}
}

/// One field, ready to move between Arrow and tensors.
///
/// Fields of one type run as one batch, embedded by the first of them, when their layers have the same names, kinds and
/// shapes, a table's rows aside, and they are [`alike`](Field::alike).
pub trait Field: Head {
    /// What encoding makes of a column, for embedding to read.
    type Input: Tensors;

    /// Turn values into tensors. `noise` is there while training, for types that augment.
    fn encode(
        &self,
        column: &Column,
        noise: Option<&mut dyn RngCore>,
    ) -> Result<Encoded<<Self::Input as Tensors>::OnHost>>;

    /// Turn encoded cells into vectors of the model's width. The core adds them to the state
    /// embedding, so a cell without a value needs no care here.
    fn embed(&self, cells: &Cells, input: Self::Input) -> Result<Tensor<2>>;

    /// Whether [`embed`](Field::embed) of this field can read the cells of another whose layers have the same shapes.
    /// Compare what it computes with that the shapes do not show, such as a number, or the width of its content. Most
    /// types have none, and are always alike. The conformance suite finds what is left out, given two fields that
    /// differ in it (`Sample::beside`).
    fn alike(&self, _other: &Self) -> bool {
        true
    }

    /// The labels of a field that admits them while training. Such a field encodes a training batch, whose column
    /// [`learns`](Column::learn), against the batch's own labels, and says which they are in [`Encoded::labels`]. Every
    /// row and class of its content is then a place among those. Once the vocabulary has admitted them, the core turns
    /// each into the label's row of the field's table, or in a truth, into its place among those the field admitted.
    ///
    /// The field's layers sized [`Size::Room`](super::Size::Room) have a row, or an output, for every place the
    /// vocabulary has room for, and a table it shares, a row for every label of the fields that read it.
    fn vocabulary(&self) -> Option<&Vocabulary> {
        None
    }
}

/// How a field is predicted. A type that cannot be predicted says so in [`PREDICTS`](Head::PREDICTS), with
/// [`NoTensors`](super::NoTensors) for its truth, and leaves the rest as it is: none of it is ever called.
pub trait Head: Send + Sync + 'static {
    /// Whether fields of the type can be targets, or be reconstructed.
    const PREDICTS: bool = true;

    /// What a loss holds an answer against.
    type Truth: Tensors;

    /// Turn true values into what [`loss`](Head::loss) compares against.
    fn truth(&self, _column: &Column) -> Result<Encoded<<Self::Truth as Tensors>::OnHost>> {
        unimplemented!("Head::truth")
    }

    /// Read an answer from one vector per cell: as many numbers for each as the type needs.
    fn decode(&self, _cells: &Cells, _pooled: Tensor<2>) -> Result<Tensor<2>> {
        unimplemented!("Head::decode")
    }

    /// Score answers against the truth, as one number.
    fn loss(&self, _truth: Self::Truth, _answer: Tensor<2>) -> Tensor<1> {
        unimplemented!("Head::loss")
    }

    /// What a batch of held-out data says of the answers beyond their loss: counts and sums over its cells, in
    /// float32, which a pass adds up for [`metrics`](Head::metrics). Training never asks. `None`, the default,
    /// leaves a target to its losses.
    fn tally(&self, _truth: Self::Truth, _answer: Tensor<2>) -> Option<Tensor<1>> {
        None
    }

    /// The metrics a pass's sums come to, by names such as `accuracy.content`. The names are the same whatever the
    /// sums, and a ratio of nothing is NaN. One called `loss.content` takes the place of the mean of the batches'
    /// content losses.
    fn metrics(&self, _sums: &Sums) -> Vec<(String, f64)> {
        Vec::new()
    }

    /// Turn answers into one array per field of the outline's [`output`](Outline::output). `cells` says how many there
    /// are, and which are likeliest to hold a value.
    fn write(&self, _answer: Floats, _cells: &Written) -> Result<Vec<ArrayRef>> {
        unimplemented!("Head::write")
    }
}

/// What a field asks for while it is [bound](Kind::bind): the weights it computes with, and what its head writes.
#[derive(Clone, Debug)]
pub struct FieldBuilder {
    /// The width of the model's tokens.
    pub width: usize,
    /// Weights that [`Field::embed`] reads.
    pub layers: Layers,
    /// What predicts it. A type that cannot be predicted leaves it as it is.
    pub head: Outline,
}

/// What the head of a field asks for, and tells the core about itself.
#[derive(Clone, Debug, Default)]
pub struct Outline {
    /// Arrow fields of one prediction, each an array [`Head::write`] returns.
    pub output: Fields,
    /// Weights [`Head::decode`] reads. Their names are what a saved model calls them, after the
    /// field's address and `head`.
    pub layers: Layers,
}

impl FieldBuilder {
    /// A builder that nothing was asked of, for tokens `width` wide.
    pub fn new(width: usize) -> Self {
        Self { width, layers: Layers::default(), head: Outline::default() }
    }
}
