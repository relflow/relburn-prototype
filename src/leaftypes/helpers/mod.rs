//! What several data types share: numbers read and predicted, with their objectives, errors and hurdles; labels, those
//! declared, those learned, and how they are predicted; the calendar; and what a profile keeps, with how two compare.
//!
//! No data type borrows from another: what two of them need is here. The public modules are a
//! toolkit for a plugin's own type too, which can be a few lines around a [`numbers::NumberField`] or a
//! [`classes::likeliest`].

pub(crate) mod calendar;
pub mod classes;
pub mod digest;
pub mod drift;
pub mod errors;
pub mod hurdle;
pub mod labels;
pub mod moments;
pub mod numbers;
pub mod objective;
pub mod vocabulary;
