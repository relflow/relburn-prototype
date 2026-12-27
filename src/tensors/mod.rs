//! What a batch is made of before a network computes with it, and what a data type asks of the network.
//!
//! [`Content`] is what a type made of a field's values, still on the host. [`Layers`] are the weights it asked for,
//! each with the handle that reads it. [`nn::cells`](crate::nn::cells) brings the two together on a device.

mod bounds;
mod content;
mod layers;
mod lists;
pub mod state;

pub use bounds::Bounds;
pub use content::{Classes, Content, Floats, Host, Rows, Wides};
pub(crate) use layers::starts;
pub use layers::{Init, Layer, Layers, LinearLayer, Rooms, Size, TableLayer, VectorLayer};
pub use lists::{Crops, Crossing, Positions};
