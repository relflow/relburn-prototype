//! Neural building blocks over nested tokens.

pub mod adam;
pub mod attention;
pub mod cells;
pub mod contrast;
pub mod convolution;
mod cpu;
#[cfg(feature = "gpu")]
pub mod gpu;
mod gradient;
pub mod layer;
pub mod mixer;
pub mod ops;
mod product;
pub mod read;
pub mod reduction;
#[cfg(feature = "gpu")]
mod rows;
pub mod stream;
pub mod weights;
