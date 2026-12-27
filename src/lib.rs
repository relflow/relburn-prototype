//! relflow: models of nested records, on Burn. Arrow records in, predictions out.
//!
//! A [`schema`] declares typed fields and nested branches. Connectors stream Arrow batches,
//! [`data`] turns them into flat tokens with bounds, and the [`model`] trains and predicts on them.
//!
//! What comes in several kinds is a trait: data types ([`leaftypes`]), mixers ([`nn::mixer`]), reductions
//! ([`nn::reduction`]) and connectors ([`connect`]).

pub mod connect;
pub mod data;
pub mod leaftypes;
pub mod model;
pub mod nn;
#[cfg(feature = "python")]
mod python;
pub mod query;
pub mod schema;
#[cfg(feature = "serve")]
pub mod serve;
pub mod settings;
pub mod tensors;

/// This version, as Python writes it: 0.8.0rc1 for Cargo's 0.8.0-rc.1.
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").replace("-rc.", "rc").replace("-dev", ".dev0")
}
