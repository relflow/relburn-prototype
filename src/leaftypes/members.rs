//! Structs of tensors, for what a data type hands from one of its methods to the next.
//!
//! A type encodes values on the host, and the network computes with them on a device. [`tensors!`](crate::tensors!)
//! declares a struct once for both places. Its fields are vectors [on the host](OnHost), where a type fills them in,
//! and tensors [on a device](OnDevice), where it reads them, so that the compiler knows each by its name and kind:
//!
//! ```
//! use relflow::leaftypes::{Classes, Floats, OnHost};
//!
//! relflow::tensors! {
//!     /// What a cell is held against.
//!     struct Truth {
//!         /// How far the hand has turned.
//!         angle: Floats,
//!         /// The mark it is on.
//!         mark: Classes,
//!     }
//! }
//!
//! let truth: Truth<OnHost> = Truth { angle: Floats::one(vec![0.5, 2.0]), mark: Classes(vec![1, 4]) };
//! assert_eq!(truth.angle.values.len(), 2);
//! ```
//!
//! The kinds are [`Floats`], [`Wides`], [`Classes`] and [`Rows`] of a table. A field that only some
//! fields of a type have is a [`Maybe`] of one.

use anyhow::{Result, bail};
use burn::tensor::{Int, Tensor};
use std::marker::PhantomData;

use crate::nn::cells::{Cells, Loaded, Reads};
use crate::nn::ops;
use crate::tensors::{Classes, Content, Floats, Host, Rows, Wides};

/// Where a struct of tensors is.
pub trait Placement {
    /// What a tensor of kind `M` is here.
    type Of<M: Member>;
}

/// On the host, as a type makes it of values and writes it as values again: vectors.
pub enum OnHost {}

/// Where the network computes: tensors.
pub enum OnDevice {}

impl Placement for OnHost {
    type Of<M: Member> = M::Host;
}

impl Placement for OnDevice {
    type Of<M: Member> = M::Device;
}

/// A kind of tensor, and how one goes from the host to a device under its field's name.
pub trait Member {
    type Host;
    type Device;

    fn store(host: Self::Host, name: &str, content: &mut Content);
    fn load(cells: &Cells, name: &str) -> Result<Self::Device>;
}

/// A tensor that only some fields of a type have, such as the sides of a hurdle.
pub struct Maybe<M>(PhantomData<M>);

/// How each kind is kept among a batch's content, and what a device makes of it.
macro_rules! members {
    ($($kind:ident is $device:ty: |$cells:ident, $loaded:ident| $load:expr;)*) => {$(
        impl Member for $kind {
            type Host = Self;
            type Device = $device;

            fn store(host: Self, name: &str, content: &mut Content) {
                content.tensors.push((name.into(), Host::$kind(host)));
            }

            fn load($cells: &Cells, name: &str) -> Result<$device> {
                match $cells.contents.get(name)? {
                    Loaded::$kind($loaded) => Ok($load),
                    _ => bail!("content '{name}' is not of the kind {}", stringify!($kind)),
                }
            }
        }
    )*};
}

members! {
    Floats is Tensor<2>: |cells, values| values.clone();
    Wides is Tensor<2>: |cells, values| values.clone();
    Classes is Tensor<1, Int>: |cells, classes| ops::index(classes.to_vec(), cells.device());
    Rows is Reads: |cells, rows| rows.clone();
}

impl<M: Member> Member for Maybe<M> {
    type Host = Option<M::Host>;
    type Device = Option<M::Device>;

    fn store(host: Self::Host, name: &str, content: &mut Content) {
        host.into_iter().for_each(|host| M::store(host, name, content));
    }

    fn load(cells: &Cells, name: &str) -> Result<Self::Device> {
        cells.contents.holds(name).then(|| M::load(cells, name)).transpose()
    }
}

/// A struct that [`tensors!`](crate::tensors!) declared, on a device: what encoding hands to embedding, or a truth to a
/// loss.
pub trait Tensors: Sized {
    type OnHost;

    /// The same struct as named content, which the core batches and moves.
    fn store(host: Self::OnHost) -> Content;
    fn load(cells: &Cells) -> Result<Self>;
}

/// No tensors at all, for a type without a head.
pub struct NoTensors;

impl Tensors for NoTensors {
    type OnHost = Self;

    fn store(_: Self) -> Content {
        Content::default()
    }

    fn load(_: &Cells) -> Result<Self> {
        Ok(Self)
    }
}

/// A struct of tensors on the CPU, moved there as the core moves it.
#[cfg(test)]
pub(crate) fn moved<T: Tensors>(host: T::OnHost) -> T {
    use crate::nn::cells::{Bundle, Contents};
    use crate::nn::weights::Weights;
    use crate::tensors::Bounds;
    let device = burn::tensor::Device::flex();
    let contents = Contents::new(T::store(host), &device);
    let (weights, bundle) = (Weights::new(&Vec::new(), &device), Bundle::default());
    let cells = Cells { weights: &weights, bundle: &bundle, bounds: &Bounds::default(), contents: &contents };
    T::load(&cells).unwrap()
}

/// Declare structs of tensors, each once for the host and for a device: see [`members`](crate::leaftypes::members).
#[macro_export]
macro_rules! tensors {
    () => {};
    ($(#[$doc:meta])* $see:vis struct $name:ident $fields:tt $($rest:tt)*) => {
        $crate::tensors!(@declare [$(#[$doc])*] $see $name $fields);
        $crate::tensors!(@content $name $fields);
        $crate::tensors!($($rest)*);
    };
    (@declare [$(#[$doc:meta])*] $see:vis $name:ident { $($(#[$about:meta])* $field:ident: $kind:ty),* $(,)? }) => {
        $(#[$doc])*
        $see struct $name<P: $crate::leaftypes::Placement = $crate::leaftypes::OnDevice> {
            $($(#[$about])* pub $field: P::Of<$kind>,)*
        }
    };
    (@content $name:ident { $($(#[$about:meta])* $field:ident: $kind:ty),* $(,)? }) => {
        impl $crate::leaftypes::Tensors for $name<$crate::leaftypes::OnDevice> {
            type OnHost = $name<$crate::leaftypes::OnHost>;

            fn store(host: Self::OnHost) -> $crate::leaftypes::Content {
                let mut content = $crate::leaftypes::Content::default();
                $(<$kind as $crate::leaftypes::Member>::store(host.$field, stringify!($field), &mut content);)*
                content
            }

            fn load(cells: &$crate::leaftypes::Cells) -> $crate::leaftypes::Result<Self> {
                Ok($name { $($field: <$kind as $crate::leaftypes::Member>::load(cells, stringify!($field))?,)* })
            }
        }
    };
}
