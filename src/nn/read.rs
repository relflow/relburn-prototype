//! Reading values back from a device, which is where it reports what went wrong in the work behind them.
//!
//! A GPU runs work after it is asked for, so an allocation that fails surfaces at the next read of anything
//! that depended on it. Burn's `into_*` reads panic there; these return the failure instead.

use anyhow::{Context, Result};
use burn::tensor::{Device, Tensor, TensorData};
use std::fmt;

/// The card could not give the work behind a value the memory it asked for. Python raises it as `MemoryError`. The
/// process can carry on: a fit or a prediction of fewer rows at once can follow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutOfMemory {
    /// The card had no memory left for an allocation of this many bytes, where the device said it.
    Full(Option<u64>),
    /// One allocation of this many bytes is more than the card hands out at once, however empty it is.
    TooBig(Option<u64>),
}

impl fmt::Display for OutOfMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full(Some(bytes)) => write!(f, "the card ran out of memory allocating {bytes} bytes"),
            Self::Full(None) => write!(f, "the card ran out of memory"),
            Self::TooBig(Some(bytes)) => {
                write!(f, "one buffer of {bytes} bytes is more than the card allocates at once")
            }
            Self::TooBig(None) => write!(f, "one buffer is more than the card allocates at once"),
        }
    }
}

impl std::error::Error for OutOfMemory {}

/// What a device's failure says, at a read or a flush: an allocation that failed as [`OutOfMemory`], anything else
/// in the device's words. Burn passes CubeCL's errors on as text, so the words of `IoError::OutOfMemory` and
/// `IoError::BufferTooBig`, each before its size, are all there is to recognise them by. Where many buffers got no
/// memory, the read may tell of work that needed one of them instead, and not of the allocation.
pub fn failed(error: impl fmt::Display) -> anyhow::Error {
    let said = error.to_string();
    // Whether the words are there, and the size after them.
    let after = |words: &str| {
        let at = said.find(words)? + words.len();
        Some(said[at..].split_whitespace().next().and_then(|size| size.parse().ok()))
    };
    let full = after("out of device memory allocating ").map(OutOfMemory::Full);
    let short = full.or_else(|| after("can't allocate buffer of size: ").map(OutOfMemory::TooBig));
    let without = ["Memory location was never initialized", "the reservation behind it failed"];
    let short = short.or_else(|| without.iter().any(|words| said.contains(words)).then_some(OutOfMemory::Full(None)));
    match short {
        Some(short) => anyhow::Error::new(short),
        None => anyhow::anyhow!(said),
    }
}

/// Hand the driver the memory CubeCL has let go of on `device`: after every batch a model trains, scores or
/// predicts. On the CPU it does nothing.
///
/// CubeCL's arena moves to larger pages as its largest allocation grows, with a vocabulary or a heavier batch, and
/// its outdated pools give their pages back as they empty. CubeCL 0.11.4 only queues those frees until a flush or
/// an explicit cleanup, and a run that tunes nothing makes neither. One fit held 13,387 MiB of the card for pools of
/// 2,599, and what a prediction inside a fit let go of stayed on the card through the training step after it, 3.3 GB
/// over anything else in the run. With nothing queued, a flush is a round trip to CubeCL's server.
pub fn flush(device: &Device) -> Result<()> {
    device.flush().map_err(failed).context("could not flush the device")
}

/// `error`, with what was being done and how to do it in less memory, where an allocation failed.
pub fn doing(error: anyhow::Error, what: impl FnOnce() -> String) -> anyhow::Error {
    match error.downcast_ref::<OutOfMemory>() {
        Some(_) => error.context(what()),
        None => error,
    }
}

/// The value of a one-element tensor.
pub fn scalar<const D: usize>(tensor: Tensor<D>) -> Result<f64> {
    tensor.try_into_scalar::<f32>().map(f64::from).map_err(failed)
}

/// A tensor's values, on the host.
pub fn data<const D: usize>(tensor: Tensor<D>) -> Result<TensorData> {
    tensor.try_into_data().map_err(failed)
}

/// A float tensor's values, on the host, in the order it holds them.
pub fn values<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f32>> {
    data(tensor)?.try_into_vec().map_err(|error| anyhow::anyhow!("the tensor does not hold 32-bit floats: {error:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_allocation_that_fails_is_recognised_with_its_size_and_other_failures_keep_their_words() {
        let said = "An error happened during execution\nCaused by:\n  Several failures at once\nCaused by:\n  An IO \
                    error happened\nCaused by:\n  out of device memory allocating 3933208576 bytes\nNo backtrace";
        let error = failed(said);
        assert_eq!(error.downcast_ref::<OutOfMemory>(), Some(&OutOfMemory::Full(Some(3_933_208_576))));
        assert_eq!(error.to_string(), "the card ran out of memory allocating 3933208576 bytes");
        let error = doing(error, || "training 512 rows at once".into());
        assert_eq!(
            format!("{error:#}"),
            "training 512 rows at once: the card ran out of memory allocating 3933208576 bytes"
        );
        // A read downstream of the failure names it after the work it skipped.
        let said = "The bytes were never written (failure #2240, still claiming 4 buffer(s))\n  skipped `KernelBinop`: \
                    it needed memory ManagedMemoryId { value: 7273 }, which carried the failure\nCaused by:\n  An IO \
                    error happened\nCaused by:\n  can't allocate buffer of size: 7864320000\nNo backtrace available";
        let error = failed(said);
        assert_eq!(error.downcast_ref::<OutOfMemory>(), Some(&OutOfMemory::TooBig(Some(7_864_320_000))));
        assert_eq!(error.to_string(), "one buffer of 7864320000 bytes is more than the card allocates at once");
        // Of a training step that was too large, the first thing read may be work that needed a buffer without memory.
        let said = "The bytes were never written (failure #207, still claiming 141 buffer(s))\nCaused by:\n  An IO \
                    error happened\nCaused by:\n  couldn't find resource for that handle: Memory location was never \
                    initialized\nNo backtrace available";
        assert_eq!(failed(said).downcast_ref::<OutOfMemory>(), Some(&OutOfMemory::Full(None)));
        let error = failed("compiling 'elemwise_fuse' for sm_86: libdevice.10.bc was not found");
        assert!(error.downcast_ref::<OutOfMemory>().is_none());
        let error = doing(error, || unreachable!("only an allocation that failed is told what was being done"));
        assert!(error.to_string().contains("libdevice.10.bc"));
    }

    #[test]
    fn a_read_on_the_cpu_gives_the_value() {
        let tensor = Tensor::<1>::from_floats([2.5], &burn::tensor::Device::flex());
        assert_eq!(scalar(tensor.clone()).unwrap(), 2.5);
        assert_eq!(data(tensor).unwrap().try_to_vec::<f32>().unwrap(), vec![2.5]);
    }
}
