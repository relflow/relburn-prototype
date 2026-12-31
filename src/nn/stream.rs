//! Streams of work on a card, lent to whoever computes and taken back.
//!
//! CubeCL keeps the work of every thread apart, as a stream with memory of its own on the card, and holds on to that
//! memory for what the thread does next (cubecl 0.11.4, up to 128 streams). A thread that ends leaves its stream's
//! memory behind: 32 MB for one small prediction, and a card's worth for a training step on a second card, which
//! computes on a new thread every time. So what computes here borrows a stream and gives it back, and the next one to
//! compute finds its memory there.

use anyhow::Result;
use burn::tensor::{Device, StreamId};
use std::cell::Cell;
use std::mem;
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::nn::read::OutOfMemory;

thread_local! {
    /// Whether this thread is on a lent stream.
    static LENT: Cell<bool> = const { Cell::new(false) };
}

/// A stream that is nobody else's until it is dropped.
pub struct DeviceStream(StreamId);

/// Those given back, the last one first: its memory is the likeliest to fit.
fn free() -> MutexGuard<'static, Vec<StreamId>> {
    static FREE: Mutex<Vec<StreamId>> = Mutex::new(Vec::new());
    FREE.lock().unwrap_or_else(PoisonError::into_inner)
}

impl DeviceStream {
    pub fn borrow() -> Self {
        free().pop().map_or_else(Self::fresh, Self)
    }

    /// A stream that nothing has computed on.
    pub fn fresh() -> Self {
        Self(StreamId::allocate())
    }

    /// Run `work` on this stream.
    pub fn run<T>(&self, work: impl FnOnce() -> T) -> T {
        struct Restored(bool);
        impl Drop for Restored {
            fn drop(&mut self) {
                LENT.set(self.0);
            }
        }
        let _before = Restored(LENT.replace(true));
        self.0.executes(work)
    }

    /// Lend this stream to nobody after now. Each page of its memory stays as large as the largest allocation it was
    /// asked for, so what computes less there may take far more than it needs: half of a batch took 375 MiB on the
    /// stream that had predicted all of it, and 243 on a new one (cubecl 0.11.4).
    pub fn retire(self) {
        mem::forget(self);
    }
}

impl Drop for DeviceStream {
    fn drop(&mut self) {
        free().push(self.0);
    }
}

/// Run `work` for `device` on a stream borrowed for it: on the one this thread is on already, where another call lent it
/// one. On the CPU, which keeps nothing for a stream, `work` runs as it is.
pub fn lent<T>(device: &Device, work: impl FnOnce() -> T) -> T {
    if *device == Device::flex() { work() } else { borrowed(work) }
}

/// [`lent`], for work to try again in smaller parts where the card runs out of memory. The card then gets back all that
/// nothing uses, and the stream [retires](DeviceStream::retire), with all that are free, so that the next try has a new
/// one.
pub fn tried<T>(device: &Device, work: impl FnOnce() -> Result<T>) -> Result<T> {
    if *device == Device::flex() {
        return work();
    }
    let stream = (!LENT.get()).then(DeviceStream::borrow);
    let done = match &stream {
        Some(stream) => stream.run(work),
        None => work(),
    };
    if done.as_ref().is_err_and(|error| error.downcast_ref::<OutOfMemory>().is_some()) {
        stream.into_iter().for_each(DeviceStream::retire);
        free().clear();
        #[cfg(feature = "gpu")]
        crate::nn::gpu::recover(device)?;
    }
    done
}

fn borrowed<T>(work: impl FnOnce() -> T) -> T {
    if LENT.get() { work() } else { DeviceStream::borrow().run(work) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_is_one_borrowers_at_a_time_and_then_the_nexts() {
        let (first, second) = (DeviceStream::borrow(), DeviceStream::borrow());
        assert_ne!(first.0, second.0);
        let id = second.0;
        assert_eq!(second.run(StreamId::current), id);
        assert_ne!(StreamId::current(), id, "the thread is back on its own");
        // Other tests may borrow meanwhile, but each has a stream to itself.
        let held: Vec<DeviceStream> = (0..8).map(|_| DeviceStream::borrow()).collect();
        let mut ids: Vec<u64> = held.iter().chain([&first, &second]).map(|stream| stream.0.value).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 10);
    }

    #[test]
    fn a_call_within_a_call_stays_on_its_stream() {
        let own = StreamId::current();
        let (outer, inner) = borrowed(|| (StreamId::current(), borrowed(StreamId::current)));
        assert_eq!(outer, inner);
        assert_ne!(outer, own);
        assert_eq!(lent(&Device::flex(), StreamId::current), own, "nothing is lent on the CPU");
        assert_eq!(StreamId::current(), own);
    }

    /// Threads that come and go share a few streams, and so a few streams' memory on a card: one here, and as many more
    /// as other tests borrow meanwhile. scripts/check.py measures the card.
    #[test]
    fn threads_that_end_leave_their_stream_to_the_next() {
        let of_a_thread = || std::thread::spawn(|| borrowed(StreamId::current)).join().unwrap().value;
        let mut streams: Vec<u64> = (0..100).map(|_| of_a_thread()).collect();
        streams.sort_unstable();
        streams.dedup();
        assert!(streams.len() < 50, "{} streams for a hundred threads", streams.len());
    }
}
