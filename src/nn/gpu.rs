//! The card a model trains on: how many there are, how much memory CubeCL holds of one, and the kernels it keeps.
//!
//! CubeCL compiles each kernel a model runs the first time it runs it, which is most of a first epoch on a few
//! thousand rows: 100 to 145 seconds. It can keep what it compiled in the store of its environment, `~/.cache/cubecl`
//! outside a Cargo workspace, and a second fit of the model then compiles next to nothing. It keeps them only when its
//! configuration asks, and relflow asks, unless the configuration is someone else's to give. No two processes
//! share a store ([`own_store`]).

use std::fs::{self, File, TryLockError};
use std::path::Path;
use std::sync::OnceLock;

use anyhow::Result;
use burn::backend::DispatchDevice;
use burn::tensor::Device;
use cubecl::MemoryScope;
use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};
use cubecl::environment;
use cubecl_environment::persistence::{Access, Database};

use crate::nn::read;

/// The `index`th CUDA card, with CubeCL keeping the kernels it compiles ([`keep_kernels`]).
#[cfg(feature = "cuda")]
pub fn cuda(index: usize) -> burn::tensor::Device {
    keep_kernels();
    burn::tensor::Device::cuda(index)
}

/// How many cards of this machine CUDA can use: none where there is no driver.
#[cfg(feature = "cuda")]
pub fn cards() -> usize {
    Device::enumerate(burn::tensor::DeviceType::Cuda).len()
}

/// How much of a card's memory CubeCL holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MemoryUse {
    /// Bytes CubeCL holds from the driver on every stream of the card, in use or kept for reuse. Its pools keep
    /// what a step took until they are told to give it back ([`release`]), so after a step this is about the
    /// most the step held at once, as torch's `max_memory_reserved` is.
    pub reserved: u64,
    /// The card's memory.
    pub capacity: u64,
}

impl MemoryUse {
    /// The share of the card held.
    pub fn share(&self) -> f64 {
        self.reserved as f64 / self.capacity as f64
    }
}

/// What CubeCL holds of the card `device` is. `None` where it is no card, or where its runtime states no size.
pub fn held(device: &Device) -> Option<MemoryUse> {
    let DispatchDevice::Cube(cube) = device.as_dispatch() else { return None };
    let client = cube.client();
    let capacity = client.properties().memory.max_memory()?;
    let reserved = client.memory_report(MemoryScope::Device).usage().bytes_reserved;
    Some(MemoryUse { reserved, capacity })
}

/// Give the driver back the memory CubeCL keeps for reuse on the card `device` is, so that [`held`] counts only
/// what is in use and what comes after. Nothing on the CPU.
pub fn release(device: &Device) -> Result<()> {
    let DispatchDevice::Cube(cube) = device.as_dispatch() else { return Ok(()) };
    cube.client().memory_cleanup().map_err(read::failed)
}

/// [`release`] all that work held which ran out of memory. The card has to be done with it first: after a training step
/// that failed, a release alone left 6 GB of it. What the card says of that work was said when it failed.
pub fn recover(device: &Device) -> Result<()> {
    let _ = device.sync();
    release(device)
}

/// Have CubeCL keep the kernels it compiles, unless its configuration is someone else's to give.
///
/// Where CubeCL finds no configuration file of its own from the working directory up ([`configured`]), it takes its
/// defaults with compiled kernels kept, and its `CUBECL_*` variables still apply. A file it finds is its to read
/// whole, and a configuration the application gave CubeCL first stands. Runs once, before the first card is used.
pub fn keep_kernels() {
    /// What holds this process's store, until the process ends.
    static HELD: OnceLock<Option<File>> = OnceLock::new();
    HELD.get_or_init(|| {
        if !std::env::current_dir().is_ok_and(|here| configured(&here)) {
            let mut config = CubeClRuntimeConfig::default();
            config.compilation.cache = true;
            // Refused when the application configured CubeCL first, whose configuration then stands.
            CubeClRuntimeConfig::try_set(config.override_from_env());
        }
        // Whoever gave the configuration, CubeCL knows its store from here on.
        CubeClRuntimeConfig::get();
        own_store()
    });
}

/// Have CubeCL use a store that no other process has: the one it is configured to, or where a process has that, the
/// first free one beside it, `default-2` after `default` and so on.
///
/// CubeCL shares a store among processes by a mode of its database that is an experiment yet. A process that opens a
/// store with the log of an earlier one still beside it, as every one but the first does, may die of "reader slot
/// released by non-owner" while its threads read kernels: two fits in some 1,200 did. Alone with its store, and with
/// that log folded into it first, none does.
fn own_store() -> Option<File> {
    let name = environment::active();
    // CubeCL folds the log of no store that is the active one.
    environment::activate(format!("{name}-none"));
    let taken = take(&environment::root(), &name);
    let (name, held) = taken.map_or((name.to_string(), None), |(name, lock)| (name, Some(lock)));
    environment::activate(name);
    held
}

/// Lock the first store of this name in `folder` that is free, and fold its log into it. None where the folder cannot
/// be written.
fn take(folder: &Path, name: &str) -> Option<(String, File)> {
    fs::create_dir_all(folder).ok()?;
    let mut place = 1;
    loop {
        let name = if place == 1 { name.to_owned() } else { format!("{name}-{place}") };
        let store = folder.join(environment::file_name(&name));
        let lock = store.with_extension("lock");
        let lock = File::options().create(true).write(true).truncate(false).open(lock).ok()?;
        match lock.try_lock() {
            Ok(()) => {
                fold(&store);
                return Some((name, lock));
            }
            Err(TryLockError::WouldBlock) => place += 1,
            Err(TryLockError::Error(_)) => return None,
        }
    }
}

/// Fold the log beside a store into it. One that cannot be folded stays, and CubeCL reads it with the store.
fn fold(store: &Path) {
    if fs::metadata(store.with_extension("db-wal")).is_ok_and(|log| log.len() > 0) {
        let _ = Database::open_at(store, Access::ReadWrite).and_then(Database::into_standalone);
    }
}

/// Whether CubeCL finds a configuration file of its own from `start` up: a `cubecl.toml` or `CubeCL.toml`, or a
/// `burn.toml` or `Burn.toml` with a `[cubecl]` section.
fn configured(start: &Path) -> bool {
    let section = |path: &Path, name: &str| {
        let text = std::fs::read_to_string(path).ok();
        text.and_then(|text| text.parse::<toml::Table>().ok()).is_some_and(|table| table.contains_key(name))
    };
    start.ancestors().any(|dir| {
        CubeClRuntimeConfig::file_names().iter().any(|name| dir.join(name).is_file())
            || CubeClRuntimeConfig::section_file_names().iter().any(|(name, part)| section(&dir.join(name), part))
    })
}

#[cfg(test)]
mod tests {
    use super::{Access, Database, configured, take};
    use cubecl_environment::persistence::Origin;
    use std::fs;

    #[test]
    fn processes_side_by_side_have_a_store_each() {
        let root = tempfile::tempdir().unwrap();
        let folder = root.path().join("cubecl");
        let (first, lock) = take(&folder, "default").unwrap();
        let (second, _other) = take(&folder, "default").unwrap();
        assert_eq!([first.as_str(), &second], ["default", "default-2"]);
        drop(lock);
        assert_eq!(take(&folder, "default").unwrap().0, "default", "a process that ended frees its store");
        fs::write(root.path().join("file"), "").unwrap();
        assert!(take(&root.path().join("file"), "default").is_none(), "no folder to keep a store in");
    }

    #[test]
    fn a_store_is_taken_with_its_log_folded_in() {
        let root = tempfile::tempdir().unwrap();
        let (store, log) = (root.path().join("default.db"), root.path().join("default.db-wal"));
        let database = Database::open_at(&store, Access::ReadWrite).unwrap();
        for key in 0..50 {
            database.insert("kernels", &[key], &[key; 4096], Origin::Local);
        }
        drop(database);
        assert!(fs::metadata(&log).unwrap().len() > 50 * 4096, "nothing folds a log when a process ends");
        let _held = take(root.path(), "default").unwrap();
        assert_eq!(fs::metadata(&log).map_or(0, |log| log.len()), 0);
        let database = Database::open_at(&store, Access::ReadWrite).unwrap();
        assert!((0..50).all(|key| database.get("kernels", &[key]).is_some_and(|kernel| kernel[..] == [key; 4096])));
    }

    #[test]
    fn a_configuration_file_counts_from_its_directory_down() {
        let root = tempfile::tempdir().unwrap();
        let project = root.path().join("project");
        let notebooks = project.join("notebooks");
        fs::create_dir_all(&notebooks).unwrap();
        assert!(!configured(&notebooks), "nothing configures CubeCL yet");

        fs::write(project.join("burn.toml"), "[network]\nretries = 3\n").unwrap();
        assert!(!configured(&notebooks), "a burn.toml without a [cubecl] section is not CubeCL's");
        fs::write(project.join("burn.toml"), "[cubecl.autotune]\nlevel = \"minimal\"\n").unwrap();
        assert!(configured(&notebooks), "a burn.toml's [cubecl] section is");
        assert!(!configured(root.path()), "a file counts below it, not above it");

        fs::remove_file(project.join("burn.toml")).unwrap();
        fs::write(root.path().join("cubecl.toml"), "").unwrap();
        assert!(configured(&notebooks), "a cubecl.toml counts however far up it is");
    }
}
