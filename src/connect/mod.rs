//! Connectors: anything that yields Arrow record batches.
//!
//! A connector answers three questions: what its columns are, how many parts it splits into, and how to stream one part.
//! Everything else (shuffling, parallel reads, projection, batching) is built on those. Parquet is read here, a row group
//! at a time: [`files`] on this machine, and [`remote`] ones in object stores. Python's `rf.Data` brings the rest, as
//! connectors of its own. Predictions go to files by a [`Writer`].

#[cfg(feature = "cloud")]
mod cloud;
mod parquet;
mod write;

use anyhow::Result;
use arrow::array::{RecordBatch, RecordBatchIterator, RecordBatchReader};
use arrow::datatypes::{DataType as Arrow, Field, SchemaRef};
#[cfg(not(feature = "cloud"))]
use std::sync::Arc;

#[cfg(feature = "cloud")]
pub use cloud::open as remote;
pub use parquet::open as files;
pub use write::Writer;

/// One pass over one part of a source.
pub type BatchStream = Box<dyn RecordBatchReader + Send>;
/// What a reader wants from a source. Both are hints: a source may return more.
#[derive(Clone, Debug)]
pub struct Scan {
    /// Addresses to read, such as `/age` or `/orders/amount`. `None` reads everything.
    pub fields: Option<Vec<String>>,
    /// Most rows per batch.
    pub rows: usize,
}

impl Default for Scan {
    fn default() -> Self {
        Self { fields: None, rows: 8192 }
    }
}

impl Scan {
    /// Whether anything at or below `address` is wanted.
    pub fn wants(&self, address: &str) -> bool {
        let under = |outer: &str, inner: &str| {
            inner.strip_prefix(outer).is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
        };
        let Some(fields) = &self.fields else { return true };
        fields.iter().any(|field| under(address, field) || under(field, address))
    }
}

/// A place records come from. Every read must start over: training reads a source once per epoch.
pub trait Connector: Send + Sync {
    fn schema(&self) -> Result<SchemaRef>;

    /// Parts that read independently and together hold every row once. Files and row groups are
    /// natural parts. More parts mean more parallel reads and a better shuffle.
    fn parts(&self) -> Result<usize> {
        Ok(1)
    }

    fn read(&self, part: usize, scan: &Scan) -> Result<BatchStream>;
}

/// Object stores, in a build that has none.
#[cfg(not(feature = "cloud"))]
pub fn remote(_: &[String], _: Vec<(String, String)>) -> Result<Arc<dyn Connector>> {
    anyhow::bail!("this build reads no object stores. Build it with the 'cloud' feature")
}

/// Batches already in memory. Each batch is a part.
pub struct Memory {
    pub schema: SchemaRef,
    pub batches: Vec<RecordBatch>,
}

impl Connector for Memory {
    fn schema(&self) -> Result<SchemaRef> {
        Ok(self.schema.clone())
    }

    fn parts(&self) -> Result<usize> {
        Ok(self.batches.len())
    }

    fn read(&self, part: usize, scan: &Scan) -> Result<BatchStream> {
        let slices = slices(self.batches[part].clone(), scan.rows.max(1));
        Ok(Box::new(RecordBatchIterator::new(slices.map(Ok), self.schema.clone())))
    }
}

/// A batch in slices of up to `rows` rows.
pub(crate) fn slices(batch: RecordBatch, rows: usize) -> impl Iterator<Item = RecordBatch> {
    (0..batch.num_rows()).step_by(rows).map(move |start| batch.slice(start, rows.min(batch.num_rows() - start)))
}

/// Address of every primitive column of an Arrow schema, in depth-first order. Lists add no name.
pub(crate) fn addresses(schema: &SchemaRef) -> Vec<String> {
    fn walk(field: &Field, address: String, out: &mut Vec<String>) {
        match field.data_type() {
            Arrow::Struct(fields) => {
                fields.iter().for_each(|field| walk(field, format!("{address}/{}", field.name()), out));
            }
            Arrow::List(item)
            | Arrow::LargeList(item)
            | Arrow::FixedSizeList(item, _)
            | Arrow::ListView(item)
            | Arrow::LargeListView(item) => walk(item, address, out),
            Arrow::Map(entries, _) => walk(entries, address, out),
            _ => out.push(address),
        }
    }
    let mut out = Vec::new();
    schema.fields().iter().for_each(|field| walk(field, format!("/{}", field.name()), &mut out));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_match_whole_path_segments() {
        let scan = Scan { fields: Some(vec!["/orders/amount".into(), "/age".into()]), rows: 1 };
        assert!(scan.wants("/orders") && scan.wants("/orders/amount") && scan.wants("/age"));
        assert!(!scan.wants("/orders/items") && !scan.wants("/ageing"));
    }
}
