//! Parquet, on this machine or in an object store. Each row group is a part, and only the wanted leaf columns are read.

use anyhow::{Context, Result, ensure};
use arrow::datatypes::SchemaRef;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowReaderBuilder, ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder,
};
use rayon::prelude::*;
use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;

use super::{BatchStream, Connector, Scan, addresses};

/// Files of the same columns, `F` being how one is opened.
pub struct Files<F> {
    pub files: Vec<(F, ArrowReaderMetadata)>,
    /// File and row group of each part.
    pub parts: Vec<(usize, usize)>,
}

impl<F> Files<F> {
    /// `name` gives a file's name, for the error where one has other columns.
    pub fn new(files: Vec<(F, ArrowReaderMetadata)>, name: impl Fn(&F) -> String) -> Result<Self> {
        let (first, metadata) = files.first().context("there are no files to read")?;
        for (file, other) in &files {
            ensure!(
                other.schema().fields() == metadata.schema().fields(),
                "'{}' and '{}' have different columns. Read them as separate sources, or cast one",
                name(first),
                name(file)
            );
        }
        let parts = files.iter().enumerate().flat_map(|(file, (_, metadata))| {
            let groups = metadata.metadata().row_groups().iter().enumerate();
            groups.filter(|(_, group)| group.num_rows() > 0).map(move |(at, _)| (file, at))
        });
        Ok(Self { parts: parts.collect(), files })
    }

    pub fn schema(&self) -> SchemaRef {
        self.files[0].1.schema().clone()
    }
}

/// Files on this machine as one source.
pub fn open(paths: &[PathBuf]) -> Result<Arc<dyn Connector>> {
    let load = |path: &PathBuf| -> Result<_> {
        let file = File::open(path).with_context(|| format!("cannot open '{}'", path.display()))?;
        let metadata = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new())
            .with_context(|| format!("'{}' is not a Parquet file", path.display()))?;
        Ok((path.clone(), metadata))
    };
    let files = paths.par_iter().map(load).collect::<Result<_>>()?;
    Ok(Arc::new(Files::new(files, |path: &PathBuf| path.display().to_string())?))
}

impl Connector for Files<PathBuf> {
    fn schema(&self) -> Result<SchemaRef> {
        Ok(self.schema())
    }

    fn parts(&self) -> Result<usize> {
        Ok(self.parts.len())
    }

    fn read(&self, part: usize, scan: &Scan) -> Result<BatchStream> {
        let (file, group) = self.parts[part];
        let (path, metadata) = &self.files[file];
        let file = File::open(path).with_context(|| format!("cannot open '{}'", path.display()))?;
        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(file, metadata.clone());
        Ok(Box::new(narrow(reader, group, scan).build()?))
    }
}

/// About the most bytes of a row group to decode at a time.
const BYTES: i64 = 64 << 20;

/// Read one row group of a file, and of its columns only the leaves a scan wants, so that unused fields of a nested record
/// are never decoded.
///
/// A batch has as many rows as the scan asks for, but where rows are large, as long texts and lists make them, no more
/// than about [`BYTES`]. A loader holds a dozen batches at once.
pub fn narrow<T>(reader: ArrowReaderBuilder<T>, group: usize, scan: &Scan) -> ArrowReaderBuilder<T> {
    let columns = addresses(reader.schema());
    let wanted = columns.iter().enumerate().filter(|(_, address)| scan.wants(address)).map(|(at, _)| at);
    let wanted = ProjectionMask::leaves(reader.parquet_schema(), wanted);
    let held = reader.metadata().row_group(group);
    let columns = held.columns().iter().enumerate().filter(|(at, _)| wanted.leaf_included(*at));
    // A dictionary holds a repeated text once, and the rows hold it every time.
    let bytes = columns
        .map(|(_, column)| column.uncompressed_size().max(column.unencoded_byte_array_data_bytes().unwrap_or(0)))
        .sum::<i64>();
    let rows = BYTES.saturating_mul(held.num_rows()) / bytes.max(1);
    let rows = scan.rows.min(usize::try_from(rows).unwrap_or(1).max(1));
    reader.with_row_groups(vec![group]).with_batch_size(rows).with_projection(wanted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int64Array, RecordBatch, StringArray};
    use arrow::datatypes::{DataType as Arrow, Field, Schema};
    use parquet::arrow::ArrowWriter;

    /// How many rows each batch holds of a file with 1,000 rows of `text`, reading `fields` of it.
    fn batches(text: impl Fn(usize) -> String, fields: &[&str]) -> Vec<usize> {
        let columns = [("text", Arrow::Utf8), ("number", Arrow::Int64)];
        let schema = Arc::new(Schema::new(columns.map(|(name, kind)| Field::new(name, kind, false)).to_vec()));
        let texts = StringArray::from_iter_values((0..1000).map(text));
        let numbers = Int64Array::from_iter_values(0..1000);
        let rows = RecordBatch::try_new(schema.clone(), vec![Arc::new(texts), Arc::new(numbers)]).unwrap();
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("rows.parquet");
        let mut writer = ArrowWriter::try_new(File::create(&path).unwrap(), schema, None).unwrap();
        writer.write(&rows).unwrap();
        writer.close().unwrap();
        let scan = Scan { fields: Some(fields.iter().map(ToString::to_string).collect()), rows: 400 };
        let read = open(&[path]).unwrap().read(0, &scan).unwrap();
        read.map(|batch| batch.unwrap().num_rows()).collect()
    }

    #[test]
    fn large_rows_are_read_in_smaller_batches() {
        let long = "x".repeat(256 << 10);
        assert_eq!(batches(|row| format!("{row}"), &["/text", "/number"]), [400, 400, 200]);
        // 250 MB of text, whether every row has its own or a dictionary holds the one they share.
        for own in [true, false] {
            let read = batches(|row| if own { format!("{row} {long}") } else { long.clone() }, &["/text", "/number"]);
            assert_eq!(read.iter().sum::<usize>(), 1000);
            assert!(read.iter().all(|&rows| rows <= 256), "{read:?}");
        }
        // The columns not read do not count.
        assert_eq!(batches(|row| format!("{row} {long}"), &["/number"]), [400, 400, 200]);
    }
}
