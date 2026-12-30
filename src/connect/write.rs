//! Files that predictions go to, in the formats that keep the types of columns: Parquet and Arrow IPC.

use anyhow::{Context, Result, bail};
use arrow::array::{RecordBatch, RecordBatchReader};
use arrow::compute::cast;
use arrow::datatypes::{DataType as Arrow, Field, Fields, Schema, SchemaRef};
use arrow::ipc::reader::FileReader;
use arrow::ipc::writer::FileWriter;
use itertools::EitherOrBoth::{self, Both, Left, Right};
use itertools::Itertools;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::sync::Arc;

/// Most rows in a row group of Parquet. Batches of predictions by themselves would make small ones.
const GROUP: usize = 1 << 17;

/// A file that is written batch by batch.
pub struct Writer {
    file: OpenFile,
    schema: SchemaRef,
}

enum OpenFile {
    Parquet(Box<ArrowWriter<File>>),
    Arrow(Box<FileWriter<BufWriter<File>>>),
}

impl Writer {
    /// Start the file at `path`, of Parquet or else of Arrow IPC. It holds the rows of the file `before` first, if one
    /// is given.
    ///
    /// # Errors
    /// If `before` is of another format, or has other columns.
    pub fn create(path: &Path, parquet: bool, schema: &Schema, before: Option<&Path>) -> Result<Self> {
        let schema = Arc::new(held(schema, parquet));
        let file = File::create(path).with_context(|| format!("cannot write '{}'", path.display()))?;
        let file = if parquet {
            let settings = WriterProperties::builder()
                .set_compression(Compression::ZSTD(ZstdLevel::try_new(1)?))
                .set_max_row_group_row_count(Some(GROUP))
                .build();
            OpenFile::Parquet(Box::new(ArrowWriter::try_new(file, schema.clone(), Some(settings))?))
        } else {
            OpenFile::Arrow(Box::new(FileWriter::try_new_buffered(file, &schema)?))
        };
        let mut writer = Self { file, schema };
        if let Some(before) = before {
            let before = File::open(before).with_context(|| format!("cannot open '{}'", before.display()))?;
            if parquet {
                let rows = ParquetRecordBatchReaderBuilder::try_new(before).context("it is not a Parquet file")?;
                writer.take(rows.with_batch_size(8192).build()?)?;
            } else {
                writer.take(FileReader::try_new_buffered(before, None).context("it is not an Arrow IPC file")?)?;
            }
        }
        Ok(writer)
    }

    /// Write every row of another file.
    fn take(&mut self, rows: impl RecordBatchReader) -> Result<()> {
        match self.parted(&rows.schema()) {
            Some(Both(theirs, ours)) => bail!("it has {theirs} where they have {ours}"),
            Some(Left(theirs)) => bail!("it also has {theirs}"),
            Some(Right(ours)) => bail!("they also have {ours}"),
            None => {}
        }
        for batch in rows {
            self.write(&batch?)?;
        }
        Ok(())
    }

    /// The first value that some columns have otherwise than the file, and what the file has there.
    fn parted(&self, columns: &Schema) -> Option<EitherOrBoth<String>> {
        let columns = held(columns, matches!(self.file, OpenFile::Parquet(_)));
        let mut pairs = values(columns.fields(), "").into_iter().zip_longest(values(self.schema.fields(), ""));
        pairs.find(|pair| pair.as_ref().left() != pair.as_ref().right())
    }

    /// Write the rows of one batch.
    ///
    /// # Errors
    /// If its columns are not those of the file.
    pub fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        if let Some(parted) = self.parted(batch.schema_ref()) {
            let (now, before) = parted.or("nothing".to_string(), "nothing".to_string());
            bail!("the predictions change their columns on the way, from {before} to {now}");
        }
        let columns = batch.columns().iter().zip(self.schema.fields());
        let columns = columns.map(|(column, field)| cast(column, field.data_type())).collect::<Result<_, _>>()?;
        let batch = RecordBatch::try_new(self.schema.clone(), columns)?;
        match &mut self.file {
            OpenFile::Parquet(file) => file.write(&batch)?,
            OpenFile::Arrow(file) => file.write(&batch)?,
        }
        Ok(())
    }

    /// Write what a reader needs to find the rows. Without it the file is none.
    pub fn close(self) -> Result<()> {
        match self.file {
            OpenFile::Parquet(file) => drop(file.close()?),
            OpenFile::Arrow(mut file) => file.finish()?,
        }
        Ok(())
    }
}

/// Columns as a file holds them.
fn held(schema: &Schema, parquet: bool) -> Schema {
    let fields = schema.fields().iter().map(|field| portable(field, parquet, false));
    Schema::new_with_metadata(fields.collect::<Fields>(), schema.metadata().clone())
}

/// A field that every reader takes, and every batch fits.
///
/// Anything in it may be null, whether or not the first batch says so. Arrow IPC gets values instead of dictionaries,
/// as its files hold only one for a column, and each batch brings its own. A vector in a list of records becomes a list
/// in Parquet: pyarrow cannot read one of a fixed size that is null, as are those of records that the model did not
/// read.
fn portable(field: &Field, parquet: bool, listed: bool) -> Field {
    let below = |item: &Field, listed: bool| Arc::new(portable(item, parquet, listed));
    let kind = match field.data_type() {
        Arrow::Struct(fields) => Arrow::Struct(fields.iter().map(|field| below(field, listed)).collect()),
        Arrow::List(item) => Arrow::List(below(item, true)),
        Arrow::LargeList(item) => Arrow::LargeList(below(item, true)),
        Arrow::FixedSizeList(item, _) if parquet && listed => Arrow::List(below(item, true)),
        Arrow::FixedSizeList(item, size) => Arrow::FixedSizeList(below(item, listed), *size),
        Arrow::Dictionary(_, value) if !parquet => value.as_ref().clone(),
        other => other.clone(),
    };
    Field::new(field.name(), kind, true).with_metadata(field.metadata().clone())
}

/// Every value in some columns, by its path and its type. How wide offsets are makes no difference, nor whether a
/// column has a dictionary.
fn values(fields: &Fields, path: &str) -> Vec<String> {
    fn told(field: &Field, path: String) -> Vec<String> {
        match field.data_type() {
            Arrow::Struct(fields) => values(fields, &format!("{path}.")),
            Arrow::List(item) | Arrow::LargeList(item) => told(item, format!("{path}[]")),
            Arrow::FixedSizeList(item, size) => told(item, format!("{path}[{size}]")),
            Arrow::Dictionary(_, value) => told(&Field::new("", value.as_ref().clone(), true), path),
            Arrow::Utf8 | Arrow::LargeUtf8 | Arrow::Utf8View => vec![format!("'{path}' (String)")],
            Arrow::LargeBinary | Arrow::BinaryView => vec![format!("'{path}' (Binary)")],
            other => vec![format!("'{path}' ({other})")],
        }
    }
    fields.iter().flat_map(|field| told(field, format!("{path}{}", field.name()))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Array, ArrayRef, AsArray, FixedSizeListArray, Float32Array, StructArray};
    use arrow::array::{DictionaryArray, LargeListArray, StringArray};
    use arrow::buffer::{NullBuffer, OffsetBuffer};
    use arrow::datatypes::Int32Type;

    /// Three records in lists of two and one, the second of them null, with a vector each. And a label of each list.
    fn rows(labels: [&str; 2]) -> RecordBatch {
        let item = Arc::new(Field::new_list_field(Arrow::Float32, false));
        let place = FixedSizeListArray::new(
            item,
            2,
            Arc::new(Float32Array::from_iter_values((0..6).map(|at| at as f32))),
            None,
        );
        let present = Float32Array::from(vec![0.5; 3]);
        let fields = Fields::from(vec![
            Field::new("place", place.data_type().clone(), false),
            Field::new("present", Arrow::Float32, false),
        ]);
        let nulls = NullBuffer::from(vec![true, false, true]);
        let records = StructArray::new(fields, vec![Arc::new(place), Arc::new(present)], Some(nulls));
        let item = Arc::new(Field::new_list_field(records.data_type().clone(), true));
        let orders = LargeListArray::new(item, OffsetBuffer::from_lengths([2, 1]), Arc::new(records), None);
        let labels: DictionaryArray<Int32Type> = labels.into_iter().collect();
        RecordBatch::try_from_iter([("orders", Arc::new(orders) as ArrayRef), ("label", Arc::new(labels))]).unwrap()
    }

    fn read(path: &Path, parquet: bool) -> RecordBatch {
        let file = File::open(path).unwrap();
        let batches: Vec<_> = if parquet {
            ParquetRecordBatchReaderBuilder::try_new(file).unwrap().build().unwrap().map(Result::unwrap).collect()
        } else {
            FileReader::try_new(file, None).unwrap().map(Result::unwrap).collect()
        };
        arrow::compute::concat_batches(&batches[0].schema(), &batches).unwrap()
    }

    #[test]
    fn a_file_grows_by_batches_of_any_dictionary_and_of_null_records() {
        let folder = std::env::temp_dir().join(format!("relflow-write-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        for parquet in [true, false] {
            let [first, second] = ["first", "second"].map(|name| folder.join(name));
            let batches = [rows(["web", "shop"]), rows(["shop", "phone"])];
            let mut writer = Writer::create(&first, parquet, batches[0].schema_ref(), None).unwrap();
            batches.iter().for_each(|batch| writer.write(batch).unwrap());
            writer.close().unwrap();
            let mut writer = Writer::create(&second, parquet, batches[0].schema_ref(), Some(&first)).unwrap();
            writer.write(&batches[0]).unwrap();
            writer.close().unwrap();
            let found = read(&second, parquet);
            assert_eq!(found.num_rows(), 6);
            let labels = cast(&found["label"], &Arrow::Utf8).unwrap();
            let wanted = StringArray::from(vec!["web", "shop", "shop", "phone", "web", "shop"]);
            assert_eq!(labels.as_string::<i32>(), &wanted);
            let records = found["orders"].as_list::<i64>().values().as_struct().clone();
            assert_eq!((records.len(), records.null_count()), (9, 3));
            let sized = matches!(records.column(0).data_type(), Arrow::FixedSizeList(..));
            assert_eq!(sized, !parquet, "only Arrow IPC keeps the size of a vector in a record");
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn files_of_the_same_values_are_one_whatever_holds_them() {
        let told = |kind: Arrow| values(&Fields::from(vec![Field::new("x", kind, true)]), "");
        let list = |kind| Arrow::List(Arc::new(Field::new("element", kind, true)));
        assert_eq!(told(Arrow::Utf8), told(Arrow::Dictionary(Box::new(Arrow::Int32), Box::new(Arrow::LargeUtf8))));
        assert_eq!(
            told(list(Arrow::Utf8View)),
            told(Arrow::LargeList(Arc::new(Field::new_list_field(Arrow::Utf8, false))))
        );
        assert_ne!(told(list(Arrow::Utf8)), told(Arrow::Utf8));
        assert_ne!(told(Arrow::Float32), told(Arrow::Float64));
        assert_eq!(
            told(list(Arrow::Struct(Fields::from(vec![Field::new("y", Arrow::Int8, true)])))),
            ["'x[].y' (Int8)"]
        );
    }
}
