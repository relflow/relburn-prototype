//! Parquet in object stores: S3, Google Cloud Storage, Azure and plain HTTP.

use anyhow::{Context, Result, ensure};
use arrow::array::{RecordBatch, RecordBatchReader};
use arrow::datatypes::SchemaRef;
use arrow::error::ArrowError;
use bytes::Bytes;
use futures::future::{BoxFuture, ready};
use futures::{FutureExt, StreamExt, TryStreamExt, stream};
use glob::Pattern;
use object_store::path::Path;
use object_store::{ObjectMeta, ObjectStore, ObjectStoreExt, ObjectStoreScheme};
use parquet::arrow::ParquetRecordBatchStreamBuilder;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
use parquet::arrow::async_reader::{AsyncFileReader, ParquetRecordBatchStream};
use parquet::errors::{ParquetError, Result as Read};
use parquet::file::metadata::{ParquetMetaData, ParquetMetaDataReader};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, LazyLock};
use tokio::runtime::{Builder, Runtime};
use url::Url;

use super::parquet::{Files, narrow};
use super::{BatchStream, Connector, Scan};

/// Files read at once while opening.
const PARALLEL: usize = 16;
/// Bytes fetched from the end of a file in the hope that its footer is among them.
const FOOTER: usize = 64 * 1024;

static RUNTIME: LazyLock<Runtime> = LazyLock::new(|| {
    let mut runtime = Builder::new_multi_thread();
    runtime.worker_threads(2).thread_name("relflow-io").enable_all().build().expect("cannot start the I/O runtime")
});

/// One object, read by byte range.
#[derive(Clone)]
struct Object {
    store: Arc<dyn ObjectStore>,
    path: Path,
    size: u64,
}

fn failed(error: object_store::Error) -> ParquetError {
    ParquetError::External(Box::new(error))
}

impl AsyncFileReader for Object {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Read<Bytes>> {
        async move { self.store.get_range(&self.path, range).await.map_err(failed) }.boxed()
    }

    fn get_byte_ranges(&mut self, ranges: Vec<Range<u64>>) -> BoxFuture<'_, Read<Vec<Bytes>>> {
        async move { self.store.get_ranges(&self.path, &ranges).await.map_err(failed) }.boxed()
    }

    fn get_metadata<'a>(&'a mut self, _: Option<&'a ArrowReaderOptions>) -> BoxFuture<'a, Read<Arc<ParquetMetaData>>> {
        let size = self.size;
        let reader = ParquetMetaDataReader::new().with_prefetch_hint(Some(FOOTER));
        async move { reader.load_and_finish(self, size).await.map(Arc::new) }.boxed()
    }
}

/// Open URLs such as `s3://shop/orders/`, each a file, a folder or a glob, as one source. Each store has the settings and
/// credentials that the environment gives it, and those `saved` elsewhere, by the names that the environment has for them.
pub fn open(urls: &[String], saved: Vec<(String, String)>) -> Result<Arc<dyn Connector>> {
    let set =
        std::env::vars_os().filter_map(|(name, value)| Some((name.into_string().ok()?, value.into_string().ok()?)));
    let of_a_store = |name: &str| ["AWS_", "AZURE_", "GOOGLE_"].iter().any(|store| name.starts_with(store));
    let environment: Vec<_> = set.filter(|(name, _)| of_a_store(name)).chain(saved).collect();
    // One client for each store, which keeps its connections and its credentials.
    let mut stores: HashMap<String, Arc<dyn ObjectStore>> = HashMap::new();
    let mut places = Vec::with_capacity(urls.len());
    for url in urls {
        let url = Url::parse(url)?;
        let (_, path) = ObjectStoreScheme::parse(&url)?;
        let root = url.as_str().trim_end_matches('/').trim_end_matches(path.as_ref()).to_string();
        if !stores.contains_key(&root) {
            let (store, _) = object_store::parse_url_opts(&url, environment.clone())?;
            stores.insert(root.clone(), store.into());
        }
        places.push((stores[&root].clone(), path));
    }
    from_stores(places)
}

/// Open paths, folders or globs of object stores as one source.
fn from_stores(places: Vec<(Arc<dyn ObjectStore>, Path)>) -> Result<Arc<dyn Connector>> {
    let load = |mut object: Object| async move {
        let metadata = ArrowReaderMetadata::load_async(&mut object, ArrowReaderOptions::new()).await;
        let metadata = metadata.with_context(|| format!("'{}' is not a Parquet file", object.path))?;
        anyhow::Ok((object, metadata))
    };
    RUNTIME.block_on(async {
        let found = stream::iter(places).map(|(store, path)| find(store, path)).buffered(PARALLEL);
        let found: Vec<Vec<Object>> = found.try_collect().await?;
        let files = stream::iter(found.into_iter().flatten()).map(load).buffered(PARALLEL).try_collect().await?;
        Ok(Arc::new(Files::new(files, |object: &Object| object.path.to_string())?) as _)
    })
}

/// Objects a path names, sorted: itself, everything in it if it is a folder, or everything a glob matches. A folder leaves
/// out what writers hide in it, names that start with `.` or `_`.
async fn find(store: Arc<dyn ObjectStore>, path: Path) -> Result<Vec<Object>> {
    let object = |found: ObjectMeta| Object { store: store.clone(), path: found.location, size: found.size };
    // Paths of object stores hold a `*` percent-encoded.
    let text = path.as_ref().replace("%2A", "*");
    let glob = text.contains('*').then(|| Pattern::new(&text)).transpose()?;
    if glob.is_none() {
        match store.head(&path).await {
            Ok(found) => return Ok(vec![object(found)]),
            Err(object_store::Error::NotFound { .. }) => {}
            // Windows opens no folder as a file, and calls that a lack of rights.
            Err(object_store::Error::Generic { store: "LocalFileSystem", .. }) => {}
            Err(error) => return Err(lost(error, &path)),
        }
    }
    let wanted = |found: &ObjectMeta| match &glob {
        Some(glob) => glob.matches(found.location.as_ref()),
        None => {
            let below = found.location.prefix_match(&path);
            below.is_some_and(|mut parts| parts.all(|part| !part.as_ref().starts_with(['.', '_'])))
        }
    };
    let folder = Path::from(text.split('/').take_while(|part| !part.contains('*')).collect::<Vec<_>>().join("/"));
    let found = store.list(Some(&folder)).try_filter(|found| ready(wanted(found))).map_ok(object);
    let mut found: Vec<Object> = found.try_collect().await.map_err(|error| lost(error, &path))?;
    ensure!(!found.is_empty(), "'{path}' matches no objects: none has that name, and none is in it");
    found.sort_by(|one, other| one.path.cmp(&other.path));
    Ok(found)
}

/// Why nothing was found at a path. Without keys, S3's client asks the machine it runs on for some, as EC2's have them.
fn lost(error: object_store::Error, path: &Path) -> anyhow::Error {
    let keyless = error.to_string().contains("169.254.169.254");
    let hint =
        ", as there are no AWS credentials. Set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, or run `aws configure`";
    anyhow::Error::from(error).context(format!("cannot find '{path}'{}", if keyless { hint } else { "" }))
}

impl Connector for Files<Object> {
    fn schema(&self) -> Result<SchemaRef> {
        Ok(self.schema())
    }

    fn parts(&self) -> Result<usize> {
        Ok(self.parts.len())
    }

    fn read(&self, part: usize, scan: &Scan) -> Result<BatchStream> {
        let (file, group) = self.parts[part];
        let (object, metadata) = self.files[file].clone();
        let reader = ParquetRecordBatchStreamBuilder::new_with_metadata(object, metadata);
        Ok(Box::new(Blocking(narrow(reader, group, scan).build()?)))
    }
}

/// An async stream read from a thread outside the runtime.
struct Blocking(ParquetRecordBatchStream<Object>);

impl Iterator for Blocking {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        Some(RUNTIME.block_on(self.0.next())?.map_err(ArrowError::from))
    }
}

impl RecordBatchReader for Blocking {
    fn schema(&self) -> SchemaRef {
        self.0.schema().clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{AsArray, Int64Array, StringArray};
    use arrow::datatypes::{DataType as Arrow, Field, Int64Type, Schema};
    use object_store::memory::InMemory;
    use parquet::arrow::ArrowWriter;

    #[test]
    fn a_glob_reads_every_object_and_only_wanted_columns() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let fields = vec![Field::new("a", Arrow::Int64, true), Field::new("b", Arrow::Utf8, true)];
        let schema = Arc::new(Schema::new(fields));
        for at in 0..3i64 {
            let a = Arc::new(Int64Array::from(vec![at * 10, at * 10 + 1]));
            let b = Arc::new(StringArray::from(vec!["x", "y"]));
            let batch = RecordBatch::try_new(schema.clone(), vec![a, b]).unwrap();
            let mut writer = ArrowWriter::try_new(Vec::new(), schema.clone(), None).unwrap();
            writer.write(&batch).unwrap();
            let bytes = writer.into_inner().unwrap();
            let path = Path::from(format!("day={at}/part.parquet"));
            RUNTIME.block_on(store.put(&path, bytes.into())).unwrap();
        }
        let source = from_stores(vec![(store.clone(), Path::from("day=*/part.parquet"))]).unwrap();
        assert_eq!(source.parts().unwrap(), 3);
        // Several paths are one source, in the order given.
        let days = ["day=2", "day=0/part.parquet"].map(|day| (store.clone(), Path::from(day)));
        let both = from_stores(days.to_vec()).unwrap();
        let first = both.read(0, &Scan::default()).unwrap().next().unwrap().unwrap();
        assert_eq!((both.parts().unwrap(), first.column(0).as_primitive::<Int64Type>().value(0)), (2, 20));
        let scan = Scan { fields: Some(vec!["/a".into()]), rows: 64 };
        let mut seen = Vec::new();
        for part in 0..3 {
            for batch in source.read(part, &scan).unwrap() {
                let batch = batch.unwrap();
                assert_eq!(batch.num_columns(), 1);
                seen.extend(batch.column(0).as_primitive::<Int64Type>().values().iter().copied());
            }
        }
        assert_eq!(seen, vec![0, 1, 10, 11, 20, 21]);
        // A folder holds every object in it but those writers hide.
        let hidden = Path::from("_SUCCESS");
        RUNTIME.block_on(store.put(&hidden, Vec::new().into())).unwrap();
        let find = |path: &str| RUNTIME.block_on(find(store.clone(), Path::from(path)));
        assert_eq!(find("").unwrap().len(), 3);
        let one = find("day=1").unwrap();
        assert_eq!(one.iter().map(|object| object.path.as_ref()).collect::<Vec<_>>(), ["day=1/part.parquet"]);
        assert!(find("day=9").is_err());
    }
}
