//! Parallel reads, shuffling and encoding, in an order that only the seed decides.

use anyhow::{Context, Result, ensure};
use arrow::array::RecordBatch;
use arrow::compute::interleave_record_batch;
use itertools::Itertools;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::panic::resume_unwind;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, sync_channel};
use std::thread::{self, JoinHandle};
use std::{iter, vec};

use crate::connect::{Connector, Scan};
use crate::data::encode::{self, Batch, BatchEncoder};
use crate::data::frame::{Fault, Frame};
use crate::data::mask::DrawKey;
use crate::data::profile::{Profile, Profiler};
use crate::schema::Schema;
use crate::schema::rules::Split;

/// A step every batch passes through before the model reads it, such as a Python preprocessor.
pub trait BatchStep: Send + Sync {
    fn apply(&self, batch: RecordBatch) -> Result<RecordBatch>;

    /// Addresses the step reads, if it knows. `None` reads every column.
    fn fields(&self) -> Option<Vec<String>> {
        None
    }
}

/// A source together with the steps its batches pass through, and how to read it where it says.
#[derive(Clone)]
pub struct Source {
    pub connector: Arc<dyn Connector>,
    pub steps: Vec<Arc<dyn BatchStep>>,
    /// Parts read at once, or as many as [`threads`] says.
    pub readers: Option<usize>,
    /// Rows read at a time, or [`CHUNK`].
    pub chunk: Option<usize>,
}

impl Source {
    pub fn new(connector: Arc<dyn Connector>) -> Self {
        Self { connector, steps: Vec::new(), readers: None, chunk: None }
    }

    /// Read what `fields` and every step need. A step that cannot say what it reads needs it all.
    fn scan(&self, mut fields: Vec<String>) -> Scan {
        let rows = self.chunk.unwrap_or(CHUNK);
        for step in &self.steps {
            match step.fields() {
                Some(more) => fields.extend(more),
                None => return Scan { fields: None, rows },
            }
        }
        Scan { fields: Some(fields), rows }
    }

    /// Read `parts`, a few at once: one after another if they are `ordered`, and otherwise a batch from each in turn.
    fn read(&self, parts: Vec<usize>, scan: Scan, ordered: bool) -> Parts {
        let readers = self.readers.unwrap_or_else(threads).max(1);
        Parts { source: self.clone(), scan, waiting: parts.into_iter(), open: VecDeque::new(), readers, ordered }
    }

    /// Read one part on a thread of its own, a few batches ahead of whoever takes them.
    fn open(&self, part: usize, scan: &Scan) -> OpenPart {
        let (send, batches) = sync_channel(2);
        let (source, scan) = (self.clone(), scan.clone());
        let reader = thread::spawn(move || {
            for batch in source.connector.read(part, &scan)? {
                let batch = source.steps.iter().try_fold(batch?, |batch, step| step.apply(batch))?;
                if batch.num_rows() > 0 && send.send(batch).is_err() {
                    // Nobody wants more.
                    break;
                }
            }
            Ok(())
        });
        OpenPart { batches, reader }
    }
}

/// Rows read from a source at a time, unless it says how many.
const CHUNK: usize = 8192;

/// Threads that read a source, or that encode its rows, unless their number is given: a quarter of the cores, up to 4.
pub fn threads() -> usize {
    (thread::available_parallelism().map_or(4, usize::from) / 4).clamp(1, 4)
}

/// Addresses the model reads: its inputs, and its targets when `truths` are needed.
pub fn addresses(schema: &Schema, truths: bool) -> Vec<String> {
    let mut found = Vec::new();
    for (leaf, _) in schema.leaves.iter().enumerate().filter(|(_, leaf)| truths || leaf.input) {
        found.extend(schema.columns(leaf, true));
    }
    for (branch, node) in schema.branches.iter().enumerate() {
        if let Some(index) = &node.index {
            found.extend(schema.reaches(branch, &index.path, true));
        }
        if !truths && branch > 0 {
            // It may hold only targets, and its lists still say where its records are.
            found.extend(schema.record_addresses(branch, true));
        }
    }
    // Columns that say which records a rule chooses. A prediction needs only those of the rules that ask.
    for rule in schema.rules.iter().filter(|rule| truths || rule.active(Split::Predict)) {
        found.extend(rule.query.iter().flat_map(|query| schema.reaches(rule.branch, query, true)));
    }
    found
}

/// The batches of some parts of a source, in an order that depends only on the parts, never on which thread is faster.
struct Parts {
    source: Source,
    scan: Scan,
    /// Parts no thread reads yet.
    waiting: vec::IntoIter<usize>,
    /// Parts being read, the one whose turn is next first.
    open: VecDeque<OpenPart>,
    /// How many to read at once.
    readers: usize,
    /// Take each part to its end before the next, rather than a batch from each in turn.
    ordered: bool,
}

/// A part, and the thread that reads it.
struct OpenPart {
    batches: Receiver<RecordBatch>,
    reader: JoinHandle<Result<()>>,
}

impl Iterator for Parts {
    type Item = Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            while self.open.len() < self.readers
                && let Some(part) = self.waiting.next()
            {
                self.open.push_back(self.source.open(part, &self.scan));
            }
            let part = self.open.pop_front()?;
            if let Ok(batch) = part.batches.recv() {
                match self.ordered {
                    true => self.open.push_front(part),
                    false => self.open.push_back(part),
                }
                return Some(Ok(batch));
            }
            // The part came to its end, unless something went wrong.
            if let Err(error) = joined(part.reader) {
                return Some(Err(error));
            }
        }
    }
}

/// Work on each of some jobs, about `workers` at once on threads of their own. The results come in the order of the
/// jobs, and threads start no more than that many jobs ahead of whoever takes the results.
fn parallel<J: Send + 'static, T: Send + 'static>(
    jobs: impl Iterator<Item = J> + Send + 'static,
    workers: usize,
    work: impl Fn(J) -> T + Send + Sync + 'static,
) -> impl Iterator<Item = T> + Send {
    let (send, started) = sync_channel(workers);
    let work = Arc::new(work);
    let mut starting = Some(thread::spawn(move || {
        for job in jobs {
            let work = work.clone();
            if send.send(thread::spawn(move || work(job))).is_err() {
                // Nobody wants more.
                break;
            }
        }
    }));
    iter::from_fn(move || match started.recv() {
        Ok(job) => Some(joined(job)),
        Err(_) => {
            starting.take().map(joined);
            None
        }
    })
}

/// What a thread made. If it panicked, so does this one.
fn joined<T>(thread: JoinHandle<T>) -> T {
    thread.join().unwrap_or_else(|panic| resume_unwind(panic))
}

/// How much of a source one pass reads, as `rf.Data`'s `sample` says it. Python's int is a number of rows and its float
/// a share, as they are in JSON.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(untagged, expecting = "invalid type: expected a share of the rows or a number of them")]
pub enum SampleSize {
    /// At most this many rows: an epoch's first after shuffling, or a source's first in order.
    Rows(usize),
    /// Each row with this chance.
    Share(f64),
    /// Every row.
    #[default]
    All,
}

impl SampleSize {
    /// The chance that each row is read.
    pub fn keep(self) -> f64 {
        match self {
            Self::Share(share) => share,
            Self::Rows(_) | Self::All => 1.0,
        }
    }

    /// The most rows read, if there is a most.
    pub fn most(self) -> Option<usize> {
        match self {
            Self::Rows(rows) => Some(rows),
            Self::Share(_) | Self::All => None,
        }
    }
}

/// Measure what is in a source, in its order, as much of it as `take` says: each row is read with the chance a
/// share gives, drawn from `seed`, and a number of rows caps how many are read.
pub fn profile(schema: &Arc<Schema>, source: &Source, take: SampleSize, seed: u64) -> Result<Profile> {
    let mut profiler = Profiler::new(schema.clone(), encode::bind(schema)?)?;
    let draw = Draw { batch_size: CHUNK, shuffle: 0, seed, keep: take.keep(), most: take.most() };
    for batch in TrainingPass::new(schema, source, &draw, 0)? {
        profiler.observe(&Frame::new(schema, &batch?, true)?)?;
    }
    profiler.finish(source.connector.schema()?, take)
}

/// How training examples are drawn.
#[derive(Clone, Debug)]
pub struct Draw {
    /// Rows per batch.
    pub batch_size: usize,
    /// Rows held to shuffle among. Each waits among this many others and leaves in random order. 0 keeps the source's
    /// order.
    pub shuffle: usize,
    pub seed: u64,
    /// Chance that each row is read at all.
    pub keep: f64,
    /// Most rows in one pass, counted as they leave the pool.
    pub most: Option<usize>,
}

/// One pass over a source as training draws it: the batches the seed and the epoch decide, before they are encoded.
struct TrainingPass {
    reads: Parts,
    draw: Draw,
    rng: StdRng,
    /// Batches read, some of whose rows are still in the pool.
    held: Vec<RecordBatch>,
    /// Rows that wait to be drawn, by batch and row in it.
    pool: Vec<(usize, usize)>,
    /// The rows of each training batch that has been drawn.
    drawn: VecDeque<Vec<(usize, usize)>>,
    /// How many rows the pass may still give.
    left: usize,
}

impl TrainingPass {
    fn new(schema: &Arc<Schema>, source: &Source, draw: &Draw, epoch: u64) -> Result<Self> {
        ensure!(draw.batch_size > 0, "batch_size must be positive");
        let mut rng = StdRng::seed_from_u64(draw.seed ^ epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut parts: Vec<usize> = (0..source.connector.parts()?).collect();
        if draw.shuffle > 0 {
            parts.shuffle(&mut rng);
        }
        let reads = source.read(parts, source.scan(addresses(schema, true)), draw.shuffle == 0);
        Ok(Self::of(reads, draw, rng))
    }

    fn of(reads: Parts, draw: &Draw, rng: StdRng) -> Self {
        let left = draw.most.unwrap_or(usize::MAX);
        Self { reads, draw: draw.clone(), rng, held: Vec::new(), pool: Vec::new(), drawn: VecDeque::new(), left }
    }

    /// Fill the pool to twice the rows it is to hold, and by a batch at least, mix it, and draw what is over from it: all
    /// of it at the end of the source.
    fn mix(&mut self) -> Result<()> {
        // Let go of the batches whose rows have all been drawn.
        let (mut held, mut moved) = (Vec::new(), HashMap::new());
        for (batch, _) in &mut self.pool {
            let old = *batch;
            *batch = *moved.entry(old).or_insert_with(|| {
                held.push(self.held[old].clone());
                held.len() - 1
            });
        }
        self.held = held;
        let Draw { batch_size, shuffle, keep, .. } = self.draw;
        let mut ended = false;
        while !ended && self.pool.len() < shuffle + shuffle.max(batch_size) {
            let Some(batch) = self.reads.next().transpose()? else {
                ended = true;
                continue;
            };
            ensure!(
                self.held.first().is_none_or(|first| first.schema() == batch.schema()),
                "a source changed its columns between batches. Make every batch use one schema"
            );
            let kept = (0..batch.num_rows()).filter(|_| keep >= 1.0 || self.rng.random::<f64>() < keep);
            self.pool.extend(kept.map(|row| (self.held.len(), row)));
            self.held.push(batch);
        }
        if shuffle > 0 {
            self.pool.shuffle(&mut self.rng);
        }
        let over = if ended { self.pool.len() } else { (self.pool.len() - shuffle) / batch_size * batch_size };
        self.drawn.extend(self.pool[..over].chunks(batch_size).map(<[_]>::to_vec));
        self.pool.drain(..over);
        Ok(())
    }
}

impl Iterator for TrainingPass {
    type Item = Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.left == 0 {
            return None;
        }
        if self.drawn.is_empty()
            && let Err(error) = self.mix()
        {
            return Some(Err(error));
        }
        let mut rows = self.drawn.pop_front()?;
        rows.truncate(self.left);
        self.left -= rows.len();
        let held: Vec<&RecordBatch> = self.held.iter().collect();
        Some(interleave_record_batch(&held, &rows).context("batches of one source have different columns"))
    }
}

/// One pass over a source as encoded batches. Training shuffles and augments them. Any other `split` keeps the source's
/// order and its values as they are, and its tasks choose the same records in every epoch.
pub fn epoch(
    encoder: &Arc<BatchEncoder>,
    source: &Source,
    draw: &Draw,
    workers: usize,
    split: Split,
    epoch: u64,
) -> Result<impl Iterator<Item = Result<Batch>> + Send + use<>> {
    let (shuffle, epoch) = if split == Split::Train { (draw.shuffle, epoch) } else { (0, 0) };
    let rows = TrainingPass::new(&encoder.schema, source, &Draw { shuffle, ..draw.clone() }, epoch)?;
    let (encoder, seed) = (encoder.clone(), draw.seed);
    let encode = move |(ordinal, rows): (u64, Result<RecordBatch>)| {
        let key = DrawKey { seed, split, epoch, ordinal };
        encoder.examples(&Frame::drawn(&encoder.schema, &rows?, true, &key)?, &key)
    };
    Ok(parallel((0..).zip(rows), workers, encode))
}

/// The heaviest batch of each of `sizes` rows in the first pass of a fit that draws as `draw` does, by the slots
/// the model reads of it ([`Frame::slots`]). At `draw.batch_size` rows these are the fit's own batches, the same seed
/// drawing the same rows. At fewer they are the parts of those batches, in the order drawn: the batches of a fit
/// at that many rows, but for where the ends of its pool fall. `None` for every size where the source has no rows.
///
/// Reads the source as an epoch does, for the `draw.most` rows the pass takes first where it gives a number, and
/// encodes nothing.
pub fn heaviest(
    schema: &Arc<Schema>,
    source: &Source,
    draw: &Draw,
    sizes: &[usize],
) -> Result<Vec<Option<RecordBatch>>> {
    let mut found: Vec<Option<(u64, RecordBatch)>> = vec![None; sizes.len()];
    for batch in TrainingPass::new(schema, source, draw, 0)? {
        let batch = batch?;
        let slots = Frame::nested(schema, &batch)?.slots(schema);
        for (&size, found) in sizes.iter().zip(&mut found) {
            let size = size.max(1);
            for (part, slots) in slots.chunks(size).enumerate() {
                let sum = slots.iter().sum::<u64>();
                // The first of the heaviest, should several weigh the same.
                if found.as_ref().is_none_or(|(most, _)| sum > *most) {
                    *found = Some((sum, batch.slice(part * size, slots.len())));
                }
            }
        }
    }
    Ok(found.into_iter().map(|found| found.map(|(_, batch)| batch)).collect())
}

/// Rows to predict: what was read, how it nests, and its encoding.
pub struct Request {
    pub rows: RecordBatch,
    pub frame: Frame,
    pub batch: Batch,
    pub faults: Vec<Fault>,
}

impl Request {
    pub fn new(encoder: &BatchEncoder, rows: RecordBatch) -> Result<Self> {
        let frame = Frame::new(&encoder.schema, &rows, false)?;
        let (batch, faults) = encoder.inputs_of(&frame)?;
        Ok(Self { rows, frame, batch, faults })
    }
}

/// A source in its own order, encoded for prediction a few chunks ahead of the model. `keep` names columns to carry
/// along, and `rows` says the most rows of a request, asked anew for each.
pub fn requests<F: Fn() -> usize + Clone + Send + 'static>(
    encoder: &Arc<BatchEncoder>,
    source: &Source,
    keep: &[String],
    rows: F,
) -> Result<impl Iterator<Item = Result<Request>> + Send + use<F>> {
    let mut fields = addresses(&encoder.schema, false);
    fields.extend(keep.iter().map(|name| format!("/{name}")));
    let parts = (0..source.connector.parts()?).collect();
    let reads = source.read(parts, source.scan(fields), true);
    let chunks = reads.map_ok(move |batch| cut(batch, rows.clone())).flatten_ok();
    let encoder = encoder.clone();
    let encode = move |chunk: Result<RecordBatch>| Request::new(&encoder, chunk?);
    Ok(parallel(chunks, threads(), encode))
}

/// A batch in parts, each of the most rows that `rows` says when it is cut.
fn cut(batch: RecordBatch, rows: impl Fn() -> usize) -> impl Iterator<Item = RecordBatch> {
    let mut start = 0;
    iter::from_fn(move || {
        let count = rows().min(batch.num_rows() - start);
        let part = (count > 0).then(|| batch.slice(start, count));
        start += count;
        part
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::connect::Memory;
    use arrow::array::{AsArray, Float64Array};
    use arrow::datatypes::{DataType as Arrow, Field, Float64Type};
    use std::panic::catch_unwind;
    use std::time::Duration;

    fn memory(parts: usize, rows: usize) -> Source {
        let schema = Arc::new(arrow::datatypes::Schema::new(vec![Field::new("a", Arrow::Float64, true)]));
        let batches = (0..parts).map(|part| {
            let values: Float64Array = (0..rows).map(|row| Some((part * rows + row) as f64)).collect();
            RecordBatch::try_new(schema.clone(), vec![Arc::new(values)]).unwrap()
        });
        Source::new(Arc::new(Memory { batches: batches.collect(), schema: schema.clone() }))
    }

    fn values(batch: &RecordBatch) -> Vec<f64> {
        batch.column(0).as_primitive::<Float64Type>().values().to_vec()
    }

    /// Rows written as JSON lines, read with `fields`.
    fn rows(fields: Vec<Field>, lines: &str) -> RecordBatch {
        let schema = Arc::new(arrow::datatypes::Schema::new(fields));
        let mut reader = arrow::json::ReaderBuilder::new(schema).build(lines.as_bytes()).unwrap();
        reader.next().unwrap().unwrap()
    }

    fn list(item: Arrow) -> Arrow {
        Arrow::List(Arc::new(Field::new("item", item, true)))
    }

    #[test]
    fn a_batch_is_cut_by_what_there_is_room_for_at_the_time() {
        let values: arrow::array::ArrayRef = Arc::new(Float64Array::from(vec![0.0; 10]));
        let batch = RecordBatch::try_from_iter([("a", values)]).unwrap();
        let room = std::cell::Cell::new(4);
        let mut parts = cut(batch, || room.get());
        assert_eq!(parts.next().unwrap().num_rows(), 4);
        room.set(5);
        let rest: Vec<usize> = parts.map(|part| part.num_rows()).collect();
        assert_eq!(rest, [5, 1]);
    }

    #[test]
    fn the_heaviest_batches_are_the_ones_a_pass_draws() {
        use crate::schema::Node;
        let items = Node::branch("items", Some(4), vec![Node::leaf("price", "number")]);
        let schema = Arc::new(crate::schema::tests::schema(vec![items], 1).unwrap());
        let fields = || {
            vec![Field::new("items", list(Arrow::Struct(vec![Field::new("price", Arrow::Float64, true)].into())), true)]
        };
        let part = |lengths: &[usize]| {
            let line = |length: usize| format!(r#"{{"items": [{}]}}"#, vec![r#"{"price": 1.5}"#; length].join(", "));
            rows(fields(), &lengths.iter().map(|&length| line(length)).collect::<Vec<_>>().join("\n"))
        };
        // Lists of 9 and 6 items count as the 4 their branch keeps.
        let batches = vec![part(&[1, 9, 0, 3, 2, 0]), part(&[4, 6, 1, 0, 0, 2, 1])];
        let source = Source::new(Arc::new(Memory { schema: batches[0].schema(), batches }));
        let kept = |batch: &RecordBatch| -> Vec<usize> {
            let lengths =
                batch.column(0).as_list::<i32>().offsets().windows(2).map(|pair| (pair[1] - pair[0]) as usize);
            lengths.map(|length| length.min(4)).collect()
        };
        // In the source's order the batches of four hold 1 4 0 3, 2 0 4 4, 1 0 0 2 and 1.
        let draw = Draw { batch_size: 4, shuffle: 0, seed: 3, keep: 1.0, most: None };
        let found = heaviest(&schema, &source, &draw, &[4, 2, 1, 100]).unwrap();
        let found: Vec<Vec<usize>> = found.iter().map(|batch| kept(batch.as_ref().unwrap())).collect();
        // Whole batches; their halves; one row, the first of three that weigh the same; and no batch longer than drawn.
        assert_eq!(found, [vec![2, 0, 4, 4], vec![4, 4], vec![4], vec![2, 0, 4, 4]]);
        // Shuffled, the heaviest batch is the heaviest of those the same seed draws for an epoch.
        let draw = Draw { batch_size: 4, shuffle: 5, seed: 3, keep: 1.0, most: None };
        let found = heaviest(&schema, &source, &draw, &[4]).unwrap();
        let pass = TrainingPass::new(&schema, &source, &draw, 0).unwrap();
        let drawn: Vec<Vec<usize>> = pass.map(|batch| kept(&batch.unwrap())).collect();
        assert_eq!(drawn.concat().len(), 13);
        let most = drawn.iter().map(|batch| batch.iter().sum::<usize>()).max().unwrap();
        let first = drawn.iter().find(|batch| batch.iter().sum::<usize>() == most).unwrap();
        assert_eq!(&kept(found[0].as_ref().unwrap()), first);
        // A pass of at most 8 rows weighs the first 8 the seed draws.
        let draw = Draw { most: Some(8), ..draw };
        let found = heaviest(&schema, &source, &draw, &[4]).unwrap();
        let heavier =
            if drawn[1].iter().sum::<usize>() > drawn[0].iter().sum::<usize>() { &drawn[1] } else { &drawn[0] };
        assert_eq!(&kept(found[0].as_ref().unwrap()), heavier);
        let empty = Source::new(Arc::new(Memory {
            schema: Arc::new(arrow::datatypes::Schema::new(fields())),
            batches: vec![],
        }));
        assert_eq!(heaviest(&schema, &empty, &draw, &[4, 2]).unwrap(), [None, None]);
    }

    #[test]
    fn work_on_several_threads_keeps_the_order_of_its_jobs() {
        let work = |job: u64| {
            // Some jobs take longer than those after them.
            thread::sleep(Duration::from_millis(if job.is_multiple_of(3) { 2 } else { 0 }));
            job
        };
        for workers in [0, 1, 4] {
            assert_eq!(parallel(0..20, workers, work).collect::<Vec<_>>(), (0..20).collect::<Vec<_>>());
            // Nobody has to take them all.
            assert_eq!(parallel(30.., workers, work).take(2).collect::<Vec<_>>(), [30, 31]);
        }
        // Whoever takes the results hears of a thread that panicked, whether it worked or made the jobs.
        let refuse = |job: u64| assert_ne!(job, 1);
        assert!(catch_unwind(|| parallel(0..3, 2, refuse).count()).is_err());
        assert!(catch_unwind(|| parallel((0..3).map(refuse), 2, |()| ()).count()).is_err());
    }

    fn read(source: &Source, parts: usize, rows: usize, readers: usize, ordered: bool) -> Parts {
        let source = Source { readers: Some(readers), ..source.clone() };
        source.read((0..parts).collect(), Scan { fields: None, rows }, ordered)
    }

    #[test]
    fn ordered_reads_keep_the_order_of_parts() {
        let seen: Vec<f64> = read(&memory(5, 7), 5, 3, 3, true).flat_map(|batch| values(&batch.unwrap())).collect();
        assert_eq!(seen, (0..35).map(f64::from).collect::<Vec<_>>());
    }

    #[test]
    fn a_part_that_cannot_be_read_ends_the_pass_with_why() {
        struct Broken;
        impl BatchStep for Broken {
            fn apply(&self, batch: RecordBatch) -> Result<RecordBatch> {
                ensure!(values(&batch)[0] < 7.0, "a step fails");
                Ok(batch)
            }
        }
        let source = Source { steps: vec![Arc::new(Broken)], ..memory(5, 7) };
        let mut reads = read(&source, 5, 7, 2, true);
        assert_eq!(values(&reads.next().unwrap().unwrap()).len(), 7);
        assert_eq!(reads.next().unwrap().unwrap_err().to_string(), "a step fails");
    }

    #[test]
    fn shuffling_keeps_every_row_once_and_repeats_with_its_seed() {
        let draw = Draw { batch_size: 8, shuffle: 20, seed: 3, keep: 1.0, most: None };
        let run = |seed: u64, readers: usize| -> Vec<Vec<f64>> {
            let reads = read(&memory(6, 17), 6, 5, readers, false);
            let pass = TrainingPass::of(reads, &draw, StdRng::seed_from_u64(seed));
            pass.map(|batch| values(&batch.unwrap())).collect()
        };
        let first = run(1, 3);
        assert_eq!(first, run(1, 3));
        assert_ne!(first, run(2, 3));
        assert!(first[..first.len() - 1].iter().all(|batch| batch.len() == 8));
        let mut all: Vec<f64> = first.concat();
        all.sort_by(f64::total_cmp);
        assert_eq!(all, (0..102).map(f64::from).collect::<Vec<_>>());
    }

    #[test]
    fn a_pass_gives_every_row_however_few_it_shuffles_among() {
        // Six parts of 16 rows: whole batches of 1, 8, 16 and 48, and none of 200.
        for batch_size in [1, 8, 16, 48, 200] {
            for shuffle in [0, 1, 7, 8, 48, 95, 96, 1000] {
                let draw = Draw { batch_size, shuffle, seed: 3, keep: 1.0, most: None };
                let pass = TrainingPass::of(read(&memory(6, 16), 6, 16, 1, false), &draw, StdRng::seed_from_u64(5));
                let mut all: Vec<f64> = pass.flat_map(|batch| values(&batch.unwrap())).collect();
                all.sort_by(f64::total_cmp);
                assert_eq!(all, (0..96).map(f64::from).collect::<Vec<_>>(), "batches of {batch_size}, among {shuffle}");
            }
        }
    }
}
