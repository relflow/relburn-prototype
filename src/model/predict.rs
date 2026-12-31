//! Prediction: rows in, one Arrow column per target out, nested the way the input is.

use anyhow::{Context, Error, Result, ensure};
use arrow::array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, Float32Array, LargeListArray, RecordBatch, StructArray,
    UInt32Array,
};
use arrow::compute::kernels::nullif::nullif;
use arrow::compute::{concat_batches, take};
use arrow::datatypes::{DataType as Arrow, Field, FieldRef, Fields, Schema as Columns, SchemaRef};
use burn::tensor::{DType, Device, Tensor};
use rayon::prelude::*;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::data::encode::{Batch, BatchEncoder};
use crate::data::frame::{Fault, Frame, Level};
use crate::data::load::{self, Request, Source};
use crate::leaftypes::helpers::classes::softmax;
use crate::leaftypes::{Floats, Written};
use crate::model::fit::Fit;
use crate::model::measure::{self, Evaluation};
use crate::model::network::{Network, TargetAnswer};
use crate::nn::read::{self, OutOfMemory};
use crate::nn::stream;
use crate::nn::weights::{Values, Weights};
use crate::schema::Branch;
use crate::schema::rules::Split;
use crate::tensors::state;

/// Rows that a thread of the CPU predicts at once, few enough for what it computes to stay in its core's cache.
const SHARE: usize = 16;

/// A network with fixed weights, shared by every thread that predicts.
pub struct Predictor {
    pub encoder: Arc<BatchEncoder>,
    network: Arc<Network>,
    weights: Weights,
    /// What a prediction holds of each row.
    outputs: Vec<Output>,
    /// Columns of a prediction.
    pub columns: SchemaRef,
    /// The most rows to predict at once: any number, until a card runs out of memory.
    most: Arc<AtomicUsize>,
}

/// Predictions, one row per row asked about.
pub struct Predicted {
    pub rows: RecordBatch,
    /// Rows with values no data type could read. Their predictions took those values as unreadable.
    pub faults: Vec<Fault>,
}

impl Predictor {
    pub fn new(network: Arc<Network>, values: &Values, device: &Device) -> Result<Self> {
        let weights = stream::lent(device, || Weights::new(values, &device.clone().inner()));
        let encoder = network.encoder.clone();
        let embedded = encoder.schema.branches[0].policy.embed;
        ensure!(
            encoder.schema.decoded().next().is_some() || embedded,
            "the model has no targets to predict. Declare one with predict=True, give a task a query, or embed=True"
        );
        let outputs = outputs(&encoder, 0)?;
        let mut columns: Vec<FieldRef> = outputs.iter().map(|output| output.field().clone()).collect();
        if embedded {
            ensure!(
                columns.iter().all(|column| column.name() != EMBEDDING),
                "embed=True writes a column called '{EMBEDDING}', the name of a field that is predicted. Rename the field"
            );
            let kind = embeddings(&encoder, &[], Vec::new())?.data_type().clone();
            columns.push(Arc::new(Field::new(EMBEDDING, kind, false)));
        }
        let (columns, most) = (Arc::new(Columns::new(columns)), Arc::new(AtomicUsize::new(usize::MAX)));
        Ok(Self { encoder, network, weights, outputs, columns, most })
    }

    /// The loss of these weights over a source, and every target's metrics, as [`Model::evaluate`] measures them.
    ///
    /// [`Model::evaluate`]: crate::model::Model::evaluate
    pub fn evaluate(&self, source: &Source, fit: &Fit, split: Split) -> Result<Evaluation> {
        let score = || measure::evaluate(&self.network, &self.weights, source, fit, split);
        stream::lent(&self.weights.device, score)
    }

    /// Predict rows as they are.
    pub fn run(&self, rows: RecordBatch) -> Result<Predicted> {
        self.answer(Request::new(&self.encoder, rows)?)
    }

    /// A source in its own order, encoded for [`answer`](Self::answer) a few requests ahead. `keep` names columns to
    /// carry along. A request has at most `rows` rows, and no more than a card turned out to have room for.
    pub fn requests(
        &self,
        source: &Source,
        keep: &[String],
        rows: usize,
    ) -> Result<impl Iterator<Item = Result<Request>> + Send + use<>> {
        ensure!(rows > 0, "batch_size must be positive");
        let most = self.most.clone();
        load::requests(&self.encoder, source, keep, move || rows.min(most.load(Ordering::Relaxed)))
    }

    /// Predict rows that are already encoded. The CPU shares them among all of its threads. A card takes them all at
    /// once, or in parts where it has no room for that.
    pub fn answer(&self, request: Request) -> Result<Predicted> {
        if self.weights.device != Device::flex() {
            return self.fitting(request);
        }
        let count = request.rows.num_rows();
        if count <= SHARE {
            return self.together(request);
        }
        let share = |start| {
            let rows = request.rows.slice(start, SHARE.min(count - start));
            self.together(Request::new(&self.encoder, rows)?)
        };
        let shares: Vec<_> = (0..count).into_par_iter().step_by(SHARE).map(share).collect::<Result<_>>()?;
        let rows = concat_batches(&self.columns, shares.iter().map(|share| &share.rows))?;
        // What was wrong with a row says its number among all of them.
        Ok(Predicted { rows, faults: request.faults })
    }

    /// Predict rows that are already encoded, in as few parts as the card has room for.
    fn fitting(&self, request: Request) -> Result<Predicted> {
        let (rows, faults) = (request.rows.clone(), request.faults.clone());
        let mut whole = Some(request);
        let parts = in_parts(rows.num_rows(), &self.most, |part| {
            let request = match whole.take() {
                Some(request) if part.len() == rows.num_rows() => request,
                _ => Request::new(&self.encoder, rows.slice(part.start, part.len()))?,
            };
            Ok(self.together(request)?.rows)
        });
        let parts = parts.map_err(|error| read::doing(error, || TOO_BIG.into()))?;
        Ok(Predicted { rows: concat_batches(&self.columns, &parts)?, faults })
    }

    /// Predict rows that are already encoded, all at once and on this thread.
    ///
    /// A card predicts them twice over where a tensor would have a single row. Burn merges the operations on a card, and
    /// in one answer in a hundred of such a batch it takes a value from the wrong place, without an error
    /// (burn-cubecl-fusion 0.22.1). Of 2,928 twice over, all were right.
    pub fn together(&self, mut request: Request) -> Result<Predicted> {
        let (rows, device) = (request.frame.rows, &self.weights.device);
        if *device != Device::flex() && request.batch.single() {
            let twice = concat_batches(request.rows.schema_ref(), [&request.rows, &request.rows])?;
            request = Request::new(&self.encoder, twice)?;
        }
        let mut predicted = stream::tried(device, || self.answered(request))?;
        predicted.rows = predicted.rows.slice(0, rows);
        predicted.faults.retain(|fault| fault.row < rows);
        Ok(predicted)
    }

    fn answered(&self, request: Request) -> Result<Predicted> {
        let Request { frame, batch, faults, .. } = request;
        let summary = batch.layouts.first().map(|layout| layout.summary.clone()).unwrap_or_default();
        let (columns, root) = self.decide(batch)?;
        let mut columns = nest(&frame, &columns, &self.outputs)?;
        if let Some(objects) = frame.levels[0].records.nulls() {
            // Nothing is said of a row without the object the model reads.
            let nothing = BooleanArray::new(!objects.inner(), None);
            columns = columns.iter().map(|column| nullif(column, &nothing)).collect::<Result<_, _>>()?;
        }
        if self.encoder.schema.branches[0].policy.embed {
            let summaries = root.map(read::values).transpose()?.unwrap_or_default();
            columns.push(embeddings(&self.encoder, &summary, summaries)?);
        }
        // The answers are read: what they made CubeCL's pools let go of goes back to the driver now, and not on top of
        // the batch or the training step that comes next.
        read::flush(&self.weights.device)?;
        let rows = RecordBatch::try_new_with_options(
            self.columns.clone(),
            columns,
            &arrow::array::RecordBatchOptions::new().with_row_count(Some(frame.rows)),
        )?;
        Ok(Predicted { rows, faults })
    }

    /// Each target's answers at every record of its branch, by leaf, and the root's representations.
    fn decide(&self, mut batch: Batch) -> Result<(Vec<Option<ArrayRef>>, Option<Tensor<2>>)> {
        let inferred = std::mem::take(&mut batch.inferred);
        let (answers, root) = self.network.infer(&self.weights, batch)?;
        let mut columns: Vec<Option<ArrayRef>> = vec![None; self.encoder.schema.leaves.len()];
        for (leaf, answer) in self.encoder.schema.decoded().zip(answers) {
            let address = &self.encoder.schema.leaves[leaf].address;
            let asked = inferred.get(leaf).and_then(Option::as_deref).map(Vec::as_slice);
            let column = self
                .write(leaf, answer, asked)
                .with_context(|| format!("could not write predictions of '{address}'"))?;
            columns[leaf] = Some(column);
        }
        Ok((columns, root))
    }

    /// One target's answers at every record, as a struct. `inferred` flags the records a task asks
    /// about, for a leaf that is not a target itself.
    fn write(&self, leaf: usize, answer: TargetAnswer, inferred: Option<&[bool]>) -> Result<ArrayRef> {
        let TargetAnswer { records: cells, states, answer } = answer;
        // Chances without the weights of the loss: see `balance`.
        let mut logits = first(cells, states)?;
        let weights = self.encoder.state_weights(leaf);
        logits.iter_mut().zip(weights.iter().cycle()).for_each(|(logit, weight)| *logit -= weight.ln());
        let states: Vec<f32> = logits.chunks(state::COUNT).flat_map(softmax).collect();
        let [_, width] = answer.dims();
        let answer = Floats { width, values: first(cells, answer.cast(DType::F32))? };
        let head = self.encoder.codecs[leaf].head().context("a target has no head")?;
        let mut columns = head.write(answer, &Written { cells, states: states.clone() })?;
        let present = states.iter().skip(state::VALUED).step_by(state::COUNT).copied();
        columns.push(Arc::new(Float32Array::from_iter_values(present)));
        if !self.encoder.schema.leaves[leaf].predict {
            let inferred = inferred.context("a reconstructed leaf has no inferred records")?;
            columns.push(Arc::new(BooleanArray::from(inferred.to_vec())));
        }
        let Arrow::Struct(fields) = kind(&self.encoder, leaf)? else { unreachable!("targets are structs") };
        Ok(Arc::new(StructArray::try_new(fields, columns, None)?))
    }
}

/// What to do where a card has no room for one row.
const TOO_BIG: &str = "predicting a single row: lower the length of its branches";

/// Predict `count` rows, as many at once as `most` allows. Where the card runs out of memory, it is half as many from
/// there on.
fn in_parts(
    count: usize,
    most: &AtomicUsize,
    mut predict: impl FnMut(Range<usize>) -> Result<RecordBatch>,
) -> Result<Vec<RecordBatch>> {
    let ran_out = |error: &Error| error.downcast_ref::<OutOfMemory>().is_some();
    let (mut parts, mut start) = (Vec::new(), 0);
    loop {
        let rows = most.load(Ordering::Relaxed).min(count - start);
        match predict(start..start + rows) {
            Ok(part) => {
                parts.push(part);
                start += rows;
            }
            Err(error) if rows > 1 && ran_out(&error) => {
                most.fetch_min(rows.div_ceil(2), Ordering::Relaxed);
            }
            Err(error) => return Err(error),
        }
        if start == count {
            return Ok(parts);
        }
    }
}

/// The values of the first `rows` of a tensor: those of a target's records, without the row that stands in where there
/// are none.
fn first(rows: usize, tensor: Tensor<2>) -> Result<Vec<f32>> {
    let size = rows * tensor.dims()[1];
    let mut values = read::data(tensor)?.try_into_vec()?;
    values.truncate(size);
    Ok(values)
}

/// Arrow type of one target: what its data type writes, and the probability that there is a value.
/// A leaf a task reconstructs also says which records the task asked about.
fn kind(encoder: &BatchEncoder, leaf: usize) -> Result<Arrow> {
    let head = encoder.codecs[leaf].head().context("a target has no head")?;
    let own = head.outline().output.iter().cloned().collect::<Vec<_>>();
    let present = Arc::new(Field::new("present", Arrow::Float32, false));
    let inferred =
        (!encoder.schema.leaves[leaf].predict).then(|| Arc::new(Field::new("inferred", Arrow::Boolean, false)));
    Ok(Arrow::Struct(own.into_iter().chain([present]).chain(inferred).collect()))
}

/// The column that holds what the model makes of each row.
const EMBEDDING: &str = "embedding";

/// The summary of every row, scaled to unit length: a vector as wide as the model, or a list of them where the root's
/// reduction has several outputs. `values` holds one of each list, and `lists` says which is a row's. A row without any,
/// as it has nothing to summarize, reads as zeros.
fn embeddings(encoder: &BatchEncoder, lists: &[Option<u32>], mut values: Vec<f32>) -> Result<ArrayRef> {
    let (width, outputs) = (encoder.schema.declared.width, encoder.schema.branches[0].outputs);
    for vector in values.chunks_mut(width) {
        let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt().max(1e-12);
        vector.iter_mut().for_each(|value| *value /= norm);
    }
    // Zeros after the last list stand for none.
    let none = (values.len() / (outputs * width)) as u32;
    values.resize(values.len() + outputs * width, 0.0);
    let grouped = |values: ArrayRef, size: usize| -> Result<ArrayRef> {
        let item = Arc::new(Field::new_list_field(values.data_type().clone(), false));
        Ok(Arc::new(FixedSizeListArray::try_new(item, size as i32, values, None)?))
    };
    let vectors = grouped(Arc::new(Float32Array::from(values)), width)?;
    let summaries = if outputs == 1 { vectors } else { grouped(vectors, outputs)? };
    Ok(take(&summaries, &UInt32Array::from_iter_values(lists.iter().map(|list| list.unwrap_or(none))), None)?)
}

/// One field of a branch's predictions.
enum Output {
    /// A target, by its leaf.
    Target { leaf: usize, field: FieldRef },
    /// A branch that holds some, with what each of its records does.
    Branch { branch: usize, field: FieldRef, records: Vec<Output> },
}

impl Output {
    fn field(&self) -> &FieldRef {
        let (Self::Target { field, .. } | Self::Branch { field, .. }) = self;
        field
    }
}

/// What a branch's predictions hold, as declared: its targets, and branches that have some.
fn outputs(encoder: &BatchEncoder, branch: usize) -> Result<Vec<Output>> {
    let schema = &encoder.schema;
    let Branch { leaves, children, .. } = &schema.branches[branch];
    let mut found = Vec::new();
    for &leaf in leaves.iter().filter(|&&leaf| schema.leaves[leaf].decoded) {
        let node = &schema.leaves[leaf];
        let field = Arc::new(Field::new(&node.name, kind(encoder, leaf)?, true));
        found.push((node.order, Output::Target { leaf, field }));
    }
    for &(branch, _) in children {
        let (node, records) = (&schema.branches[branch], outputs(encoder, branch)?);
        if !records.is_empty() {
            let record = Arrow::Struct(records.iter().map(|output| output.field().clone()).collect());
            let list = Arrow::LargeList(Arc::new(Field::new_list_field(record, true)));
            let field = Arc::new(Field::new(&node.name, list, true));
            found.push((node.order, Output::Branch { branch, field, records }));
        }
    }
    found.sort_by_key(|&(order, _)| order);
    Ok(found.into_iter().map(|(_, output)| output).collect())
}

/// Lay the predictions of a branch out, one entry for each of its records. A list in them is as long as the data has it,
/// with nulls in the records that the model did not read.
fn nest(frame: &Frame, columns: &[Option<ArrayRef>], outputs: &[Output]) -> Result<Vec<ArrayRef>> {
    let column = |output: &Output| -> Result<ArrayRef> {
        match output {
            Output::Target { leaf, .. } => columns[*leaf].clone().context("a target was not predicted"),
            Output::Branch { branch, records: outputs, .. } => {
                let Level { lists, rows, .. } = &frame.levels[*branch];
                let records = lists.values();
                // The record that was read at each place of the lists, if one was.
                let mut places = vec![None; records.len()];
                (0..).zip(rows).for_each(|(record, &row)| places[row as usize] = Some(record));
                let places = UInt32Array::from(places);
                let columns = nest(frame, columns, outputs)?;
                let columns = columns.iter().map(|column| take(column, &places, None)).collect::<Result<_, _>>()?;
                let fields: Fields = outputs.iter().map(|output| output.field().clone()).collect();
                let item = Arc::new(Field::new_list_field(Arrow::Struct(fields.clone()), true));
                let nulls = records.nulls().cloned();
                let records = StructArray::try_new_with_length(fields, columns, nulls, records.len())?;
                let (offsets, nulls) = (lists.offsets().clone(), lists.nulls().cloned());
                Ok(Arc::new(LargeListArray::try_new(item, offsets, Arc::new(records), nulls)?))
            }
        }
    };
    outputs.iter().map(column).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::anyhow;
    use arrow::array::{AsArray, Int32Array};
    use arrow::datatypes::Int32Type;

    /// The rows that [`in_parts`] predicts on a card with room for `room`, and the count of each try.
    fn predicted(count: usize, most: &AtomicUsize, room: usize) -> (Result<Vec<i32>>, Vec<usize>) {
        let mut tried = Vec::new();
        let parts = in_parts(count, most, |part| {
            tried.push(part.len());
            if part.len() > room {
                return Err(Error::new(OutOfMemory::Full(None)).context("predicting"));
            }
            let rows: ArrayRef = Arc::new(Int32Array::from_iter_values(part.map(|row| row as i32)));
            Ok(RecordBatch::try_from_iter([("row", rows)])?)
        });
        let rows = |part: &RecordBatch| part.column(0).as_primitive::<Int32Type>().values().to_vec();
        (parts.map(|parts| parts.iter().flat_map(rows).collect()), tried)
    }

    #[test]
    fn rows_a_card_has_no_room_for_are_predicted_in_parts() {
        let most = AtomicUsize::new(usize::MAX);
        let every = |count| (0..count).collect::<Vec<i32>>();
        let (rows, tried) = predicted(10, &most, 10);
        assert_eq!((rows.unwrap(), tried), (every(10), vec![10]));
        let (rows, tried) = predicted(10, &most, 3);
        assert_eq!((rows.unwrap(), tried), (every(10), vec![10, 5, 3, 3, 3, 1]));
        // What it learned holds for the next.
        let (rows, tried) = predicted(7, &most, 3);
        assert_eq!((rows.unwrap(), tried), (every(7), vec![3, 3, 1]));
        // No rows still have columns.
        assert_eq!(predicted(0, &most, 3).1, [0]);
    }

    #[test]
    fn a_row_a_card_has_no_room_for_is_an_error_and_so_is_any_other() {
        let (error, tried) = predicted(4, &AtomicUsize::new(usize::MAX), 0);
        assert!(error.unwrap_err().downcast_ref::<OutOfMemory>().is_some());
        assert_eq!(tried, [4, 2, 1]);
        let most = AtomicUsize::new(usize::MAX);
        let error = in_parts(4, &most, |_| Err(anyhow!("something else"))).unwrap_err();
        assert_eq!((error.to_string().as_str(), most.into_inner()), ("something else", usize::MAX));
    }
}
