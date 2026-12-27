//! One batch of Arrow records as nested levels: which records each branch keeps, which record holds each, and what
//! every leaf reads of them.
//!
//! The arrays of a [`Level`] line up with its records, one row for each. A batch is first cast to [`plain`] types, so that
//! there is one kind of list, and what a path reads is an array of its own.

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Int64Array, LargeListArray, NullArray, RecordBatch, StructArray,
    UInt32Array, new_null_array,
};
use arrow::buffer::{BooleanBuffer, NullBuffer, OffsetBuffer};
use arrow::compute::{CastOptions, cast, cast_with_options, filter, take};
use arrow::datatypes::{DataType as Arrow, Field, Fields, TimeUnit};
use rand::Rng;
use rand::rngs::StdRng;
use std::ops::Range;
use std::sync::Arc;

use crate::data::mask::DrawKey;
use crate::leaftypes;
use crate::query::{Missing, Path, Projection, StepKind, plain};
use crate::schema::rules::Split;
use crate::schema::{Granularity, Index, Leaf, Overflow, Schema};
use crate::tensors::{Bounds, Positions};

/// The records of one branch that a batch keeps, list after list.
///
/// A null record is none of them, though it keeps its position in its list, and neither is one that a list has beyond the
/// length of its branch. The root has a record for each row.
#[derive(Clone, Debug)]
pub struct Level {
    /// The records themselves, as structs. Only the root's can be null, in a row without the object that the model reads.
    pub records: ArrayRef,
    /// The lists as the data has them, one for each record of the parent. Each row of the root is a list of one.
    pub lists: LargeListArray,
    /// Where each record is among the values of `lists`.
    pub rows: Vec<u32>,
    /// Record of the parent that holds each record.
    pub parents: Vec<u32>,
    /// Position of each record in what is kept of its list, null records counted.
    pub positions: Vec<u32>,
    /// Records of each list.
    pub bounds: Bounds,
    /// Positions kept of each list, null records counted.
    pub lengths: Vec<u32>,
    /// Of those, how many at the end the branch's forecast is to predict.
    pub horizons: Vec<u32>,
    /// With an index: the position of each record by it, counted from the first of its list.
    pub index: Option<Positions>,
}

impl Level {
    fn root(records: ArrayRef) -> Self {
        let count = records.len();
        let item = Arc::new(Field::new_list_field(records.data_type().clone(), true));
        let offsets = OffsetBuffer::from_repeated_length(1, count);
        Self {
            lists: LargeListArray::new(item, offsets, records.clone(), None),
            records,
            rows: (0..count as u32).collect(),
            parents: (0..count as u32).collect(),
            positions: vec![0; count],
            bounds: Bounds::even(count, 1),
            lengths: vec![1; count],
            horizons: vec![0; count],
            index: None,
        }
    }

    /// How many records it has.
    pub fn len(&self) -> usize {
        self.parents.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether a record is one that the branch's forecast is to predict.
    pub fn is_forecast(&self, record: usize) -> bool {
        let list = self.parents[record] as usize;
        self.positions[record] >= self.lengths[list] - self.horizons[list]
    }

    /// Of what was `found` in the records of all its lists, what is in the one before each of its own: null for the
    /// first of a list as the data has it, and after a null record.
    fn before(&self, found: &Projection) -> Result<Projection> {
        let records = self.lists.values();
        let before = self.rows.iter().zip(&self.parents).map(|(&row, &list)| {
            let first = span(&self.lists, list as usize).start;
            (row as usize > first && records.is_valid(row as usize - 1)).then(|| row - 1)
        });
        let values = take(&found.values, &UInt32Array::from_iter(before), None)?;
        Ok(Projection { present: BooleanBuffer::new_set(self.len()), values })
    }
}

/// The records of one list among those of all of them. A null list has none.
pub fn span(lists: &LargeListArray, list: usize) -> Range<usize> {
    match lists.is_valid(list) {
        true => lists.offsets()[list] as usize..lists.offsets()[list + 1] as usize,
        false => 0..0,
    }
}

/// The `most` records that a longer list keeps. `windows` draws where a random window begins, while training.
fn crop(list: Range<usize>, most: usize, overflow: Overflow, windows: Option<&mut StdRng>) -> Range<usize> {
    let over = list.len().saturating_sub(most);
    let skipped = match (overflow, windows) {
        (Overflow::Head | Overflow::Error, _) => 0,
        (Overflow::Random, Some(windows)) => windows.random_range(0..=over),
        (Overflow::Tail | Overflow::Random, _) => over,
    };
    list.start + skipped..list.end - (over - skipped)
}

/// The cells of one leaf: the records in which each of its sources holds a value.
#[derive(Clone, Debug)]
pub struct LeafCells {
    /// What each source holds: a value for every cell, and no nulls.
    pub sources: Vec<ArrayRef>,
    /// The record of each cell.
    pub records: Vec<u32>,
    /// Records the leaf's path does not reach, in order, such as one whose list has no element there. Such a cell is no
    /// null. It has no token, and nothing is learned of it, though a task may ask what it would hold.
    pub absent: Vec<u32>,
}

impl LeafCells {
    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

/// A bad value at one row, reported instead of raised.
#[derive(Clone, Debug, PartialEq)]
pub struct Fault {
    pub row: usize,
    pub message: String,
}

/// Raise the first of some faults and count the rest.
pub fn raise(faults: &[Fault]) -> Result<()> {
    match faults {
        [] => Ok(()),
        [only] => bail!("{}", only.message),
        [first, rest @ ..] => bail!("{} ({} more bad values in this batch)", first.message, rest.len()),
    }
}

/// One batch, split into levels.
#[derive(Debug)]
pub struct Frame {
    pub rows: usize,
    /// The records of each branch.
    pub levels: Vec<Level>,
    /// What each leaf reads. `None` for a target that was not asked for.
    pub leaves: Vec<Option<LeafCells>>,
    pub faults: Vec<Fault>,
    /// Whether it is read to be predicted, so that a forecast predicts the records whose targets are not there.
    pub predicting: bool,
}

impl Frame {
    /// Read `batch` as records of `schema`. Targets are read, and must be there, only if `truths` are needed.
    pub fn new(schema: &Schema, batch: &RecordBatch, truths: bool) -> Result<Self> {
        Self::nest(schema, batch, None, !truths)?.read(schema, truths)
    }

    /// [`Frame::new`] for a batch `key` draws. While training, a list longer than a branch with `overflow="random"`
    /// keeps a window at a position drawn for it.
    pub fn drawn(schema: &Schema, batch: &RecordBatch, truths: bool, key: &DrawKey) -> Result<Self> {
        Self::nest(schema, batch, Some(key), key.split == Split::Predict)?.read(schema, truths)
    }

    /// How `batch` nests as records of `schema` that a model learns from, with no leaf read. It is what
    /// [`Frame::slots`] counts, at a fraction of the cost of reading the leaves.
    pub fn nested(schema: &Schema, batch: &RecordBatch) -> Result<Self> {
        Self::nest(schema, batch, None, false)
    }

    fn nest(schema: &Schema, batch: &RecordBatch, key: Option<&DrawKey>, predicting: bool) -> Result<Self> {
        let rows = batch.num_rows();
        ensure!(u32::try_from(rows).is_ok(), "a batch holds {rows} rows. Split it below 2^32");
        let levels = vec![Level::root(objects(schema, batch)?)];
        let mut frame = Frame { rows, levels, leaves: Vec::new(), faults: Vec::new(), predicting };
        // Parents come before their children.
        for branch in 1..schema.branches.len() {
            let level = frame.level(schema, branch, key)?;
            frame.levels.push(level);
            if let Some(index) = &schema.branches[branch].index {
                let positions = frame.index_positions(schema, branch, index)?;
                frame.levels[branch].index = Some(Arc::new(positions));
            }
        }
        Ok(frame)
    }

    fn read(mut self, schema: &Schema, truths: bool) -> Result<Self> {
        let leaf = |leaf: &Leaf| (truths || leaf.input).then(|| self.cells(schema, leaf)).transpose();
        self.leaves = schema.leaves.iter().map(leaf).collect::<Result<_>>()?;
        Ok(self)
    }

    /// Read the lists of a branch and keep the records that are within its length and not null.
    fn level(&mut self, schema: &Schema, branch: usize, key: Option<&DrawKey>) -> Result<Level> {
        let node = &schema.branches[branch];
        let parent = node.parent.context("only the root has no parent")?;
        let source = node.source.as_ref().context("a branch reads a list")?;
        let found = read(&self.levels[parent].records, source, &node.address)?;
        let lists = lists(&found.values, &node.address)?;
        // The records that a forecast predicts come on top of the branch's length.
        let ahead = match node.horizon {
            horizon if horizon > 0 && self.predicting => self.ahead(schema, branch, &lists)?,
            horizon => vec![horizon; lists.len()],
        };
        let mut windows = key.filter(|key| key.split == Split::Train).map(|key| key.rng(("window", &node.address)));

        let records = lists.values();
        let (mut rows, mut parents, mut positions) = (Vec::new(), Vec::new(), Vec::new());
        let (mut ends, mut lengths, mut horizons) = (vec![0], Vec::new(), Vec::new());
        for (list, ahead) in ahead.into_iter().enumerate() {
            let whole = span(&lists, list);
            let most = node.length.map_or(usize::MAX, |length| length + ahead);
            let kept = crop(whole.clone(), most, node.overflow, windows.as_mut());
            if kept.len() < whole.len() && node.overflow == Overflow::Error {
                let (row, count) = (self.row(schema, parent, list), whole.len());
                let message = format!(
                    "branch '{}' has {count} records at row {row}, above its length of {most}. Raise the length, or \
                     use overflow='tail' or 'head'",
                    node.address
                );
                self.faults.push(Fault { row, message });
            }
            for row in kept.clone().filter(|&row| records.is_valid(row)) {
                rows.push(row as u32);
                parents.push(list as u32);
                positions.push((row - kept.start) as u32);
            }
            ends.push(rows.len() as u32);
            lengths.push(kept.len() as u32);
            // While it learns, the first record of a short list is left to predict the others from.
            horizons.push(if self.predicting { ahead } else { ahead.min(kept.len().saturating_sub(1)) } as u32);
        }
        let records = match rows.len() == records.len() {
            true => records.clone(),
            false => take(records, &UInt32Array::from(rows.clone()), None)?,
        };
        Ok(Level { records, lists, rows, parents, positions, bounds: ends.into(), lengths, horizons, index: None })
    }

    /// How many records at the end of each list a prediction is to forecast: those after the last that holds a value of any
    /// target of the branch's forecast. A list with more of them than its horizon, or without a value that is known
    /// ahead in one of them, is a mistake.
    fn ahead(&mut self, schema: &Schema, branch: usize, lists: &LargeListArray) -> Result<Vec<usize>> {
        let node = &schema.branches[branch];
        let parent = node.parent.context("only the root has no parent")?;
        let task = node.policy.forecast().context("a horizon comes from a forecast")?;
        let records = lists.values();
        // The fields of some names, each with the records in which any of its sources holds a value.
        let fields = |names: &[String]| -> Result<Vec<(&Leaf, BooleanBuffer)>> {
            let leaves = schema.leaves.iter().filter(|leaf| leaf.branch == branch && names.contains(&leaf.name));
            leaves
                .map(|leaf| {
                    let mut any = BooleanBuffer::new_unset(records.len());
                    for source in &leaf.sources {
                        any = &any | &valued(&read_or_null(records, &source.path, leaf)?.values);
                    }
                    Ok((leaf, any))
                })
                .collect()
        };
        let (targets, known) = (fields(&task.targets)?, fields(&task.known)?);
        let mut ahead = Vec::with_capacity(lists.len());
        for list in 0..lists.len() {
            let span = span(lists, list);
            let unknown = |&record: &usize| targets.iter().all(|(_, valued)| !valued.value(record));
            let count = span.clone().rev().take_while(unknown).count();
            let row = self.row(schema, parent, list);
            if count > task.horizon {
                let message = format!(
                    "branch '{}' ends with {count} records without a value of '{}' at row {row}, more than its \
                     forecast's horizon of {}. Leave some out, or raise the horizon",
                    node.address,
                    task.targets.join("', '"),
                    task.horizon
                );
                self.faults.push(Fault { row, message });
            }
            let count = count.min(task.horizon);
            let lacks = |valued: &BooleanBuffer| (span.end - count..span.end).any(|record| !valued.value(record));
            if let Some((leaf, _)) = known.iter().find(|(_, valued)| lacks(valued)) {
                let message = format!(
                    "field '{}' is known ahead, and null in a record that its forecast is to tell at row {row}. Give \
                     its value there",
                    leaf.address
                );
                self.faults.push(Fault { row, message });
            }
            ahead.push(count);
        }
        Ok(ahead)
    }

    /// The position of every record of `branch` at its index, counted from the smallest of its list.
    fn index_positions(&mut self, schema: &Schema, branch: usize, index: &Index) -> Result<Vec<f32>> {
        let level = &self.levels[branch];
        let (ticks, step) = ticks(&read(&level.records, &index.path, &index.address)?.values, index)?;
        let mut positions = Vec::with_capacity(level.len());
        let mut lost = Vec::new();
        for list in level.bounds.runs() {
            let values = || list.clone().map(|record| ticks.is_valid(record).then(|| ticks.value(record)));
            let first = values().flatten().min();
            for (record, value) in list.clone().zip(values()) {
                let elapsed = value.zip(first).and_then(|(value, first)| value.checked_sub(first));
                if elapsed.is_none() {
                    lost.push(record);
                }
                // The difference is taken in whole ticks, so that it keeps its digits however late the list begins.
                positions.push((elapsed.unwrap_or(0) as f64 / step) as f32);
            }
        }
        for record in lost {
            let row = self.row(schema, branch, record);
            let message = format!(
                "index '{}' has no value, or one too far from the rest of its list, at row {row}. Every record needs \
                 an index: fill or drop such records in a preprocessor",
                index.address
            );
            self.faults.push(Fault { row, message });
        }
        Ok(positions)
    }

    /// Read a leaf's sources, and find the records in which each of them holds a value.
    fn cells(&self, schema: &Schema, leaf: &Leaf) -> Result<LeafCells> {
        let level = &self.levels[leaf.branch];
        let forecast = schema.branches[leaf.branch].policy.forecast();
        let predicted = self.predicting && forecast.is_some_and(|task| task.targets.contains(&leaf.name));
        let read = |records: &ArrayRef, path: &Path| match predicted {
            true => read_or_null(records, path, leaf),
            false => read(records, path, &leaf.address),
        };
        let mut found = Vec::with_capacity(leaf.sources.len() + 1);
        if leaf.previous {
            found.push(level.before(&read(level.lists.values(), &leaf.sources[0].path)?)?);
        }
        let path = schema.path(leaf.branch);
        for source in &leaf.sources {
            let branch = path[path.len() - 1 - source.up];
            let mut one = read(&self.levels[branch].records, &source.path)?;
            if source.up > 0 {
                let above = self.above(schema, leaf.branch, branch);
                let present = above.iter().map(|&record| one.present.value(record as usize)).collect();
                one = Projection { values: take(&one.values, &UInt32Array::from(above), None)?, present };
            }
            found.push(one);
        }
        check_types(leaf, &found)?;
        let every = BooleanBuffer::new_set(level.len());
        let held = found.iter().fold(every.clone(), |held, one| &held & &valued(&one.values));
        let present = found.iter().fold(every, |present, one| &present & &one.present);
        let records = held.set_indices_u32().collect();
        let absent = (!&present).set_indices_u32().collect();
        let mut sources: Vec<ArrayRef> = found.into_iter().map(|one| one.values).collect();
        if held.has_false() {
            let held = BooleanArray::new(held, None);
            sources = sources.iter().map(|values| filter(values, &held)).collect::<Result<_, _>>()?;
        }
        Ok(LeafCells { sources, records, absent })
    }

    /// The Boolean at `path` in every record of `branch`, which a rule declared there reads to choose records. A row
    /// without the object the model reads chooses nothing. `what` names the rule for errors, as in "reconstruct query
    /// 'held' at '/series'".
    pub fn flags(&self, branch: usize, path: &Path, what: &str) -> Result<Vec<bool>> {
        let records = &self.levels[branch].records;
        if records.is_empty() {
            return Ok(Vec::new());
        }
        let found = read(records, path, what)?;
        let Some(flags) = found.values.as_boolean_opt() else {
            bail!("{what} must return Boolean values, got {}", found.values.data_type());
        };
        let lacking = |held: &BooleanBuffer| {
            (0..records.len()).filter(|&record| records.is_valid(record) && !held.value(record)).count()
        };
        let (absent, missing) = (lacking(&found.present), lacking(&valued(&found.values)));
        ensure!(
            absent == 0,
            "{what} is structurally absent for {absent} owner record(s); fill missing selector values explicitly"
        );
        ensure!(missing == 0, "{what} contains {missing} null value(s); fill null selector values explicitly");
        Ok(flags.iter().map(|flag| flag == Some(true)).collect())
    }

    /// The record of `ancestor` above every record of `branch`, which may be `ancestor` itself.
    pub fn above(&self, schema: &Schema, branch: usize, ancestor: usize) -> Vec<u32> {
        let mut records: Vec<u32> = (0..self.levels[branch].len() as u32).collect();
        for &below in schema.path(branch).iter().rev().take_while(|&&below| below != ancestor) {
            let parents = &self.levels[below].parents;
            records.iter_mut().for_each(|record| *record = parents[*record as usize]);
        }
        records
    }

    /// Row of the batch that holds `record` of `branch`.
    pub fn row(&self, schema: &Schema, mut branch: usize, mut record: usize) -> usize {
        while let Some(parent) = schema.branches[branch].parent {
            record = self.levels[branch].parents[record] as usize;
            branch = parent;
        }
        record
    }

    /// Slots under each row: one for every field of every record the model keeps of it, at every depth, so a
    /// list longer than its branch's length counts as that length. A batch's memory on a device grows with their
    /// sum.
    pub fn slots(&self, schema: &Schema) -> Vec<u64> {
        let each = schema.branches.iter().zip(&self.levels);
        let mut under: Vec<Vec<u64>> = each.map(|(node, level)| vec![node.slots as u64; level.len()]).collect();
        // From the last branch up, every record has all that is under it by the time it is handed to its parent.
        for branch in (1..schema.branches.len()).rev() {
            let own = std::mem::take(&mut under[branch]);
            let Some(parent) = schema.branches[branch].parent else { continue };
            for (&record, slots) in self.levels[branch].parents.iter().zip(own) {
                under[parent][record as usize] += slots;
            }
        }
        under.swap_remove(0)
    }
}

/// The rows of an array that hold a value.
fn valued(array: &ArrayRef) -> BooleanBuffer {
    array.logical_nulls().map_or_else(|| BooleanBuffer::new_set(array.len()), NullBuffer::into_inner)
}

/// Follow `path` in each of `records`. `what` is what reads it, for errors: the address of a field, or what a rule says
/// of itself. Where the data has no such column the error is [`Missing`].
fn read(records: &ArrayRef, path: &Path, what: &str) -> Result<Projection> {
    if records.as_struct().num_columns() == 0 {
        // Nothing says what these records hold, so they hold nothing.
        let present = BooleanBuffer::new_set(records.len());
        return Ok(Projection { values: Arc::new(NullArray::new(records.len())), present });
    }
    path.read(records, Some(what)).map_err(|error| {
        let Some(Missing { members, .. }) = error.downcast_ref() else { return error };
        let shown = members.iter().take(12).map(String::as_str).collect::<Vec<_>>().join(", ");
        let more = if members.len() > 12 { ", ..." } else { "" };
        let message = format!(
            "the data has no column for '{what}'. It has: {shown}{more}. Rename the column, or point source= at it"
        );
        Missing { message, members: members.clone() }.into()
    })
}

/// The same for a leaf that a forecast predicts: a prediction may leave its column out, which then reads as nulls.
fn read_or_null(records: &ArrayRef, path: &Path, leaf: &Leaf) -> Result<Projection> {
    match read(records, path, &leaf.address) {
        Err(error) if error.is::<Missing>() => {
            let kind = leaftypes::find(&leaf.kind, &leaf.address)?.arrow(&leaf.options);
            let present = BooleanBuffer::new_set(records.len());
            Ok(Projection { values: new_null_array(&kind, records.len()), present })
        }
        found => found,
    }
}

/// The records of the root: each row, or the object that the model's source selects in it.
fn objects(schema: &Schema, batch: &RecordBatch) -> Result<ArrayRef> {
    let rows = plain(&(Arc::new(StructArray::from(batch.clone())) as ArrayRef))?;
    let Some(path) = &schema.branches[0].source else { return Ok(rows) };
    let what = format!("the model's source '{}'", path.text);
    let objects = read(&rows, path, &what)?.values;
    match objects.data_type() {
        Arrow::Struct(_) => Ok(objects),
        Arrow::Null => Ok(new_null_array(&Arrow::Struct(Fields::empty()), rows.len())),
        other => bail!("{what} must select one object in each row, got {}", other),
    }
}

/// A column as lists of records. The cast leaves out what a slice of a longer column still holds of other rows.
fn lists(column: &ArrayRef, address: &str) -> Result<LargeListArray> {
    let item = match column.data_type() {
        Arrow::List(item) => item.data_type(),
        Arrow::Null => &Arrow::Null,
        other => bail!("branch '{address}' needs a list of structs, got {other}. Nest its records, or declare a leaf"),
    };
    let item = match item {
        Arrow::Struct(_) => item.clone(),
        Arrow::Null => Arrow::Struct(Fields::empty()),
        other => bail!("branch '{address}' needs a list of structs, got a list of {other}"),
    };
    let lists = cast(column, &Arrow::LargeList(Arc::new(Field::new_list_field(item, true))))?;
    let lists = lists.as_list::<i64>().clone();
    let count = lists.values().len();
    ensure!(u32::try_from(count).is_ok(), "branch '{address}' holds {count} records in one batch. Split it");
    Ok(lists)
}

/// An index as whole ticks, and how many of them one position spans.
fn ticks(values: &ArrayRef, index: &Index) -> Result<(Int64Array, f64)> {
    let kind = values.data_type();
    let second = match kind {
        Arrow::Timestamp(TimeUnit::Second, _) | Arrow::Null => Some(1.0),
        Arrow::Timestamp(TimeUnit::Millisecond, _) | Arrow::Date64 => Some(1e3),
        Arrow::Timestamp(TimeUnit::Microsecond, _) => Some(1e6),
        Arrow::Timestamp(TimeUnit::Nanosecond, _) => Some(1e9),
        Arrow::Date32 => Some(1.0 / 86_400.0),
        kind if kind.is_integer() => None,
        kind => bail!(
            "index '{}' reads {kind}. An index takes integers, dates or timestamps: cast the column in a preprocessor",
            index.address
        ),
    };
    let step = match (second, index.granularity) {
        (Some(second), granularity) => granularity.unwrap_or(Granularity::Days).seconds() * second,
        (None, None) => 1.0,
        (None, Some(granularity)) => bail!(
            "index '{}' reads {kind}, whose values count their own units. Remove granularity={granularity:?}, or read \
             dates or times",
            index.address
        ),
    };
    let whole = cast_with_options(values, &Arrow::Int64, &CastOptions { safe: false, ..Default::default() });
    let whole = whole.with_context(|| {
        format!("index '{}' holds values beyond the int64 range. Shift them toward zero first", index.address)
    })?;
    Ok((whole.as_primitive().clone(), step))
}

/// Check that a leaf's columns are ones its type reads.
fn check_types(leaf: &Leaf, found: &[Projection]) -> Result<()> {
    let kind = leaftypes::find(&leaf.kind, &leaf.address)?;
    for (one, source) in found.iter().rev().zip(leaf.sources.iter().rev()) {
        let got = one.values.data_type();
        let remedy = match matches!(got, Arrow::List(_))
            && !source.path.steps.iter().any(|step| step.kind == StepKind::Traverse)
        {
            true => format!("Read one of its elements, as source='{}[-1]' does", source.path.text),
            false => "Cast the column".to_string(),
        };
        ensure!(
            kind.accepts(got),
            "{} '{}' reads {}, got {}. {remedy}, or declare another type",
            leaf.kind,
            leaf.address,
            kind.wants(),
            got
        );
    }
    Ok(())
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::query::Query;
    use crate::schema::policy::{Forecast, Task};
    use crate::schema::tests::{from, inside, reads, schema};
    use crate::schema::{Granularity, Node};
    use crate::settings::OneOrMany;
    use arrow::datatypes::{Field as Column, Float64Type};
    use arrow::json::ReaderBuilder;

    /// Parse newline-delimited JSON into one batch of `fields`.
    pub fn parse(fields: Vec<Column>, rows: &str) -> RecordBatch {
        let schema = Arc::new(arrow::datatypes::Schema::new(fields));
        let count = rows.lines().filter(|line| !line.trim().is_empty()).count();
        let mut reader = ReaderBuilder::new(schema).with_batch_size(count).build(rows.as_bytes()).unwrap();
        reader.next().unwrap().unwrap()
    }

    pub fn list(name: &str, fields: Vec<Column>) -> Column {
        Column::new_list(name, Column::new("item", Arrow::Struct(fields.into()), true), true)
    }

    /// Customers with orders of at most two, each with items of at most two.
    pub fn order() -> (Schema, Vec<Column>) {
        let mut items = Node::branch("items", Some(2), vec![Node::leaf("price", "number")]);
        if let Node::Branch { overflow, .. } = &mut items {
            *overflow = Overflow::Head;
        }
        let orders = Node::branch("orders", Some(2), vec![Node::leaf("amount", "number"), items]);
        let schema = schema(vec![Node::leaf("age", "number"), orders], 2).unwrap();
        let leaf = |name: &str| Column::new(name, Arrow::Float64, true);
        let items = list("items", vec![leaf("price")]);
        (schema, vec![leaf("age"), list("orders", vec![leaf("amount"), items])])
    }

    /// The cells of one source of a leaf, as numbers.
    fn numbers(cells: &LeafCells, source: usize) -> Vec<f64> {
        cast(&cells.sources[source], &Arrow::Float64).unwrap().as_primitive::<Float64Type>().values().to_vec()
    }

    fn read(frame: &Frame, leaf: usize) -> Vec<f64> {
        numbers(frame.leaves[leaf].as_ref().unwrap(), 0)
    }

    fn number(name: &str) -> Column {
        Column::new(name, Arrow::Float64, true)
    }

    fn structure(name: &str, fields: Vec<Column>) -> Column {
        Column::new(name, Arrow::Struct(fields.into()), true)
    }

    fn numbered(name: &str) -> Column {
        Column::new_list(name, Column::new("item", Arrow::Float64, true), true)
    }

    fn mapped(name: &str) -> Column {
        let parts = vec![Column::new("key", Arrow::Utf8, false), number("value")];
        let entries = Column::new("entries", Arrow::Struct(parts.into()), false);
        Column::new(name, Arrow::Map(Arc::new(entries), false), true)
    }

    /// The state of each record of a leaf: V for a value, N for a null, P for a record out of the path's reach.
    fn states(frame: &Frame, leaf: usize, records: usize) -> String {
        let reading = frame.leaves[leaf].as_ref().unwrap();
        let mut states = vec!["N"; records];
        reading.records.iter().for_each(|&record| states[record as usize] = "V");
        for &record in &reading.absent {
            assert_eq!(states[record as usize], "N", "a record out of reach holds nothing");
            states[record as usize] = "P";
        }
        states.concat()
    }

    #[test]
    fn what_a_path_does_not_reach_is_absent_and_no_null() {
        let item = vec![number("v"), Column::new_list("tags", Column::new("item", Arrow::Utf8, true), true)];
        let columns =
            vec![structure("s", vec![number("x")]), numbered("l"), mapped("m"), list("items", item), number("n")];
        let rows = r#"{"s":{"x":1},"l":[1,2],"m":{"k":1},"items":[{"v":1,"tags":["a"]},null],"n":1}
               {"s":null,"l":[],"m":{"j":2},"items":[],"n":null}
               {"s":{"x":null},"l":null,"m":{"k":null},"items":null,"n":3}"#;
        let batch = parse(columns, rows);
        for (query, expected, values) in [
            ("s.x", "VPN", &[1.0][..]),
            ("s[\"x\"]", "VPN", &[1.0]),
            ("l[0]", "VPP", &[1.0]),
            ("l[-1]", "VPP", &[2.0]),
            ("l[5]", "PPP", &[]),
            ("m[\"k\"]", "VPN", &[1.0]),
            ("items[0].v", "VPP", &[1.0]),
            ("items[1].v", "PPP", &[]),
            ("items[:1][0].v", "VPP", &[1.0]),
            ("n", "VNV", &[1.0, 3.0]),
        ] {
            let frame = Frame::new(&schema(vec![reads("f", "number", query)], 1).unwrap(), &batch, true).unwrap();
            assert_eq!(states(&frame, 0, 3), expected, "{query}");
            assert_eq!(read(&frame, 0), values, "{query}");
        }
        // Lists as values: a slice of a null list is a null, and all of its elements are out of reach.
        for (query, expected) in [("l[-2:]", "VVN"), ("l[*]", "VVP"), ("items[*].tags[0]", "VVP"), ("l", "VVN")] {
            let frame = Frame::new(&schema(vec![reads("f", "set", query)], 1).unwrap(), &batch, true).unwrap();
            assert_eq!(states(&frame, 0, 3), expected, "{query}");
        }
    }

    #[test]
    fn a_column_of_nulls_reads_as_nothing_there() {
        let batch = parse(vec![Column::new("a", Arrow::Null, true), number("n")], "{\"n\":1}\n{\"n\":2}");
        for (query, expected) in [("a", "NN"), ("a.b", "PP"), ("a[0]", "PP"), ("a[-2:]", "NN"), ("a[\"k\"].x", "PP")] {
            let frame = Frame::new(&schema(vec![reads("f", "number", query)], 1).unwrap(), &batch, true).unwrap();
            assert_eq!(states(&frame, 0, 2), expected, "{query}");
        }
    }

    /// A model that reads an object in each row, with a branch that reads a slice of a list in it.
    #[test]
    fn branches_and_the_model_read_what_their_sources_select() {
        let group = vec![number("v"), structure("w", vec![number("z")])];
        let data = structure("data", vec![list("groups", group)]);
        let columns = vec![structure("p", vec![number("base"), data]), number("base")];
        let rows = r#"{"base":100,"p":{"base":9,"data":{"groups":[{"v":1,"w":null},{"v":2,"w":{"z":5}},{"v":3,"w":{"z":null}}]}}}
               {"base":100,"p":null}
               {"base":100,"p":{"base":null,"data":null}}"#;
        let batch = parse(columns, rows);
        let fields = vec![
            Node::leaf("v", "number"),
            reads("up", "number", "../base"),
            reads("top", "number", "/base"),
            reads("deep", "number", "w.z"),
        ];
        let group = from(Node::branch("g", Some(3), fields), "data.groups[-2:]");
        let laid = inside("p", vec![Node::leaf("base", "number"), group]).unwrap();
        let frame = Frame::new(&laid, &batch, true).unwrap();
        assert_eq!(frame.levels[1].parents, [0, 0]);
        assert_eq!(frame.levels[1].positions, [0, 1]);
        assert_eq!((states(&frame, 0, 3), read(&frame, 0)), ("VPN".into(), vec![9.0]));
        assert_eq!((states(&frame, 1, 2), read(&frame, 1)), ("VV".into(), vec![2.0, 3.0]));
        assert_eq!((states(&frame, 2, 2), read(&frame, 2)), ("VV".into(), vec![9.0, 9.0]));
        assert_eq!((states(&frame, 3, 2), read(&frame, 3)), ("VV".into(), vec![9.0, 9.0]));
        assert_eq!((states(&frame, 4, 2), read(&frame, 4)), ("VN".into(), vec![5.0]));
        // Lists sit under the rows of their parent's arrays, null where a row has none.
        let lists = &frame.levels[1].lists;
        assert_eq!((0..3).map(|row| span(lists, row).len()).collect::<Vec<_>>(), [2, 0, 0]);
        assert_eq!(lists.values().len(), 2);
    }

    #[test]
    fn lists_are_selected_for_live_records_alone() {
        let inner = vec![mapped("m"), numbered("l"), list("of", vec![number("x")])];
        let columns = vec![list("outer", inner), number("n")];
        let rows = r#"{"n":1,"outer":[{"l":[1],"of":[{"x":0}]},null,{"l":[2,3],"of":[{"x":1},{"x":2},{"x":3}]}]}
               {"n":2,"outer":null}
               {"n":3,"outer":[{"l":null,"of":null},{"l":[],"of":[{"x":4}]}]}"#;
        let batch = parse(columns, rows);
        let of = from(Node::branch("last", None, vec![Node::leaf("x", "number")]), "of[-2:]");
        let first = reads("first", "number", "l[0]");
        let laid = schema(vec![Node::leaf("n", "number"), Node::branch("outer", None, vec![first, of])], 1).unwrap();
        let frame = Frame::new(&laid, &batch, true).unwrap();
        // The null record of the first list is not kept, and keeps its position there.
        assert_eq!(frame.levels[1].rows, [0, 2, 3, 4]);
        assert_eq!((states(&frame, 1, 4), read(&frame, 1)), ("VVPP".into(), vec![1.0, 2.0]));
        assert_eq!((&frame.levels[2].parents[..], read(&frame, 2)), (&[0, 1, 1, 3][..], vec![0.0, 2.0, 3.0, 4.0]));
        // Lists line up with the records that hold them, those that are kept.
        let lists = &frame.levels[2].lists;
        assert_eq!((0..4).map(|record| span(lists, record)).collect::<Vec<_>>(), [0..1, 1..3, 0..0, 3..4]);
        assert!(lists.is_null(2));
    }

    #[test]
    fn a_selector_must_reach_a_flag_in_every_record() {
        let flags = Column::new("on", Arrow::Boolean, true);
        let columns = vec![structure("s", vec![flags.clone()]), flags, number("n")];
        let rows = r#"{"on":true,"s":{"on":true},"n":1}
               {"on":null,"s":null,"n":2}"#;
        let frame = Frame::new(&schema(vec![Node::leaf("n", "number")], 1).unwrap(), &parse(columns, rows), true);
        let frame = frame.unwrap();
        let flags = |query| frame.flags(0, &Query::local(query).unwrap(), "hide query at '/'");
        let said = |query| flags(query).unwrap_err().to_string();
        assert!(said("on").contains("contains 1 null value(s)"), "{}", said("on"));
        assert!(said("s.on").contains("is structurally absent for 1 owner record(s)"), "{}", said("s.on"));
        assert!(said("n").contains("must return Boolean values, got Float64"), "{}", said("n"));
        assert!(said("off").contains("the data has no column for 'hide query at '/''. It has: s, on, n"));
    }

    #[test]
    fn levels_follow_lists_nulls_and_overflow() {
        let (schema, fields) = order();
        let batch = parse(
            fields,
            r#"{"age": 1, "orders": [{"amount": 1}, {"amount": 2, "items": [{"price": 1}, {"price": 2}, {"price": 3}]}, null]}
               {"age": 2, "orders": null}
               {"age": 3, "orders": [{"amount": 5, "items": [null, {"price": 4}]}]}"#,
        );
        let frame = Frame::new(&schema, &batch, false).unwrap();
        // The tail keeps the last two positions of three; the null record holds the second one.
        assert_eq!(frame.levels[1].positions, vec![0, 0]);
        assert_eq!(frame.levels[1].lengths, vec![2, 0, 1]);
        assert_eq!(frame.levels[1].bounds, vec![0, 1, 1, 2].into());
        assert_eq!(frame.levels[1].parents, vec![0, 2]);
        assert_eq!(frame.levels[2].positions, vec![0, 1, 1]);
        assert_eq!(frame.levels[2].parents, vec![0, 0, 1]);
        assert_eq!(frame.row(&schema, 2, 2), 2);
        assert_eq!(read(&frame, 2), vec![1.0, 2.0, 4.0]);
    }

    #[test]
    fn slots_count_the_fields_of_the_records_each_branch_keeps() {
        let (schema, fields) = order();
        let batch = parse(
            fields,
            r#"{"age": 1, "orders": [{"amount": 1}, {"amount": 2, "items": [{"price": 1}, {"price": 2}, {"price": 3}]}, null]}
               {"age": 2, "orders": null}
               {"age": 3, "orders": [{"amount": 5, "items": [null, {"price": 4}]}]}"#,
        );
        let frame = Frame::nested(&schema, &batch).unwrap();
        assert!(frame.leaves.is_empty());
        let slots = |branch: usize| schema.branches[branch].slots as u64;
        // The first row keeps one live order of its last two, and two of that order's three items. The second
        // has no orders. The third keeps its order, and the one item of two that is not null.
        let rows = [slots(0) + slots(1) + 2 * slots(2), slots(0), slots(0) + slots(1) + slots(2)];
        assert_eq!(frame.slots(&schema), rows);
        assert_eq!(Frame::nested(&schema, &batch.slice(1, 2)).unwrap().slots(&schema), rows[1..]);
    }

    #[test]
    fn a_random_overflow_draws_a_full_window_while_training_and_keeps_the_tail_otherwise() {
        let mut items = Node::branch("items", Some(3), vec![Node::leaf("price", "number")]);
        if let Node::Branch { overflow, .. } = &mut items {
            *overflow = Overflow::Random;
        }
        let declared = schema(vec![Node::leaf("age", "number"), items], 2).unwrap();
        let leaf = |name: &str| Column::new(name, Arrow::Float64, true);
        let prices = |count: usize| (0..count).map(|price| format!(r#"{{"price": {price}}}"#)).collect::<Vec<_>>();
        let rows = format!(
            "{{\"age\": 1, \"items\": [{}]}}\n{{\"age\": 2, \"items\": [{}]}}",
            prices(8).join(", "),
            prices(2).join(", ")
        );
        let batch = parse(vec![leaf("age"), list("items", vec![leaf("price")])], &rows);
        let key = |split, seed, epoch, ordinal| DrawKey { seed, split, epoch, ordinal };
        let window = |key: &DrawKey| read(&Frame::drawn(&declared, &batch, false, key).unwrap(), 1);
        // Outside training, the last three; a short list whole.
        let tail = vec![5.0, 6.0, 7.0, 0.0, 1.0];
        assert_eq!(window(&key(Split::Validate, 7, 0, 0)), tail);
        assert_eq!(window(&DrawKey::predict()), tail);
        assert_eq!(read(&Frame::new(&declared, &batch, false).unwrap(), 1), tail);
        let starts = |seed, epoch| {
            (0..64)
                .map(|ordinal| {
                    let drawn = window(&key(Split::Train, seed, epoch, ordinal));
                    assert_eq!(drawn.len(), 5);
                    assert!(drawn[0] <= 5.0 && drawn[1] == drawn[0] + 1.0 && drawn[2] == drawn[0] + 2.0, "{drawn:?}");
                    assert_eq!(&drawn[3..], &[0.0, 1.0]);
                    drawn[0] as usize
                })
                .collect::<Vec<_>>()
        };
        let drawn = starts(7, 0);
        assert_eq!(drawn, starts(7, 0), "the same keys draw the same windows");
        assert_ne!(drawn, starts(8, 0), "another seed draws others");
        assert_ne!(drawn, starts(7, 1), "another epoch draws others");
        // Every position a window can start at comes up.
        let starts = drawn.into_iter().collect::<std::collections::BTreeSet<_>>();
        assert_eq!(starts.into_iter().collect::<Vec<_>>(), (0..=5).collect::<Vec<_>>());
        // A window needs a length.
        let mut unbounded = Node::branch("items", None, vec![Node::leaf("price", "number")]);
        if let Node::Branch { overflow, .. } = &mut unbounded {
            *overflow = Overflow::Random;
        }
        let error = schema(vec![unbounded], 2).unwrap_err().to_string();
        assert!(error.contains("overflow='random' but no length"), "{error}");
    }

    #[test]
    fn a_sliced_batch_reads_only_its_own_rows() {
        let (schema, fields) = order();
        let batch = parse(
            fields,
            r#"{"age": 1, "orders": [{"amount": 1}]}
               {"age": 2, "orders": [{"amount": 2, "items": [{"price": 7}]}]}"#,
        );
        let frame = Frame::new(&schema, &batch.slice(1, 1), false).unwrap();
        assert_eq!((read(&frame, 0), read(&frame, 1), read(&frame, 2)), (vec![2.0], vec![2.0], vec![7.0]));
        // Nor does it hold on to those of other rows, or every small batch would cost as much as the table.
        assert_eq!(frame.levels[1].lists.values().len(), 1);
    }

    #[test]
    fn sources_climb_enter_structs_and_need_every_part() {
        let mut age = Node::leaf("age", "number");
        if let Node::Leaf { source, .. } = &mut age {
            *source = vec!["../opened".to_string(), "detail.closed".to_string()];
        }
        let schema = schema(vec![Node::leaf("opened", "number"), Node::branch("tickets", None, vec![age])], 1).unwrap();
        let leaf = |name: &str| Column::new(name, Arrow::Float64, true);
        let detail = Column::new("detail", Arrow::Struct(vec![leaf("closed")].into()), true);
        let batch = parse(
            vec![leaf("opened"), list("tickets", vec![detail])],
            r#"{"opened": 1, "tickets": [{"detail": {"closed": 5}}, {"detail": null}, {"detail": {"closed": 6}}]}
               {"opened": null, "tickets": [{"detail": {"closed": 7}}]}
               {"opened": 3, "tickets": [{"detail": {"closed": 8}}]}"#,
        );
        let frame = Frame::new(&schema, &batch, false).unwrap();
        let reading = frame.leaves[1].as_ref().unwrap();
        assert_eq!(reading.records, [0, 2, 4]);
        let values = |source: usize| numbers(reading, source);
        assert_eq!((values(0), values(1)), (vec![1.0, 1.0, 3.0], vec![5.0, 6.0, 8.0]));
    }

    #[test]
    fn a_leaf_reads_the_record_before_each_one_before_its_list_is_cropped() {
        let (mut schema, fields) = order();
        schema.leaves[1].previous = true;
        let batch = parse(
            fields,
            r#"{"age": 1, "orders": [{"amount": 1}, {"amount": 2}, {"amount": 3}]}
               {"age": 2, "orders": [{"amount": 4}, null, {"amount": 6}]}
               {"age": 3, "orders": [{"amount": null}, {"amount": 8}]}
               {"age": 4, "orders": [{"amount": 9}]}"#,
        );
        let frame = Frame::new(&schema, &batch, false).unwrap();
        let reading = frame.leaves[1].as_ref().unwrap();
        // Two kept of three: the first kept reads the one cropped away. A record after a null one, or
        // after a null amount, reads none, nor does the first of a list, so their cells are left out.
        assert_eq!(reading.records, [0, 1]);
        let values = |source: usize| numbers(reading, source);
        assert_eq!((values(0), values(1)), (vec![1.0, 2.0], vec![2.0, 3.0]));
    }

    #[test]
    fn a_prediction_tells_the_records_after_the_last_that_holds_a_target() {
        let names = ["sold", "price", "weekday"];
        let mut days = Node::branch("days", Some(2), names.map(|name| Node::leaf(name, "number")).to_vec());
        if let Node::Branch { policy, .. } = &mut days {
            let (targets, known) = (vec!["sold".into()], vec!["price".into(), "weekday".into()]);
            let task = Forecast { horizon: 2, targets: OneOrMany(targets), known: OneOrMany(known) };
            policy.task = vec![Task::Forecast(task)];
        }
        let schema = schema(vec![days], 1).unwrap();
        let day = |sold: &str, weekday: &str| format!(r#"{{"sold": {sold}, "price": 1, "weekday": {weekday}}}"#);
        let row = |days: &[String]| format!(r#"{{"days": [{}]}}"#, days.join(", "));
        let past = || day("5", "1");
        let rows = [
            row(&[past(), past(), past(), day("null", "2"), day("null", "3")]),
            row(&[past(), day("null", "2")]),
            row(&[past(), day("null", "2"), day("null", "null")]),
            row(&[day("null", "1"), day("null", "2"), day("null", "3")]),
        ];
        let columns = |names: &[&str]| vec![list("days", names.iter().map(|name| number(name)).collect())];
        let batch = parse(columns(&names), &rows.join("\n"));
        let frame = Frame::new(&schema, &batch, false).unwrap();
        // The days to predict come on top of the two that the branch keeps.
        assert_eq!(
            (&frame.levels[1].lengths[..], &frame.levels[1].horizons[..]),
            (&[4, 2, 3, 3][..], &[2, 1, 2, 2][..])
        );
        assert_eq!(
            (0..4).map(|record| frame.levels[1].is_forecast(record)).collect::<Vec<_>>(),
            [false, false, true, true]
        );
        let faults: Vec<_> = frame.faults.iter().map(|fault| (fault.row, fault.message.as_str())).collect();
        assert!(
            matches!(faults[..], [(2, known), (3, long)]
            if known.contains("'/days/weekday' is known ahead") && long.contains("ends with 3 records")),
            "{faults:?}"
        );
        // What is to be predicted may have no column at all, and then it is asked of every day there is.
        let batch = parse(columns(&names[1..]), r#"{"days": [{"price": 1, "weekday": 1}]}"#);
        let frame = Frame::new(&schema, &batch, false).unwrap();
        assert_eq!((states(&frame, 0, 1), &frame.levels[1].horizons[..]), ("N".into(), &[1][..]));
        // While it learns, the last days are those to predict, and the first is left to predict them from.
        let frame = Frame::new(&schema, &parse(columns(&names), &rows[1]), true).unwrap();
        assert_eq!((&frame.levels[1].lengths[..], &frame.levels[1].horizons[..]), (&[2][..], &[1][..]));
    }

    #[test]
    fn lists_without_an_item_type_are_empty() {
        let (schema, fields) = order();
        let empty = Column::new_list("orders", Column::new("item", Arrow::Null, true), true);
        let batch = parse(vec![fields[0].clone(), empty], r#"{"age": 1, "orders": [null, null]}"#);
        let frame = Frame::new(&schema, &batch, false).unwrap();
        assert_eq!((frame.levels[1].lengths.clone(), frame.levels[1].len()), (vec![2], 0));
        assert!(frame.leaves[2].as_ref().unwrap().is_empty());
    }

    /// Visits of each customer, at most `length` of them, ordered by `when` in `kind`.
    fn visits(kind: Arrow, granularity: Option<Granularity>, length: usize, rows: &str) -> Result<Frame> {
        let fields = vec![Node::leaf("page", "number"), Node::index("when", granularity)];
        let visits = Node::branch("visits", Some(length), fields);
        let schema = schema(vec![Node::leaf("age", "number"), visits], 1).unwrap();
        let leaf = |name: &str, kind: Arrow| Column::new(name, kind, true);
        let columns =
            vec![leaf("age", Arrow::Float64), list("visits", vec![leaf("page", Arrow::Float64), leaf("when", kind)])];
        Frame::new(&schema, &parse(columns, rows), false)
    }

    fn positions(frame: &Frame) -> Vec<f32> {
        frame.levels[1].index.as_ref().unwrap().to_vec()
    }

    #[test]
    fn an_index_counts_from_the_first_of_each_list_in_its_units() {
        use arrow::datatypes::TimeUnit;
        let hour = 3_600_000;
        let rows = format!(
            r#"{{"age": 1, "visits": [{{"page": 1, "when": {}}}, {{"page": 2, "when": 0}}, null, {{"page": 3, "when": {}}}]}}
               {{"age": 2, "visits": [{{"page": 4, "when": {}}}]}}"#,
            2 * hour,
            hour / 2,
            90 * hour
        );
        let timestamps = Arrow::Timestamp(TimeUnit::Millisecond, None);
        let frame = visits(timestamps.clone(), Some(Granularity::Hours), 8, &rows).unwrap();
        assert_eq!(positions(&frame), vec![2.0, 0.0, 0.5, 0.0]);
        // Days by default, kept in fractions.
        let frame = visits(timestamps, None, 8, &rows).unwrap();
        assert_eq!(positions(&frame), vec![2.0 / 24.0, 0.0, 0.5 / 24.0, 0.0]);
        // The first of a list is the first of the records it keeps.
        let rows = r#"{"age": 1, "visits": [{"page": 1, "when": "2026-01-01"}, {"page": 2, "when": "2026-01-15"}, {"page": 3, "when": "2026-01-08"}]}"#;
        let frame = visits(Arrow::Date32, Some(Granularity::Weeks), 2, rows).unwrap();
        assert_eq!(positions(&frame), vec![1.0, 0.0]);
        let frame =
            visits(Arrow::Int64, None, 8, r#"{"age": 1, "visits": [{"page": 1, "when": -5}, {"page": 1, "when": 7}]}"#);
        assert_eq!(positions(&frame.unwrap()), vec![0.0, 12.0]);
    }

    #[test]
    fn an_index_needs_a_value_in_every_record_and_a_type_that_counts() {
        let rows = r#"{"age": 1, "visits": [{"page": 1, "when": 3}]}
                      {"age": 2, "visits": [{"page": 1, "when": 3}, {"page": 2}]}"#;
        let frame = visits(Arrow::Int64, None, 8, rows).unwrap();
        assert_eq!(frame.faults.len(), 1);
        assert_eq!(frame.faults[0].row, 1);
        assert!(frame.faults[0].message.contains("index '/visits/when'"), "{}", frame.faults[0].message);
        let rows = r#"{"age": 1, "visits": [{"page": 1, "when": 3}]}"#;
        let error = visits(Arrow::Int64, Some(Granularity::Days), 8, rows).err().unwrap().to_string();
        assert!(error.contains("count their own units"), "{error}");
        let error = visits(Arrow::Utf8, None, 8, &rows.replace('3', "\"3\"")).err().unwrap().to_string();
        assert!(error.contains("integers, dates or timestamps"), "{error}");
    }

    #[test]
    fn a_missing_column_names_what_there_is() {
        let (schema, fields) = order();
        let batch = parse(vec![fields[1].clone()], r#"{"orders": []}"#);
        let error = Frame::new(&schema, &batch, false).unwrap_err().to_string();
        assert!(error.contains("'/age'") && error.contains("orders"), "{error}");
    }
}
