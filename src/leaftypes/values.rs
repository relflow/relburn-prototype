//! The cells of a column as a data type reads them, what it makes of each, and what it writes back.

use anyhow::{Context, Result};
use arrow::array::{Array, ArrayRef, AsArray, Float64Array, ListArray, StringArray};
use arrow::compute::cast;
use arrow::datatypes::{DataType as Arrow, Field};
use rand::{Rng, RngCore};
use std::sync::Arc;

use super::helpers::classes::best;
use super::helpers::vocabulary::Seen;
use crate::tensors::{Content, state};

/// The cells of one field that hold a value.
#[derive(Clone, Copy, Debug)]
pub struct Column<'a> {
    pub address: &'a str,
    /// What each of its sources holds: a value for every cell, and no nulls.
    pub sources: &'a [ArrayRef],
    /// The salt of this batch, shared by every field: random for each batch while training, and 0
    /// otherwise, so that no hash is learned by heart.
    pub salt: u64,
    /// Whether the batch trains, so that a field with a [`Vocabulary`](super::Vocabulary) admits its labels.
    pub learn: bool,
}

impl<'a> Column<'a> {
    /// The cells of a batch that does not train.
    pub fn new(address: &'a str, sources: &'a [ArrayRef]) -> Self {
        Self { address, sources, salt: 0, learn: false }
    }

    /// How many cells there are.
    pub fn cells(&self) -> usize {
        self.sources[0].len()
    }

    /// The type of a source's values, whether a dictionary holds them or not.
    pub fn kind(&self, source: usize) -> &Arrow {
        match self.sources[source].data_type() {
            Arrow::Dictionary(_, value) => value,
            kind => kind,
        }
    }

    /// A source cast to `kind`, so that a type reads one kind of array, however the data holds its values. A cell whose
    /// value does not fit is null.
    pub fn cast(&self, source: usize, kind: &Arrow) -> Result<ArrayRef> {
        cast(&self.sources[source], kind).with_context(|| format!("cannot read {} as {kind}", self.kind(source)))
    }

    /// A source of numbers, or of booleans as 0 and 1.
    pub fn numbers(&self, source: usize) -> Result<Float64Array> {
        Ok(self.cast(source, &Arrow::Float64)?.as_primitive().clone())
    }

    /// A source of text.
    pub fn texts(&self, source: usize) -> Result<StringArray> {
        Ok(self.cast(source, &Arrow::Utf8)?.as_string().clone())
    }

    /// A source of lists, with their elements cast to `kind`. A value that is no list is one of itself alone.
    pub fn lists(&self, source: usize, kind: &Arrow) -> Result<ListArray> {
        let kind = Arrow::List(Arc::new(Field::new_list_field(kind.clone(), true)));
        let (item, offsets, elements, nulls) = self.cast(source, &kind)?.as_list().clone().into_parts();
        // A slice of a longer array still holds the elements of all its lists.
        let (first, last) = (offsets.first(), offsets.last());
        let elements = elements.slice(first as usize, (last - first) as usize);
        Ok(ListArray::new(item, offsets.subtract(first), elements, nulls))
    }
}

/// What a type makes of one cell.
#[derive(Clone, Debug, PartialEq)]
pub enum Cell<T> {
    /// A value it reads.
    Known(T),
    /// A value it has not learned, such as a new label. It keeps its state alone.
    Unknown,
    /// A value that means nothing to the type, such as NaN. It reads as state `other`.
    Other,
    /// A value that turns out to be missing, such as a pair with a missing half. It reads as state `null`.
    Missing,
    /// A mistake, with why. It fails the batch, or when serving just its row, where it reads as state `other`.
    Mistake(String),
}

/// What a type made of a column.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Encoded<T = Content> {
    pub content: T,
    /// Cells the content covers, in order. `None` means all. An uncovered cell keeps its state, but
    /// adds nothing to its token and nothing to a loss.
    pub cells: Option<Vec<u32>>,
    /// Cells whose value means nothing to this type, such as NaN, or is a mistake. They read as state `other`.
    pub others: Vec<u32>,
    /// Cells whose value turns out to be missing, such as a pair with a missing half. They read as
    /// state `null`, as a missing value does.
    pub nulls: Vec<u32>,
    /// Cells that are mistakes, with why. They fail the batch, or just their row when serving.
    pub faults: Vec<(u32, String)>,
    /// The batch's own labels, for a field with a [`Vocabulary`](super::Vocabulary) encoding a training batch. Its
    /// content numbers them by place until the field has [admitted](super::Field::vocabulary) them.
    pub labels: Option<Seen>,
}

impl<T> Encoded<T> {
    /// Content that covers every cell.
    pub fn new(content: T) -> Self {
        Self { content, cells: None, others: Vec::new(), nulls: Vec::new(), faults: Vec::new(), labels: None }
    }

    /// The same cells with other content.
    pub fn map<U>(self, make: impl FnOnce(T) -> U) -> Encoded<U> {
        let Self { content, cells, others, nulls, faults, labels } = self;
        Encoded { content: make(content), cells, others, nulls, faults, labels }
    }
}

impl<T> Encoded<Vec<T>> {
    /// Sort cells by what a type makes of each, keeping the values it knows.
    pub fn sort(cells: impl IntoIterator<Item = Cell<T>>) -> Self {
        let cells = cells.into_iter();
        let mut sorted = Self::new(Vec::with_capacity(cells.size_hint().0));
        for (at, cell) in (0..).zip(cells) {
            match cell {
                Cell::Known(value) => {
                    sorted.content.push(value);
                    sorted.cells.iter_mut().for_each(|cells| cells.push(at));
                    continue;
                }
                Cell::Unknown => {}
                Cell::Other => sorted.others.push(at),
                Cell::Missing => sorted.nulls.push(at),
                Cell::Mistake(why) => {
                    sorted.others.push(at);
                    sorted.faults.push((at, why));
                }
            }
            // Until the first cell without a value, the content covers all.
            sorted.cells.get_or_insert_with(|| (0..at).collect());
        }
        sorted
    }

    /// While training, leave out a `share` of the values at random. They then read as unknown, so that a model learns
    /// what an unknown one means.
    pub fn hide(self, share: f64, noise: Option<&mut dyn RngCore>) -> Self {
        let Some(noise) = noise.filter(|_| share > 0.0) else { return self };
        let cells = self.cells.unwrap_or_else(|| (0..self.content.len() as u32).collect());
        let kept = cells.into_iter().zip(self.content).filter(|_| noise.random::<f64>() >= share);
        let (cells, content) = kept.unzip();
        Self { content, cells: Some(cells), ..self }
    }
}

/// How many cells of a column a profile learned nothing from, by why.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Skipped {
    /// Their value means nothing to the type, as in [`Encoded::others`].
    pub others: u64,
    /// Their value turned out to be missing, as in [`Encoded::nulls`].
    pub nulls: u64,
    /// They hold one of the values the field declares as its hurdle, which are a state of their own.
    pub hurdled: u64,
}

impl<T> From<&Encoded<T>> for Skipped {
    fn from(encoded: &Encoded<T>) -> Self {
        Self { others: encoded.others.len() as u64, nulls: encoded.nulls.len() as u64, hurdled: 0 }
    }
}

/// What a pass over held-out data adds up of one target, for [`Head::metrics`](super::Head::metrics).
#[derive(Clone, Debug, Default)]
pub struct Sums {
    /// Records the pass asked about that hold a value.
    pub valued: f64,
    /// Those of them the truth covers, which are scored.
    pub cells: f64,
    /// The content loss of every cell scored.
    pub loss: f64,
    /// What [`Head::tally`](super::Head::tally) gave of each batch. Empty where no cell was scored.
    pub tally: Vec<f64>,
}

impl Sums {
    /// A number of the tally by its place, 0 where no cell was scored.
    pub fn at(&self, place: usize) -> f64 {
        self.tally.get(place).copied().unwrap_or(0.0)
    }
}

/// The cells whose answers a head writes.
#[derive(Debug, Default)]
pub struct Written {
    pub cells: usize,
    /// The probability of each [`state`] of every cell, `state::COUNT` to a cell. Empty when unknown.
    pub states: Vec<f32>,
}

impl Written {
    /// Whether each cell is likeliest to hold a value, the first state winning a tie. Every cell
    /// does when the states are unknown.
    pub fn valued(&self) -> Vec<bool> {
        if self.states.is_empty() {
            return vec![true; self.cells];
        }
        let valued = |chances: &[f32]| best(chances, 1).next() == Some(state::VALUED);
        self.states.chunks(state::COUNT).map(valued).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{
        BooleanArray, Decimal128Array, DictionaryArray, FixedSizeListArray, Float32Array, Int8Array, Int64Array,
        LargeListArray, NullArray,
    };
    use arrow::compute::{filter, is_not_null};
    use arrow::datatypes::{Float32Type, Float64Type, Int32Type, Int64Type};

    /// What is read of a column that holds these values, its nulls aside.
    fn read<T>(array: ArrayRef, read: impl Fn(&Column) -> Result<T>) -> T {
        let sources = [filter(&array, &is_not_null(&array).unwrap()).unwrap()];
        read(&Column::new("/x", &sources)).unwrap()
    }

    #[test]
    fn a_column_reads_as_one_type_however_the_data_holds_it() {
        let whole: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), None, Some(0)]));
        let kind = Arrow::Dictionary(Box::new(Arrow::Int8), Box::new(Arrow::Int64));
        let numbers: [ArrayRef; 5] = [
            cast(&whole, &kind).unwrap(),
            whole,
            Arc::new(Int8Array::from(vec![1, 0])),
            Arc::new(Decimal128Array::from(vec![100, 0]).with_precision_and_scale(5, 2).unwrap()),
            Arc::new(BooleanArray::from(vec![true, false])),
        ];
        for array in numbers {
            let kind = array.data_type().clone();
            assert_eq!(read(array, |column| column.numbers(0)).values().as_ref(), [1.0, 0.0], "{kind}");
        }
        let words: DictionaryArray<Int32Type> = vec![Some("a"), None, Some("b")].into_iter().collect();
        let texts = read(Arc::new(words), |column| column.texts(0));
        assert_eq!(texts.iter().flatten().collect::<Vec<_>>(), ["a", "b"]);
    }

    #[test]
    fn lists_read_as_one_type_whatever_their_layout_and_a_value_is_a_list_of_itself() {
        let pairs = || [Some([Some(1.0), Some(2.0)]), None, Some([Some(3.0), None])];
        let lists: [ArrayRef; 3] = [
            Arc::new(ListArray::from_iter_primitive::<Float64Type, _, _>(pairs())),
            Arc::new(LargeListArray::from_iter_primitive::<Float64Type, _, _>(pairs())),
            Arc::new(FixedSizeListArray::from_iter_primitive::<Float64Type, _, _>(pairs(), 2)),
        ];
        for array in lists {
            let kind = array.data_type().clone();
            let read = read(array, |column| column.lists(0, &Arrow::Float32));
            assert_eq!(read.offsets().lengths().collect::<Vec<_>>(), [2, 2], "{kind}");
            let found: Vec<Option<f32>> = read.values().as_primitive::<Float32Type>().iter().collect();
            assert_eq!(found, [Some(1.0), Some(2.0), Some(3.0), None], "{kind}");
        }
        let alone = read(Arc::new(Float32Array::from(vec![4.0, 5.0])), |column| column.lists(0, &Arrow::Int64));
        assert_eq!(alone.offsets().lengths().collect::<Vec<_>>(), [1, 1]);
        assert_eq!(alone.values().as_primitive::<Int64Type>().values().as_ref(), [4, 5]);
        assert_eq!(read(Arc::new(NullArray::new(2)), |column| column.lists(0, &Arrow::Utf8)).len(), 0);
    }

    /// A slice of an array of lists still holds the elements of the lists it leaves out.
    #[test]
    fn lists_of_a_slice_hold_their_own_elements_alone() {
        let rows = [[Some(1.0), Some(2.0)], [Some(3.0), Some(4.0)], [Some(5.0), Some(6.0)]].map(Some);
        let array: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Float32Type, _, _>(rows));
        for kind in [Arrow::Float32, Arrow::Float64] {
            let lists = Column::new("/x", &[array.slice(1, 1)]).lists(0, &kind).unwrap();
            assert_eq!((lists.len(), lists.values().len(), lists.offsets().first()), (1, 2, 0), "{kind}");
        }
    }

    #[test]
    fn cells_are_sorted_by_what_a_type_makes_of_them() {
        let why = || "is a mistake".to_string();
        let cells =
            [Cell::Known('a'), Cell::Missing, Cell::Mistake(why()), Cell::Unknown, Cell::Other, Cell::Known('b')];
        let sorted = Encoded::sort(cells);
        assert_eq!((sorted.content, sorted.cells), (vec!['a', 'b'], Some(vec![0, 5])));
        assert_eq!((sorted.nulls, sorted.others), (vec![1], vec![2, 4]));
        assert_eq!(sorted.faults, [(2, why())]);
        // Where every cell has a value the content covers all.
        assert_eq!(Encoded::sort([Cell::Known(1), Cell::Known(2)]), Encoded::new(vec![1, 2]));
        assert_eq!(Encoded::sort([Cell::<u8>::Unknown]).cells, Some(vec![]));
    }
}
