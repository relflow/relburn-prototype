//! Where every token sits: nested lists as flat tokens with bounds, never padded.
//!
//! A branch's tokens form one flat run, record after record. Two sets of bounds cut that run into
//! sequences: one per record, and one per list, whose tokens are mixed and pooled into the parent's
//! summary tokens. `Cross` reads each record's tokens from a grid of its slots, [`Crossing`].
//!
//! A branch with `fieldwise=False` pools the tokens of each record into one before they mix. Its layout is of those:
//! whoever reads the branch reads them, and [`Fields`] keeps the tokens they are pooled from.

use std::ops::Range;
use std::sync::Arc;

use crate::data::frame::{Frame, Level};
use crate::nn::mixer::Lists;
use crate::schema::Schema;
use crate::tensors::{Bounds, Crops, Crossing, Positions};

/// The token layout of one branch in one batch.
///
/// Tokens are read from the branch's cells: every input leaf of each record, record after record, then the summary
/// tokens of each child branch, list after list.
#[derive(Clone, Debug, Default)]
pub struct Layout {
    /// Cell each token is read from. `None` when tokens already are the cells in order.
    pub take: Option<Arc<Vec<i64>>>,
    pub tokens: usize,
    /// Token bounds of each record.
    pub records: Bounds,
    /// Token bounds of each list that holds tokens.
    pub lists: Bounds,
    /// Position of each token within its record.
    pub slots: Arc<Vec<u32>>,
    /// Position of each token within its list.
    pub positions: Arc<Vec<u32>>,
    /// With an index: the record of each token, and the position of each record by it.
    pub index: Option<(Arc<Vec<u32>>, Positions)>,
    /// Parent record of each token.
    pub token_parents: Arc<Vec<i64>>,
    /// Parent record of each list that holds tokens.
    pub list_parents: Arc<Vec<i64>>,
    /// Share of the branch's capacity each list fills.
    pub fill: Arc<Vec<f32>>,
    /// Which of the lists that hold tokens is each parent record's, if its list does.
    pub summary: Vec<Option<u32>>,
    /// Whether each input cell has a token.
    pub present: Vec<bool>,
    /// Those that do and their bounds for each record, when some do not.
    pub cells: Option<(Arc<Vec<i64>>, Bounds)>,
    /// With more than one slot a record: its tokens in a grid of every record's slots, which `Cross` reads.
    pub cross: Option<Crossing>,
    /// For a branch of one token for each record: the tokens of its fields. `take`, `cells` and `cross` are theirs.
    pub fields: Option<Fields>,
}

/// The tokens of each record's fields, in a branch that pools them into one.
#[derive(Clone, Debug)]
pub struct Fields {
    /// Their bounds for each record.
    pub records: Bounds,
    /// Parent record of each.
    pub token_parents: Arc<Vec<i64>>,
}

/// A child branch as the branch that holds it reads it.
struct Child<'a> {
    layout: &'a Layout,
    /// Summary tokens of each of its lists.
    outputs: usize,
    /// The slot of the first of them in the record that holds the list.
    slot: usize,
    /// Where the summary tokens of all its lists begin among the cells of the branch that holds it.
    first: usize,
}

impl Child<'_> {
    /// The cells of the summary tokens under a record. There are none where its list holds no tokens.
    fn cells(&self, record: usize) -> Range<usize> {
        let summary = self.layout.summary[record].map(|list| self.first + list as usize * self.outputs);
        summary.map_or(0..0, |first| first..first + self.outputs)
    }
}

/// The children of a branch that has `inputs` input cells.
fn children<'a>(schema: &Schema, branch: usize, layouts: &'a [Layout], inputs: usize) -> Vec<Child<'a>> {
    let children = schema.branches[branch].children.iter();
    let laid = children.scan(inputs, |cells, &(child, slot)| {
        let (layout, outputs, first) = (&layouts[child], schema.branches[child].outputs, *cells);
        *cells += outputs * layout.list_parents.len();
        Some(Child { layout, outputs, slot, first })
    });
    laid.collect()
}

/// The tokens of some records, one record after another: the cell each is read from, its slot, and their bounds for each
/// record. `inputs` has the slot of each input leaf, and `present` says which of their cells have a token.
fn tokens(records: usize, inputs: &[u32], children: &[Child], present: &[bool]) -> (Vec<i64>, Vec<u32>, Bounds) {
    let mut cells = Vec::with_capacity(present.len());
    let (mut slots, mut ends) = (Vec::with_capacity(present.len()), vec![0]);
    for record in 0..records {
        for (cell, &slot) in (record * inputs.len()..).zip(inputs).filter(|&(cell, _)| present[cell]) {
            cells.push(cell as i64);
            slots.push(slot);
        }
        for child in children {
            let summary = child.cells(record);
            slots.extend((child.slot..child.slot + summary.len()).map(|slot| slot as u32));
            cells.extend(summary.map(|cell| cell as i64));
        }
        ends.push(cells.len() as u32);
    }
    (cells, slots, ends.into())
}

impl Layout {
    /// Lay out every branch of a frame. For each, `present` says which input cells have a token, and `capacity` how many
    /// tokens a list can hold.
    pub fn all(
        schema: &Schema,
        frame: &Frame,
        capacity: &[usize],
        present: &dyn Fn(usize) -> Vec<bool>,
    ) -> Vec<Layout> {
        let mut layouts = vec![Layout::default(); schema.branches.len()];
        // Children first: a parent's tokens include their summaries.
        for branch in (0..schema.branches.len()).rev() {
            let level = &frame.levels[branch];
            layouts[branch] = Layout::new(schema, branch, level, &layouts, capacity[branch], present(branch));
        }
        layouts
    }

    /// Lay out one branch, where `layouts` already holds those of its children.
    fn new(
        schema: &Schema,
        branch: usize,
        level: &Level,
        layouts: &[Layout],
        capacity: usize,
        present: Vec<bool>,
    ) -> Self {
        let node = &schema.branches[branch];
        let inputs: Vec<u32> = schema.inputs(branch).map(|leaf| schema.leaves[leaf].slot as u32).collect();
        let children = children(schema, branch, layouts, present.len());
        let (cells, mut slots, mut records) = tokens(level.len(), &inputs, &children, &present);
        let all =
            children.last().map_or(present.len(), |last| last.first + last.outputs * last.layout.list_parents.len());
        let take = gather(cells, all);
        let summaries = children.iter().flat_map(|child| child.slot..child.slot + child.outputs);
        let taken = inputs.iter().map(|&slot| slot as usize).chain(summaries).collect();
        let cross = Crossing::new(taken, &records, &slots);
        let cells = present.contains(&false).then(|| {
            let there = present.chunks(inputs.len()).map(|record| record.iter().filter(|&&present| present).count());
            let cells = (0..).zip(&present).filter(|(_, present)| **present).map(|(cell, _)| cell);
            (Arc::new(cells.collect()), Bounds::from_lengths(there))
        });

        // The record of each token, and through it where the token sits in its list.
        let mut record: Vec<u32> = records.run_ids().map(|record| record as u32).collect();
        let token_parents = |record: &[u32]| -> Arc<Vec<i64>> {
            Arc::new(record.iter().map(|&record| i64::from(level.parents[record as usize])).collect())
        };
        let (mut fields, mut width) = (None, node.slots as u32);
        if node.rowwise {
            // What its lists hold is a token for each record that has any, pooled from those.
            let pooled = Bounds::from_lengths(records.runs().map(|tokens| tokens.len().min(1)));
            fields = Some(Fields {
                records: std::mem::replace(&mut records, pooled),
                token_parents: token_parents(&record),
            });
            record.dedup();
            (slots, width) = (vec![0; record.len()], 1);
        }
        let positions =
            record.iter().zip(&slots).map(|(&record, slot)| level.positions[record as usize] * width + slot);
        let positions = Arc::new(positions.collect());

        let lists = level.bounds.through(&records);
        let list_parents = (0..).zip(lists.runs()).filter(|(_, tokens)| !tokens.is_empty()).map(|(parent, _)| parent);
        let list_parents: Vec<i64> = list_parents.collect();
        let mut summary = vec![None; lists.len()];
        (0..).zip(&list_parents).for_each(|(list, &parent)| summary[parent as usize] = Some(list));
        let lists = Bounds::from_lengths(lists.runs().map(|tokens| tokens.len()).filter(|&tokens| tokens > 0));
        Layout {
            take,
            tokens: record.len(),
            records,
            fill: Arc::new(shares(&lists, capacity)),
            lists,
            slots: Arc::new(slots),
            positions,
            token_parents: token_parents(&record),
            index: level.index.clone().map(|positions| (Arc::new(record), positions)),
            list_parents: Arc::new(list_parents),
            summary,
            present,
            cells,
            cross,
            fields,
        }
    }

    /// What rotary attention turns each token by in its list: its position, or that of its record by an index.
    pub fn rotary_positions(&self) -> Positions {
        match &self.index {
            Some((records, positions)) => Arc::new(records.iter().map(|&record| positions[record as usize]).collect()),
            None => rotary(&self.positions),
        }
    }

    /// The windows cut from its lists, as lists of their own of a branch that holds up to `capacity` tokens in one.
    pub fn windows(&self, crops: &Crops, capacity: usize) -> Lists {
        let positions = match &self.index {
            Some((records, positions)) => {
                Arc::new(crops.take.iter().map(|&token| positions[records[token as usize] as usize]).collect())
            }
            None => rotary(&crops.steps),
        };
        let fill = Arc::new(shares(&crops.bounds, capacity));
        Lists { bounds: crops.bounds.clone(), positions, fill, steps: Some(crops.steps.clone()) }
    }
}

/// Positions as rotary attention turns by them.
fn rotary(positions: &[u32]) -> Positions {
    Arc::new(positions.iter().map(|&position| position as f32).collect())
}

/// The share of `capacity` that each list fills.
fn shares(lists: &Bounds, capacity: usize) -> Vec<f32> {
    lists.runs().map(|list| list.len() as f32 / capacity as f32).collect()
}

/// The rows to gather out of `count`, or `None` where they are all of them in order.
pub fn gather(rows: Vec<i64>, count: usize) -> Option<Arc<Vec<i64>>> {
    let whole = rows.len() == count && rows.iter().zip(0..).all(|(&row, at)| row == at);
    (!whole).then(|| Arc::new(rows))
}

impl Crossing {
    /// `taken` are the slots that bring a token to a record, `records` bounds the tokens of each record, and `slots` has
    /// the slot of each token. `None` with one slot a record or none.
    fn new(mut taken: Vec<usize>, records: &Bounds, slots: &[u32]) -> Option<Self> {
        if taken.len() < 2 {
            return None;
        }
        taken.sort_unstable();
        let mut column = vec![0; taken[taken.len() - 1] + 1];
        taken.iter().enumerate().for_each(|(at, &slot)| column[slot] = at);
        let cell = |(record, &slot): (usize, &u32)| (record * taken.len() + column[slot as usize]) as i64;
        let tokens = records.run_ids().zip(slots).map(cell).collect();
        Some(Self { slots: taken.len(), records: records.len(), tokens: Arc::new(tokens) })
    }
}

/// What sits next to a target: the other fields of its record, and child branches summed up in one
/// token.
#[derive(Clone, Debug)]
pub struct Siblings {
    /// Cells to read, or `None` for all input cells of the branch in order.
    pub take: Option<Arc<Vec<i64>>>,
    /// Those of each record.
    pub bounds: Bounds,
}

impl Siblings {
    /// What sits next to the targets of a branch with `fields` input leaves, or, `without` its own index among them, next
    /// to a target that is also read. `None` where no record can have anything there.
    fn new(layout: &Layout, fields: usize, children: &[Child], without: Option<usize>) -> Option<Self> {
        let others = (0..fields).filter(|&field| Some(field) != without);
        let single: Vec<&Child> = children.iter().filter(|child| child.outputs == 1).collect();
        if others.clone().next().is_none() && single.is_empty() {
            return None;
        }
        let (mut take, mut ends) = (Vec::new(), vec![0]);
        for record in 0..layout.records.len() {
            let cells = others.clone().map(|field| record * fields + field).filter(|&cell| layout.present[cell]);
            take.extend(cells.chain(single.iter().flat_map(|child| child.cells(record))).map(|cell| cell as i64));
            ends.push(take.len() as u32);
        }
        Some(Siblings { take: gather(take, layout.present.len()), bounds: ends.into() })
    }
}

/// How the targets of one branch read the rest of their row.
///
/// Every record of the branch asks one query. Queries attend to the summaries and mixed tokens of
/// each branch on the path from the root, for their whole row.
#[derive(Clone, Debug, Default)]
pub struct RowReads {
    pub branch: usize,
    /// Branches read, root first.
    pub path: Vec<usize>,
    /// Memory token order over the path's summaries and tokens, laid end to end.
    pub take: Option<Arc<Vec<i64>>>,
    /// Memory and queries of each row that has queries.
    pub memory: Bounds,
    pub queries: Bounds,
    /// Those of the queries and of the memory in their row. `None` when every row asks a single query.
    pub positions: Option<(Positions, Positions)>,
    /// Learned query each record starts from.
    pub query_index: Arc<Vec<i64>>,
    /// Whether positions are unbounded, so queries also carry a sinusoidal signal of their position.
    pub unbounded: bool,
    pub siblings: Option<Siblings>,
    /// How each target that is also read reads its row, which differs from the others.
    pub input_targets: Vec<InputTarget>,
}

/// A target that is also read, and how it reads its row.
///
/// The leaf's own tokens come after the rest of the row, wherever they are present: the hidden token of a hidden
/// record, the value of a visible one. What stands beside the target leaves its own field out.
#[derive(Clone, Debug)]
pub struct InputTarget {
    pub leaf: usize,
    pub siblings: Option<Siblings>,
    /// Memory token order over the path's summaries and tokens, then the branch's input cells.
    pub take: Arc<Vec<i64>>,
    /// Memory of each row that has queries.
    pub memory: Bounds,
    /// Those of its memory in the row, when the branch is nested.
    pub positions: Option<Positions>,
}

/// How the targets of a branch with one token for each record read it: each its own record's token, as the list's
/// mixer left it.
#[derive(Clone, Debug)]
pub struct Readout {
    pub branch: usize,
    /// Token of each record, or the number of tokens for a record that has none.
    pub take: Arc<Vec<i64>>,
}

impl Readout {
    pub fn new(branch: usize, layout: &Layout) -> Self {
        let token = |own: Range<usize>| if own.is_empty() { layout.tokens } else { own.start } as i64;
        Self { branch, take: Arc::new(layout.records.runs().map(token).collect()) }
    }
}

/// Learned queries a branch's targets need: one per position, over the bounded axes.
pub fn query_count(schema: &Schema, branch: usize) -> usize {
    schema.path(branch).iter().filter_map(|&ancestor| schema.records(ancestor)).product()
}

/// Tokens that lie side by side in what a row reads: the summaries of a branch, its mixed tokens, or a target's own.
struct Segment {
    /// Where each is read from.
    cells: Vec<i64>,
    /// Those of each row.
    rows: Bounds,
    /// Where each sits in its segment.
    positions: Vec<u32>,
    /// How many positions each row has in the segment.
    spans: Vec<u32>,
}

/// The segments that a row reads, whose cells lie end to end: for each branch of `path`, its summaries and then its
/// tokens.
fn segments(schema: &Schema, layouts: &[Layout], path: &[usize], row_positions: &[RowPositions]) -> Vec<Segment> {
    let mut segments: Vec<Segment> = Vec::with_capacity(2 * path.len());
    let mut add = |rows: Bounds, positions: Vec<u32>, spans: Vec<u32>| {
        let first = segments.iter().map(|segment| segment.cells.len()).sum::<usize>() as i64;
        segments.push(Segment { cells: (first..first + positions.len() as i64).collect(), rows, positions, spans });
    };
    for (depth, &ancestor) in path.iter().enumerate() {
        let (node, layout) = (&schema.branches[ancestor], &layouts[ancestor]);
        // The summaries of the lists that the records above hold. A row holds the root's list itself.
        let (above, outputs) = (&row_positions[depth.saturating_sub(1)], node.outputs as u32);
        let there = |records: Range<usize>| layout.summary[records].iter().flatten().count() * node.outputs;
        let positions = layout.list_parents.iter().map(|&parent| above.positions[parent as usize]);
        add(
            Bounds::from_lengths(above.rows.runs().map(there)),
            positions.flat_map(|position| (0..outputs).map(move |output| position * outputs + output)).collect(),
            above.spans.iter().map(|span| span * outputs).collect(),
        );
        let (own, slots) = (&row_positions[depth], if node.rowwise { 1 } else { node.slots as u32 });
        let positions = layout.records.run_ids().map(|record| own.positions[record]);
        add(
            own.rows.through(&layout.records),
            positions.zip(&*layout.slots).map(|(position, slot)| position * slots + slot).collect(),
            own.spans.iter().map(|span| span * slots).collect(),
        );
    }
    segments
}

/// What each of some `rows` reads, segment after segment: the cells, their bounds for each row, and where each sits.
fn memory<'a>(rows: &[usize], segments: impl Iterator<Item = &'a Segment> + Clone) -> (Vec<i64>, Bounds, Vec<u32>) {
    let (mut cells, mut ends, mut positions) = (Vec::new(), vec![0], Vec::new());
    for &row in rows {
        let mut first = 0;
        for segment in segments.clone() {
            let tokens = segment.rows.run(row);
            cells.extend_from_slice(&segment.cells[tokens.clone()]);
            positions.extend(segment.positions[tokens].iter().map(|position| first + position));
            first += segment.spans[row];
        }
        ends.push(cells.len() as u32);
    }
    (cells, ends.into(), positions)
}

impl RowReads {
    /// How the targets of `branch` that are `wanted` read their rows. A target that is also read costs a
    /// row's whole memory again, and a task may choose among a hundred of them for each batch.
    pub fn new(
        schema: &Schema,
        frame: &Frame,
        layouts: &[Layout],
        branch: usize,
        wanted: &dyn Fn(usize) -> bool,
    ) -> Self {
        let path = schema.path(branch);
        let row_positions = row_positions(schema, frame, &path);
        let segments = segments(schema, layouts, &path, &row_positions);
        let cells = segments.iter().map(|segment| segment.cells.len()).sum::<usize>();
        let own = &row_positions[path.len() - 1];
        // Only rows that hold a record of the branch ask anything.
        let asking: Vec<usize> = (0..frame.rows).filter(|&row| !own.rows.run(row).is_empty()).collect();
        let (take, bounds, positions) = memory(&asking, segments.iter());
        let nested = path.len() > 1;

        let (layout, fields) = (&layouts[branch], schema.inputs(branch).count());
        let children = children(schema, branch, layouts, layout.present.len());
        let read = schema.inputs(branch).enumerate().filter(|&(_, leaf)| schema.leaves[leaf].scored && wanted(leaf));
        let input_targets = read.map(|(field, leaf)| {
            let there = |&record: &usize| layout.present[record * fields + field];
            let records: Vec<usize> = (0..frame.levels[branch].len()).filter(there).collect();
            let mine = Segment {
                cells: records.iter().map(|record| (cells + record * fields + field) as i64).collect(),
                rows: Bounds::from_lengths(own.rows.runs().map(|row| row.filter(there).count())),
                positions: records.iter().map(|&record| own.positions[record]).collect(),
                spans: own.spans.clone(),
            };
            let (take, memory, positions) = memory(&asking, segments.iter().chain([&mine]));
            let siblings = Siblings::new(layout, fields, &children, Some(field));
            InputTarget { leaf, siblings, take: Arc::new(take), memory, positions: nested.then(|| rotary(&positions)) }
        });
        RowReads {
            branch,
            input_targets: input_targets.collect(),
            take: gather(take, cells),
            memory: bounds,
            queries: Bounds::from_lengths(asking.iter().map(|&row| own.rows.run(row).len())),
            positions: nested.then(|| (rotary(&own.positions), rotary(&positions))),
            query_index: Arc::new(query_index(schema, frame, &path)),
            unbounded: path.iter().any(|&ancestor| schema.branches[ancestor].length.is_none()),
            siblings: Siblings::new(layout, fields, &children, None),
            path,
        }
    }
}

/// Where the records of one branch sit within their row.
struct RowPositions {
    /// The records of each row.
    rows: Bounds,
    /// The structural position of each record in its row.
    positions: Vec<u32>,
    /// How many positions each row has.
    spans: Vec<u32>,
}

/// Number every record of each branch on `path` by its structural position within its row.
///
/// Bounded branches use their declared length, so a position means the same in every row. A branch
/// without a length counts the positions its row actually holds.
fn row_positions(schema: &Schema, frame: &Frame, path: &[usize]) -> Vec<RowPositions> {
    let rows = frame.rows;
    let mut found = vec![RowPositions { rows: Bounds::even(rows, 1), positions: vec![0; rows], spans: vec![1; rows] }];
    let mut bounded = true;
    for &ancestor in &path[1..] {
        let (level, above) = (&frame.levels[ancestor], &found[found.len() - 1]);
        let mut own =
            RowPositions { rows: above.rows.through(&level.bounds), positions: Vec::new(), spans: Vec::new() };
        bounded &= schema.branches[ancestor].length.is_some();
        if let (true, Some(length)) = (bounded, schema.records(ancestor)) {
            let length = length as u32;
            let records = level.parents.iter().zip(&level.positions);
            own.positions
                .extend(records.map(|(&parent, &position)| above.positions[parent as usize] * length + position));
            own.spans.extend(above.spans.iter().map(|span| span * length));
        } else {
            for parents in above.rows.runs() {
                let mut start = 0;
                for parent in parents {
                    own.positions
                        .extend(level.positions[level.bounds.run(parent)].iter().map(|position| start + position));
                    start += level.lengths[parent];
                }
                own.spans.push(start);
            }
        }
        found.push(own);
    }
    found
}

/// The learned query of each record: its position over the bounded axes of `path`.
fn query_index(schema: &Schema, frame: &Frame, path: &[usize]) -> Vec<i64> {
    let mut queries = vec![0; frame.rows];
    for &ancestor in &path[1..] {
        let level = &frame.levels[ancestor];
        let records = level.parents.iter().zip(&level.positions);
        queries = match schema.records(ancestor) {
            Some(length) => records
                .map(|(&parent, &position)| queries[parent as usize] * length as i64 + i64::from(position))
                .collect(),
            None => records.map(|(&parent, _)| queries[parent as usize]).collect(),
        };
    }
    queries
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::frame::tests::{order, parse};

    /// The layouts of a frame that hides nothing.
    fn layouts(schema: &Schema, frame: &Frame) -> Vec<Layout> {
        let capacity: Vec<usize> = (0..schema.branches.len()).map(|branch| schema.capacity(branch).unwrap()).collect();
        let every = |branch: usize| vec![true; frame.levels[branch].len() * schema.inputs(branch).count()];
        Layout::all(schema, frame, &capacity, &every)
    }

    #[test]
    fn absent_lists_own_no_tokens() {
        let (schema, fields) = order();
        let batch = parse(
            fields,
            r#"{"age": 1, "orders": [{"amount": 1}, {"amount": 2, "items": [{"price": 1}]}]}
               {"age": 2, "orders": []}"#,
        );
        let frame = Frame::new(&schema, &batch, false).unwrap();
        let layouts = layouts(&schema, &frame);
        let (root, orders, items) = (&layouts[0], &layouts[1], &layouts[2]);
        // Only the second order holds an item.
        assert_eq!(items.summary, vec![None, Some(0)]);
        assert_eq!(*items.fill, vec![0.5]);
        // Order 1 is its amount; order 2 is its amount and two summary tokens.
        assert_eq!(orders.records, vec![0, 1, 4].into());
        assert_eq!(orders.take, None);
        assert_eq!(*orders.slots, vec![0, 0, 1, 2]);
        assert_eq!(*orders.positions, vec![0, 3, 4, 5]);
        assert_eq!(orders.summary, vec![Some(0), None]);
        // Row 1 is its age and the orders summary; row 2 is its age alone.
        assert_eq!(root.lists, vec![0, 3, 4].into());
        assert_eq!(root.take, Some(Arc::new(vec![0, 2, 3, 1])));
    }

    #[test]
    fn branches_lay_their_tokens_in_a_grid_of_slots() {
        let (schema, fields) = order();
        let batch = parse(
            fields,
            r#"{"age": 1, "orders": [{"amount": 1}, {"amount": 2, "items": [{"price": 1}]}]}
               {"age": 2, "orders": []}"#,
        );
        let frame = Frame::new(&schema, &batch, false).unwrap();
        let layouts = layouts(&schema, &frame);
        let (root, orders, items) = (&layouts[0], &layouts[1], &layouts[2]);
        // Order 1 is its amount; order 2 is its amount and two summary tokens.
        let grid = orders.cross.as_ref().unwrap();
        assert_eq!((grid.slots, grid.records), (3, 2));
        assert_eq!(*grid.tokens, vec![0, 3, 4, 5]);
        // Row 1 is its age and two orders summary tokens; row 2 its age alone.
        let grid = root.cross.as_ref().unwrap();
        assert_eq!((grid.slots, grid.records), (3, 2));
        assert_eq!(*grid.tokens, vec![0, 1, 2, 3]);
        // An item is its price alone: one slot, nothing to cross.
        assert!(items.cross.is_none());
        // What fills each column, by which a change carries its part of `Cross`.
        assert_eq!(schema.crossed(0), ["/age#0", "/orders#0", "/orders#1"]);
        assert_eq!(schema.crossed(1), ["/orders/amount#0", "/orders/items#0", "/orders/items#1"]);
        assert_eq!(schema.crossed(2), ["/orders/items/price#0"]);
    }

    #[test]
    fn a_branch_of_records_lays_out_one_token_for_each() {
        let (mut schema, fields) = order();
        schema.branches[1].rowwise = true;
        let batch = parse(
            fields,
            r#"{"age": 1, "orders": [null, {"amount": 2, "items": [{"price": 1}]}]}
               {"age": 2, "orders": []}
               {"age": 3, "orders": [{"amount": 3}, {"amount": 4}]}"#,
        );
        let frame = Frame::new(&schema, &batch, false).unwrap();
        assert_eq!(schema.capacity(1), Some(2), "its capacity counts records");
        let layouts = layouts(&schema, &frame);
        let (root, orders) = (&layouts[0], &layouts[1]);
        assert_eq!((orders.tokens, &orders.records), (3, &Bounds::even(3, 1)));
        // The order that is null leaves its position in the list.
        assert_eq!((orders.positions.to_vec(), orders.slots.to_vec()), (vec![1, 0, 1], vec![0; 3]));
        assert_eq!((&orders.lists, orders.fill.to_vec()), (&vec![0, 1, 3].into(), vec![0.5, 1.0]));
        assert_eq!(orders.summary, vec![Some(0), None, Some(1)]);
        assert_eq!((orders.token_parents.to_vec(), orders.list_parents.to_vec()), (vec![0, 2, 2], vec![0, 2]));
        // What they are pooled from: an amount each, and for the first the two summary tokens of its items.
        let pooled = orders.fields.as_ref().unwrap();
        assert_eq!((&pooled.records, pooled.token_parents.to_vec()), (&vec![0, 3, 4, 5].into(), vec![0, 0, 0, 2, 2]));
        // The root reads its summaries as it reads any.
        assert!(root.fields.is_none() && root.lists == vec![0, 3, 4, 7].into());
        // A target is read from the token of its record, or from none.
        let gone = Layout { records: vec![0, 1, 1, 2].into(), tokens: 2, ..orders.clone() };
        assert_eq!(*Readout::new(1, &gone).take, vec![0, 2, 1]);
    }

    #[test]
    fn nested_targets_read_their_whole_row() {
        let (schema, fields) = order();
        let batch = parse(
            fields,
            r#"{"age": 1, "orders": []}
               {"age": 2, "orders": [{"amount": 1, "items": [{"price": 3}]}, {"amount": 2}]}"#,
        );
        let frame = Frame::new(&schema, &batch, false).unwrap();
        let layouts = layouts(&schema, &frame);
        let reads = RowReads::new(&schema, &frame, &layouts, 1, &|_| true);
        // Row 1 has no orders and asks nothing. Row 2 asks for both of its orders.
        assert_eq!(reads.queries, Bounds::one(2));
        let (queries, memory) = reads.positions.clone().unwrap();
        assert_eq!((queries.to_vec(), reads.query_index.to_vec()), (vec![0.0, 1.0], vec![0, 1]));
        // Root summary, root tokens (age, two summary tokens), orders summary, order tokens.
        assert_eq!(reads.memory, Bounds::one(1 + 3 + 2 + 4));
        // Orders summaries start after one root summary and three root slots; tokens two later.
        assert_eq!(*memory, (0..10).map(|position| position as f32).collect::<Vec<_>>());
        // Beside an order stands its amount. Its items have two summary tokens, so they do not align.
        assert_eq!(reads.siblings.unwrap().bounds, Bounds::even(2, 1));
        assert_eq!(query_count(&schema, 1), 2);
        assert_eq!(query_count(&schema, 2), 4);
    }
}
