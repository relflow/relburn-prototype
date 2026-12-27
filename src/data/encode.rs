//! Frames as the host tensors a network reads.

use anyhow::{Context, Result, bail, ensure};
use rand::RngCore;
use rand::rngs::StdRng;
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use crate::data::frame::{Fault, Frame, LeafCells, Level, raise};
use crate::data::layout::{Layout, Readout, RowReads, Siblings, gather};
use crate::data::mask::{self, DrawKey, Route};
use crate::data::profile::Profile;
use crate::leaftypes::helpers::labels::Label;
use crate::leaftypes::helpers::vocabulary::Sparse;
use crate::leaftypes::{self, AnyField, AnyKind, Column, Encoded, Layer, Layers, Lexicon, Seen, Vocabulary};
use crate::schema::Schema;
use crate::schema::rules::Split;
use crate::tensors::state::{self, balance};
use crate::tensors::{Bounds, Content, Crops, Host, starts};

/// A schema bound to what was measured about its data. It turns frames into batches, and tells a
/// network which fields run together.
#[derive(Clone)]
pub struct BatchEncoder {
    pub schema: Arc<Schema>,
    pub profile: Arc<Profile>,
    pub types: Vec<Arc<dyn AnyKind>>,
    pub codecs: Vec<Arc<dyn AnyField>>,
    /// Input leaves that run as one batch, anywhere in the schema: of one type, with layers of the same
    /// shapes, and that are [`alike`](leaftypes::Field::alike).
    pub groups: Vec<Vec<usize>>,
    /// Index of each input leaf among all of them, and among those of its branch.
    pub input_index: Vec<(usize, usize)>,
    /// The labels of each table that fields share and that grows with them, by the table's name.
    lexicons: BTreeMap<String, Arc<Lexicon>>,
    /// Most tokens one list of each branch can hold.
    pub capacity: Vec<usize>,
}

/// Cells of the fields of one group, field after field.
#[derive(Clone, Debug)]
pub struct FieldGroup {
    pub bounds: Bounds,
    /// Where each cell goes among all input cells.
    pub at: Arc<Vec<i64>>,
    pub content: Content,
}

/// The true values of one target.
#[derive(Clone, Debug, Default)]
pub struct TargetTruth {
    /// Records of its branch it is scored at. `None` means all of them.
    pub asked: Option<Arc<Vec<i64>>>,
    /// State of every record asked about.
    pub states: Vec<i64>,
    /// Records the content covers, counted among those asked about. `None` means all of them.
    pub records: Option<Arc<Vec<i64>>>,
    pub count: usize,
    pub content: Content,
    /// Loss weight of each state, from the state counts as the encoder has them.
    pub balance: Vec<f32>,
}

/// Host tensors of one batch.
#[derive(Clone, Debug, Default)]
pub struct Batch {
    pub rows: usize,
    /// Row of every input cell in the state table. Cells run branch after branch, record after
    /// record, field after field.
    pub states: Vec<i64>,
    /// The input cells of each branch.
    pub cells: Bounds,
    pub groups: Vec<FieldGroup>,
    pub layouts: Vec<Layout>,
    /// One entry per branch with targets, for those of [`Readout`] apart.
    pub reads: Vec<RowReads>,
    pub readouts: Vec<Readout>,
    /// One entry per target, in schema order. Empty when encoding for prediction.
    pub truths: Vec<TargetTruth>,
    /// The windows of each branch that contrasts, in schema order, `None` where they share no record. Empty when
    /// encoding for prediction.
    pub crops: Vec<Option<Crops>>,
    /// For each leaf predictions write, the records a task asks about. Empty unless predicting.
    pub inferred: Vec<Option<Arc<Vec<bool>>>>,
    /// Fields of a training batch whose labels are still to be admitted and numbered, by
    /// [`BatchEncoder::admit`]. The batch runs only once there are none.
    pub pending: Vec<Pending>,
}

/// A field of a training batch, encoded against the batch's own labels, waiting for [`BatchEncoder::admit`]
/// to admit them and number them as the vocabulary does.
#[derive(Clone, Debug)]
pub struct Pending {
    leaf: usize,
    seen: Seen,
    destination: Destination,
}

/// Where a pending field's content goes once it is numbered.
#[derive(Clone, Debug)]
enum Destination {
    /// The content of the next input field of a group, which this holds until the whole group is numbered.
    Input { group: usize, content: Content },
    /// The truth of a target, which holds the content.
    Truth(usize),
}

impl Batch {
    pub fn tokens(&self) -> usize {
        self.layouts.iter().map(|layout| layout.tokens).sum()
    }

    /// Whether it holds a single one of something that the network has a row for: a record of a list, say, or a value of
    /// the fields that run together.
    pub fn single(&self) -> bool {
        let mut rows: Vec<usize> = self.cells.runs().map(|cells| cells.len()).collect();
        for Layout { records, lists, tokens, fields, .. } in &self.layouts {
            rows.extend([records.len(), lists.len(), *tokens]);
            rows.extend(fields.iter().map(|fields| fields.records.total()));
        }
        for group in &self.groups {
            // Fields that run together are padded to as many cells as one has at most.
            rows.extend([group.at.len()].into_iter().chain(group.bounds.runs().map(|cells| cells.len()).max()));
            rows.extend(group.content.tensors.iter().filter_map(|(_, host)| match host {
                Host::Rows(labels) => Some(labels.rows.len()),
                _ => None,
            }));
        }
        let beside = |siblings: &Option<Siblings>| siblings.as_ref().map_or(0, |beside| beside.bounds.total());
        for reads in &self.reads {
            rows.extend([reads.query_index.len(), reads.memory.total(), beside(&reads.siblings)]);
            rows.extend(reads.input_targets.iter().flat_map(|own| [own.memory.total(), beside(&own.siblings)]));
        }
        rows.contains(&1)
    }
}

/// The labels of each table that fields share, by the table's name, in the order of its rows.
pub(crate) type SharedLabels = BTreeMap<String, Vec<Label>>;

/// A frame as its columns are encoded, one leaf after another.
struct Encoding<'a> {
    frame: &'a Frame,
    /// See [`Column::salt`]. Inputs and targets of a batch share it.
    salt: u64,
    /// The numbers types augment a training batch with.
    noise: Option<StdRng>,
    /// The mistakes found so far.
    faults: Vec<Fault>,
}

/// What a type made of a leaf's cells, by the record each is in.
struct EncodedLeaf {
    /// The state of every record of the leaf's branch.
    states: Vec<usize>,
    /// The record of each cell the content covers.
    covered: Vec<u32>,
    content: Content,
    /// The batch's own labels, while training a field with a vocabulary.
    labels: Option<Seen>,
}

impl BatchEncoder {
    /// An encoder for a model that starts from what `profile` measured: a table that fields share has a row for each
    /// label the profile read, field after field.
    pub fn new(schema: Arc<Schema>, profile: Arc<Profile>) -> Result<Self> {
        Self::on(schema, profile, SharedLabels::new())
    }

    /// The same for a model whose shared tables hold these labels already. The labels they lack follow.
    pub(crate) fn on(schema: Arc<Schema>, profile: Arc<Profile>, shared: SharedLabels) -> Result<Self> {
        profile.check(&schema)?;
        let types = bind(&schema)?;
        let mut lexicons: BTreeMap<String, Arc<Lexicon>> =
            shared.into_iter().map(|(table, labels)| (table, Arc::new(Lexicon::new(labels)))).collect();
        let mut codecs: Vec<Arc<dyn AnyField>> = Vec::with_capacity(types.len());
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (leaf, node) in schema.leaves.iter().enumerate() {
            let codec = types[leaf].bind(&node.options, &profile.fields[leaf].learned, schema.declared.width);
            let codec = codec.with_context(|| format!("field '{}' could not be set up", node.address))?;
            let wrong = || format!("{} '{}' asks for a layer it cannot have", node.kind, node.address);
            check_room(&*codec).with_context(wrong)?;
            if node.input {
                if let (Some(table), Some(vocabulary)) = (codec.layers().lexicon(), codec.vocabulary()) {
                    vocabulary.join(lexicons.entry(table.to_string()).or_default());
                }
                // Fields of one type run as one batch when their layers have the same shapes and they compute alike.
                let alike = |group: &&mut Vec<usize>| {
                    let first: &dyn AnyField = &*codecs[group[0]];
                    first.layers().shapes() == codec.layers().shapes() && first.alike(&*codec)
                };
                match groups.iter_mut().find(alike) {
                    Some(group) => group.push(leaf),
                    None => groups.push(vec![leaf]),
                }
            }
            codecs.push(codec);
        }
        let mut input_index = vec![(0, 0); schema.leaves.len()];
        let inputs = (0..schema.leaves.len()).filter(|&leaf| schema.leaves[leaf].input);
        inputs.enumerate().for_each(|(at, leaf)| input_index[leaf].0 = at);
        for branch in 0..schema.branches.len() {
            schema.inputs(branch).enumerate().for_each(|(at, leaf)| input_index[leaf].1 = at);
        }
        let capacity = (0..schema.branches.len())
            .map(|branch| schema.capacity(branch).unwrap_or(profile.lists[branch].tokens.max(1)));
        Ok(Self { capacity: capacity.collect(), schema, profile, types, codecs, groups, input_index, lexicons })
    }

    /// The labels of each table that fields share, in the order of its rows: what a model saves beside its profile.
    pub(crate) fn shared(&self) -> SharedLabels {
        self.lexicons.iter().map(|(table, lexicon)| (table.clone(), lexicon.labels())).collect()
    }

    /// The labels of the shared table called `name`, if it grows with them.
    pub fn lexicon(&self, name: &str) -> Option<&Lexicon> {
        self.lexicons.get(name).map(|lexicon| &**lexicon)
    }

    /// Input leaves of one branch.
    pub fn fields(&self, branch: usize) -> usize {
        self.schema.inputs(branch).count()
    }

    /// The same encoder with every input field in a batch of its own, which the conformance suite holds
    /// the batches fields share against.
    pub fn alone(&self) -> BatchEncoder {
        let mut groups: Vec<Vec<usize>> = self.groups.iter().flatten().map(|&leaf| vec![leaf]).collect();
        groups.sort_unstable();
        BatchEncoder { groups, ..self.clone() }
    }

    /// Encode a frame for prediction. Bad values are reported and read as [`state::OTHER`].
    pub fn inputs_of(&self, frame: &Frame) -> Result<(Batch, Vec<Fault>)> {
        let routes = mask::routes(&self.schema, frame, &DrawKey::predict())?;
        let mut encoding = Encoding { frame, salt: 0, noise: None, faults: frame.faults.clone() };
        let mut batch = self.encode(&mut encoding, &routes, &|leaf| self.schema.leaves[leaf].decoded)?;
        let decoded = routes.into_iter().zip(&self.schema.leaves);
        batch.inferred = decoded.map(|(route, leaf)| leaf.decoded.then(|| Arc::new(route.inferred))).collect();
        encoding.faults.sort_by_key(|fault| fault.row);
        Ok((batch, encoding.faults))
    }

    /// Encode a frame with its targets, hiding and choosing records as `key` draws them. A bad value is an error. While
    /// training, types augment what they read, and fields with a vocabulary number the batch's own labels, which
    /// [`admit`](BatchEncoder::admit) must turn into the vocabulary's before the batch runs.
    pub fn examples(&self, frame: &Frame, key: &DrawKey) -> Result<Batch> {
        let train = key.split == Split::Train;
        let salt = if train { key.rng("salt").next_u64() } else { 0 };
        let noise = train.then(|| key.rng("noise"));
        let mut encoding = Encoding { frame, salt, noise, faults: frame.faults.clone() };
        let routes = mask::routes(&self.schema, frame, key)?;
        let mut batch = self.encode(&mut encoding, &routes, &|leaf| routes[leaf].trainable.contains(&true))?;
        for leaf in self.schema.targets() {
            let (truth, labels) = self.truth(&mut encoding, leaf, &routes[leaf])?;
            if let Some(seen) = labels {
                batch.pending.push(Pending { leaf, seen, destination: Destination::Truth(batch.truths.len()) });
            }
            batch.truths.push(truth);
        }
        encoding.faults.sort_by_key(|fault| fault.row);
        raise(&encoding.faults)?;
        let windows = |branch: usize| {
            let (node, layout) = (&self.schema.branches[branch], &batch.layouts[branch]);
            Crops::draw(node.policy.contrast()?, &node.address, key, &layout.lists, &layout.positions)
        };
        batch.crops = self.schema.contrasts().map(windows).collect();
        Ok(batch)
    }

    /// The inputs of a frame, and how each target the batch asks for, one that is `wanted`, reads them.
    fn encode(&self, encoding: &mut Encoding, routes: &[Route], wanted: &dyn Fn(usize) -> bool) -> Result<Batch> {
        let (schema, frame) = (&*self.schema, encoding.frame);
        let count = |(branch, level): (usize, &Level)| level.len() * self.fields(branch);
        let cells = Bounds::from_lengths(frame.levels.iter().enumerate().map(count));
        let mut batch = Batch { rows: frame.rows, states: vec![0; cells.total()], cells, ..Batch::default() };
        // Whether each input cell has a token.
        let mut present = vec![true; batch.cells.total()];
        for (group, leaves) in self.groups.iter().enumerate() {
            let (mut at, mut ends, mut contents) = (Vec::new(), vec![0], Vec::new());
            for &leaf in leaves {
                let (route, branch, codec) = (&routes[leaf], schema.leaves[leaf].branch, &self.codecs[leaf]);
                let encoded = self.read(encoding, leaf, &route.visible, |column, noise| codec.encode(column, noise))?;
                self.refuse_nulls(encoding, leaf, &encoded.states);
                let ((input, field), fields) = (self.input_index[leaf], self.fields(branch));
                let first = batch.cells.run(branch).start;
                let cell = |record: usize| first + record * fields + field;
                for (record, &state) in encoded.states.iter().enumerate() {
                    let state = if route.visible[record] { state } else { state::MASKED };
                    batch.states[cell(record)] = (input * state::COUNT + state) as i64;
                    present[cell(record)] = route.present[record];
                }
                at.extend(encoded.covered.iter().map(|&record| cell(record as usize) as i64));
                ends.push(at.len() as u32);
                match encoded.labels {
                    None => contents.push(encoded.content),
                    Some(seen) => {
                        let destination = Destination::Input { group, content: encoded.content };
                        batch.pending.push(Pending { leaf, seen, destination });
                    }
                }
            }
            let content = self.join(group, contents)?;
            batch.groups.push(FieldGroup { bounds: ends.into(), at: Arc::new(at), content });
        }
        self.lay_out(frame, &mut batch, &present, wanted);
        Ok(batch)
    }

    /// Say where every token of a batch lies, and how each target that is `wanted` reads its row. `present` says which
    /// input cells have a token.
    fn lay_out(&self, frame: &Frame, batch: &mut Batch, present: &[bool], wanted: &dyn Fn(usize) -> bool) {
        let schema = &*self.schema;
        let present = |branch: usize| present[batch.cells.run(branch)].to_vec();
        batch.layouts = Layout::all(schema, frame, &self.capacity, &present);
        for branch in 0..schema.branches.len() {
            if !schema.targets().any(|leaf| schema.leaves[leaf].branch == branch && wanted(leaf)) {
                continue;
            }
            match schema.branches[branch].rowwise {
                true => batch.readouts.push(Readout::new(branch, &batch.layouts[branch])),
                false => batch.reads.push(RowReads::new(schema, frame, &batch.layouts, branch, wanted)),
            }
        }
    }

    /// How much the loss weighs each state of a target.
    pub(crate) fn state_weights(&self, leaf: usize) -> Vec<f32> {
        balance(&self.profile.fields[leaf].states.truths()).into_iter().map(|weight| weight as f32).collect()
    }

    /// The truth of a target at the records `route` asks about, and while training, its labels.
    fn truth(&self, encoding: &mut Encoding, leaf: usize, route: &Route) -> Result<(TargetTruth, Option<Seen>)> {
        let asked: Vec<usize> = (0..route.trainable.len()).filter(|&record| route.trainable[record]).collect();
        if asked.is_empty() {
            // No record of this batch asks for it, so its column need not be there.
            return Ok((TargetTruth { asked: Some(Arc::default()), ..TargetTruth::default() }, None));
        }
        let head = self.codecs[leaf].head().context("a target has no head")?;
        let encoded = self.read(encoding, leaf, &route.trainable, |column, _| head.truth(column))?;
        if !self.schema.leaves[leaf].input {
            // An input's nulls are found where it is read as one.
            self.refuse_nulls(encoding, leaf, &encoded.states);
        }
        // Where each record is among those asked about.
        let mut position = vec![0; route.trainable.len()];
        (0..).zip(&asked).for_each(|(at, &record)| position[record] = at);
        let records: Vec<i64> = encoded.covered.iter().map(|&record| position[record as usize]).collect();
        let truth = TargetTruth {
            states: asked.iter().map(|&record| encoded.states[record] as i64).collect(),
            count: records.len(),
            records: gather(records, asked.len()),
            asked: gather(asked.iter().map(|&record| record as i64).collect(), route.trainable.len()),
            content: encoded.content,
            balance: self.state_weights(leaf),
        };
        Ok((truth, encoded.labels))
    }

    /// Have a type read a leaf's cells, as its input or as its truth, and keep what it makes of those in `kept` records.
    /// It reads the others too, so that a vocabulary counts every label of the batch, whatever a task hides or leaves out.
    fn read(
        &self,
        encoding: &mut Encoding,
        leaf: usize,
        kept: &[bool],
        read: impl FnOnce(&Column, Option<&mut dyn RngCore>) -> Result<Encoded>,
    ) -> Result<EncodedLeaf> {
        let node = &self.schema.leaves[leaf];
        let (address, frame) = (&node.address, encoding.frame);
        let cells: &LeafCells =
            frame.leaves[leaf].as_ref().with_context(|| format!("target '{address}' has no column to train on"))?;
        let (salt, learn) = (encoding.salt, encoding.noise.is_some());
        let column = Column { address, sources: &cells.sources, salt, learn };
        let noise = encoding.noise.as_mut().map(|noise| noise as &mut dyn RngCore);
        let encoded = read(&column, noise).with_context(|| format!("could not encode '{address}'"))?;

        let record = |&cell: &u32| cells.records[cell as usize];
        let mut states = vec![state::NULL; frame.levels[node.branch].len()];
        cells.records.iter().for_each(|&record| states[record as usize] = state::VALUED);
        encoded.others.iter().map(record).for_each(|record| states[record as usize] = state::OTHER);
        encoded.nulls.iter().map(record).for_each(|record| states[record as usize] = state::NULL);
        for (cell, why) in encoded.faults.iter().filter(|(cell, _)| kept[record(cell) as usize]) {
            let row = frame.row(&self.schema, node.branch, record(cell) as usize);
            encoding.faults.push(Fault { row, message: format!("{} '{address}' {why} (row {row})", node.kind) });
        }
        let covered: Vec<u32> = match &encoded.cells {
            Some(cells) => cells.iter().map(record).collect(),
            None => cells.records.clone(),
        };
        encoded.content.check(covered.len()).with_context(|| format!("type of '{address}' encoded the wrong size"))?;
        let flags: Vec<bool> = covered.iter().map(|&record| kept[record as usize]).collect();
        let covered = covered.into_iter().filter(|&record| kept[record as usize]).collect();
        Ok(EncodedLeaf { states, covered, content: encoded.content.filter(&flags), labels: encoded.labels })
    }

    /// A fault for each null of a leaf that takes none: records without a value, and values that read as null, such as
    /// blank text.
    fn refuse_nulls(&self, encoding: &mut Encoding, leaf: usize, states: &[usize]) {
        let (node, frame) = (&self.schema.leaves[leaf], encoding.frame);
        if node.nullable {
            return;
        }
        let mut null: Vec<bool> = states.iter().map(|&state| state == state::NULL).collect();
        let absent = frame.leaves[leaf].iter().flat_map(|cells| &cells.absent);
        absent.for_each(|&record| null[record as usize] = false);
        // A prediction is asked for what it does not have.
        let forecast = self.schema.branches[node.branch].policy.forecast();
        let predicted = frame.predicting && forecast.is_some_and(|task| task.targets.contains(&node.name));
        for record in (0..null.len()).filter(|&record| null[record]) {
            if predicted && frame.levels[node.branch].is_forecast(record) {
                continue;
            }
            let row = frame.row(&self.schema, node.branch, record);
            let message =
                format!("request '{}' has nullable=False but input contains a null value (row {row})", node.address);
            encoding.faults.push(Fault { row, message });
        }
    }

    /// Admit the labels that the training batches of a step hold, and number them. Steps must come here in the order
    /// they train, since labels are numbered in the order first admitted. Returns whether a vocabulary made room, so
    /// that the tables of its field must grow before the batches run.
    pub fn admit(&self, batches: &mut [Batch]) -> Result<bool> {
        let rooms = || self.codecs.iter().map(|codec| leaftypes::rooms(&**codec)).collect::<Vec<_>>();
        let before = rooms();
        let pending: Vec<_> = batches.iter_mut().map(|batch| std::mem::take(&mut batch.pending)).collect();
        let admitted = pending.into_iter().map(|pending| self.places(pending)).collect::<Result<Vec<_>>>()?;
        // Once all are admitted, as a field that makes room moves the rows of those after it in the same table.
        batches.iter_mut().zip(admitted).try_for_each(|(batch, admitted)| self.number(batch, admitted))?;
        Ok(rooms() != before)
    }

    /// The place of each pending label of a batch in its field's vocabulary, which admits those it lacks.
    fn places(&self, pending: Vec<Pending>) -> Result<Vec<(Pending, Vec<i64>)>> {
        let mut admitted = HashSet::new();
        let place = |pending: Pending| {
            let vocabulary = self.vocabulary(pending.leaf)?;
            // A field that is both read and predicted brings the same labels twice, which count once.
            let first = admitted.insert(pending.leaf);
            let places = if first { vocabulary.admit(&pending.seen) } else { vocabulary.find(&pending.seen) };
            Ok((pending, places))
        };
        pending.into_iter().map(place).collect()
    }

    /// The vocabulary of a field that has one.
    pub fn vocabulary(&self, leaf: usize) -> Result<&Vocabulary> {
        self.codecs[leaf]
            .vocabulary()
            .with_context(|| format!("'{}' has no vocabulary", self.schema.leaves[leaf].address))
    }

    /// Number the contents of a batch by the places its labels were given.
    fn number(&self, batch: &mut Batch, admitted: Vec<(Pending, Vec<i64>)>) -> Result<()> {
        let mut inputs: Vec<Vec<Content>> = vec![Vec::new(); self.groups.len()];
        for (Pending { leaf, destination, .. }, places) in admitted {
            let wrong = || format!("could not number the labels of '{}'", self.schema.leaves[leaf].address);
            match destination {
                Destination::Input { group, mut content } => {
                    content.renumber(&self.vocabulary(leaf)?.rows(&places)).with_context(wrong)?;
                    inputs[group].push(content);
                }
                Destination::Truth(at) => batch.truths[at].content.renumber(&places).with_context(wrong)?,
            }
        }
        for (group, contents) in inputs.into_iter().enumerate().filter(|(_, contents)| !contents.is_empty()) {
            ensure!(contents.len() == self.groups[group].len(), "a group of fields was only partly encoded");
            batch.groups[group].content = self.join(group, contents)?;
        }
        Ok(())
    }

    /// The contents of a group's fields as one, in which the rows of each table a field brings follow those of the
    /// fields before it.
    fn join(&self, group: usize, contents: Vec<Content>) -> Result<Content> {
        let sized = |&leaf: &usize| self.codecs[leaf].layers().sized(leaftypes::rooms(&*self.codecs[leaf]));
        let starts = starts(&self.groups[group].iter().map(sized).collect::<Vec<_>>());
        let mut joined = Content::default();
        for (field, content) in contents.into_iter().enumerate() {
            let start = |name: &str| starts.iter().find(|(own, _)| own == name).map_or(0, |(_, rows)| rows[field]);
            let address = &self.schema.leaves[self.groups[group][field]].address;
            joined.append(content, start).with_context(|| format!("could not batch '{address}'"))?;
        }
        Ok(joined)
    }

    /// Fields whose labels training saw fewer than [`ENOUGH`](crate::leaftypes::helpers::vocabulary::ENOUGH) times, by
    /// address in order, to warn of.
    pub fn sparse(&self) -> Vec<(String, Sparse)> {
        let fields = self.schema.leaves.iter().zip(&self.codecs);
        let mut found: Vec<_> =
            fields.filter_map(|(leaf, codec)| Some((leaf.address.clone(), codec.vocabulary()?.sparse()?))).collect();
        found.sort_by(|left, right| left.0.cmp(&right.0));
        found
    }

    /// The profile, with each vocabulary as it stands: what a model trained on this encoder saves.
    pub fn learned(&self) -> Profile {
        let mut profile = (*self.profile).clone();
        for (field, codec) in profile.fields.iter_mut().zip(&self.codecs) {
            if let Some(vocabulary) = codec.vocabulary() {
                field.learned = serde_json::json!(vocabulary.learned());
            }
        }
        profile
    }
}

/// Check that only a field with a vocabulary has layers that grow with it, and that what grows of
/// an input is a table: fields of a type share their linear layers in a batch, so those must be
/// alike, but tables of any size can share one.
fn check_room(codec: &dyn AnyField) -> Result<()> {
    let head = codec.head().map(|head| &head.outline().layers);
    let grows = codec.layers().growing().chain(head.into_iter().flat_map(Layers::growing)).next();
    if let (Some(layer), None) = (grows, codec.vocabulary()) {
        bail!(
            "layer '{}' has a row for every place a vocabulary has room for, but Field::vocabulary gives none",
            layer.name()
        );
    }
    if codec.layers().growing().filter(|layer| layer.shared()).count() > 1 {
        bail!("it shares two tables that grow with their labels, and a field's labels have rows in one alone");
    }
    if let Some(layer) = codec.layers().growing().find(|layer| matches!(layer, Layer::Linear { .. })) {
        bail!(
            "its linear layer '{}' grows with the vocabulary, but fields of a type share their linear layers in a \
             batch, which must be alike. Only a table of an input can grow",
            layer.name()
        );
    }
    Ok(())
}

/// Look up the data type of every leaf, and check its options and sources.
pub fn bind(schema: &Schema) -> Result<Vec<Arc<dyn AnyKind>>> {
    let find = |leaf: &crate::schema::Leaf| {
        let kind = leaftypes::find(&leaf.kind, &leaf.address)?;
        kind.check(&leaf.options).with_context(|| format!("{} '{}'", leaf.kind, leaf.address))?;
        kind.sources(&leaf.options, leaf.sources.len())
            .with_context(|| format!("{} '{}' cannot read its columns", leaf.kind, leaf.address))?;
        Ok(kind)
    };
    schema.leaves.iter().map(find).collect()
}

// Fields of these tests are Booleans, and Categories in the first.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::frame::tests::parse;
    use crate::data::load::SampleSize;
    use crate::data::profile::Profiler;
    use crate::schema::Node;
    use crate::schema::policy::{Reconstruct, Task};
    use crate::schema::tests::schema;
    use arrow::datatypes::{DataType as Arrow, Field as Column};

    fn encoder(fields: Vec<Node>, columns: Vec<Column>, rows: &str) -> (BatchEncoder, Frame) {
        let schema = Arc::new(schema(fields, 1).unwrap());
        let batch = parse(columns, rows);
        let frame = Frame::new(&schema, &batch, true).unwrap();
        let mut profiler = Profiler::new(schema.clone(), bind(&schema).unwrap()).unwrap();
        profiler.observe(&frame).unwrap();
        (BatchEncoder::new(schema, Arc::new(profiler.finish(batch.schema(), SampleSize::All).unwrap())).unwrap(), frame)
    }

    #[test]
    fn fields_of_one_type_share_a_group_across_branches() {
        use crate::tensors::Host;

        let number = |name: &str| Column::new(name, Arrow::Float64, true);
        let text = |name: &str| Column::new(name, Arrow::Utf8, true);
        let fields = vec![
            Node::leaf("a", "number"),
            Node::leaf("b", "category"),
            Node::branch("c", Some(4), vec![Node::leaf("d", "category"), Node::leaf("e", "number")]),
            Node::target("y", "boolean"),
        ];
        let list = crate::data::frame::tests::list("c", vec![text("d"), number("e")]);
        let columns = vec![number("a"), text("b"), list, Column::new("y", Arrow::Boolean, true)];
        let (encoder, frame) = encoder(
            fields,
            columns,
            r#"{"a": 1, "b": "x", "c": [{"d": "p", "e": 1}, {"d": null, "e": 2}], "y": true}
               {"a": null, "b": "z", "c": [{"d": "q", "e": 3}], "y": null}"#,
        );
        assert_eq!(encoder.groups, vec![vec![0, 3], vec![1, 2]]);
        // The profile admitted the labels, which have rows: two of b's, and two of d's after them. A training
        // batch numbers its own labels by those rows, and no vocabulary has to make room.
        let mut batch = encoder.examples(&frame, &DrawKey { split: Split::Train, ..DrawKey::validate(0, 0) }).unwrap();
        assert_eq!((batch.pending.len(), batch.groups[1].content.tensors.len()), (2, 0));
        assert!(!encoder.admit(std::slice::from_mut(&mut batch)).unwrap(), "the profile made room for every label");
        let Host::Rows(rows) = &batch.groups[1].content.tensors[0].1 else { panic!("labels are rows") };
        assert_eq!((&rows.rows, batch.pending.len()), (&vec![0, 1, 2, 3], 0));
        let truth = &batch.truths[0];
        assert_eq!((truth.states.clone(), truth.count), (vec![0, 1], 1));
        assert_eq!(truth.records.as_deref(), Some(&vec![0]));

        let (batch, faults) = encoder.inputs_of(&frame).unwrap();
        assert!(faults.is_empty());
        // Two rows of two root fields, then three records of two child fields.
        assert_eq!(batch.cells, vec![0, 4, 10].into());
        // States come in fives per input leaf: a, b, d, e.
        assert_eq!(batch.states, vec![0, 5, 1, 5, 10, 15, 11, 15, 10, 15]);
        let numbers = &batch.groups[0];
        assert_eq!((&numbers.bounds, numbers.at.to_vec()), (&vec![0, 1, 4].into(), vec![0, 5, 7, 9]));
        let labels = &batch.groups[1];
        assert_eq!((&labels.bounds, labels.at.to_vec()), (&vec![0, 2, 4].into(), vec![1, 3, 4, 8]));
        // The second field's labels come after the first one's two.
        let Host::Rows(rows) = &labels.content.tensors[0].1 else { panic!("labels are rows") };
        assert_eq!(rows.rows, [0, 1, 2, 3]);
    }

    #[test]
    fn a_batch_knows_where_it_holds_a_single_one_of_something() {
        let number = |name: &str| Column::new(name, Arrow::Float64, true);
        let single = |rows: [&str; 2]| {
            let fields = vec![Node::leaf("a", "number"), Node::branch("c", Some(4), vec![Node::leaf("d", "number")])];
            let columns = vec![number("a"), crate::data::frame::tests::list("c", vec![number("d")])];
            let (encoder, frame) = encoder(fields, columns, &rows.join("\n"));
            encoder.inputs_of(&frame).unwrap().0.single()
        };
        let full = r#"{"a": 1, "c": [{"d": 1}, {"d": 2}]}"#;
        assert!(!single([full, full]));
        assert!(single([full, ""]), "one row");
        assert!(single([full, r#"{"a": 1, "c": []}"#]), "one list that holds anything");
        let empty = r#"{"a": null, "c": [{"d": null}, {"d": null}]}"#;
        assert!(!single([empty, empty]), "nulls without a value");
        assert!(single([empty, r#"{"a": 1, "c": [{"d": null}, {"d": null}]}"#]), "one value");
    }

    #[test]
    fn a_field_that_takes_no_nulls_finds_a_fault_in_each() {
        let columns = || vec![Column::new("flag", Arrow::Boolean, true)];
        let mut field = Node::leaf("flag", "boolean");
        if let Node::Leaf { nullable, .. } = &mut field {
            *nullable = false;
        }
        let rows = "{\"flag\": true}\n{\"flag\": null}\n{\"flag\": null}";
        let (refusing, frame) = encoder(vec![field.clone()], columns(), rows);
        let (_, faults) = refusing.inputs_of(&frame).unwrap();
        assert_eq!(faults.iter().map(|fault| fault.row).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(faults[0].message, "request '/flag' has nullable=False but input contains a null value (row 1)");
        let (taking, frame) = encoder(vec![field], columns(), "{\"flag\": true}\n{\"flag\": false}");
        assert!(taking.inputs_of(&frame).unwrap().1.is_empty());
    }

    #[test]
    fn a_value_that_a_task_hides_is_no_mistake_and_its_label_counts_once() {
        let asking = |name: &str, kind: &str| {
            let mut field = Node::leaf(name, kind);
            if let Node::Leaf { policy, .. } = &mut field {
                policy.task =
                    vec![Task::Reconstruct(Reconstruct { query: Some("ask".into()), ..Reconstruct::default() })];
            }
            field
        };
        let fields = || vec![asking("flag", "boolean"), asking("kind", "category")];
        let columns = || {
            let kinds = [("flag", Arrow::Int64), ("kind", Arrow::Utf8), ("ask", Arrow::Boolean)];
            kinds.map(|(name, kind)| Column::new(name, kind, true)).to_vec()
        };
        // A flag of 7 is a mistake, which nobody reads where a prediction is asked for it.
        let rows = r#"{"flag": 1, "kind": "a", "ask": false}
                      {"flag": 7, "kind": "b", "ask": true}"#;
        let (encoder, frame) = encoder(fields(), columns(), rows);
        let (batch, faults) = encoder.inputs_of(&frame).unwrap();
        assert!(faults.is_empty(), "{faults:?}");
        let masked = state::MASKED as i64;
        assert_eq!(batch.states, [0, 5, masked, 5 + masked]);
        let covered: Vec<&[i64]> = batch.groups.iter().map(|group| &group.at[..]).collect();
        assert_eq!(covered, [&[0], &[1]]);
        // Where the task asks for it, it is one.
        let key = DrawKey { split: Split::Train, ..DrawKey::validate(0, 0) };
        assert!(encoder.examples(&frame, &key).unwrap_err().to_string().contains("boolean '/flag'"));

        // Read as an input and asked for as a target, a label is counted once, where it is hidden too.
        let (encoder, frame) = self::encoder(fields(), columns(), &rows.replace('7', "0"));
        let mut batch = encoder.examples(&frame, &key).unwrap();
        assert_eq!(batch.pending.len(), 2);
        encoder.admit(std::slice::from_mut(&mut batch)).unwrap();
        assert_eq!(encoder.learned().fields[1].learned["counts"], serde_json::json!([2, 2]));
        assert_eq!((batch.truths[1].states.len(), batch.truths[1].count), (1, 1));
    }

    #[test]
    fn faults_name_the_field_and_its_row() {
        let columns = vec![Column::new("flag", Arrow::Int64, true)];
        let (encoder, frame) = encoder(vec![Node::leaf("flag", "boolean")], columns, "{\"flag\": 1}\n{\"flag\": 7}");
        let (batch, faults) = encoder.inputs_of(&frame).unwrap();
        assert_eq!(batch.states, vec![0, 4]);
        assert_eq!(faults[0].row, 1);
        assert!(faults[0].message.contains("boolean '/flag'"), "{}", faults[0].message);
    }
}
