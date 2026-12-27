//! The network: branches read from the deepest up, then every target reads its whole row.

use anyhow::{Context, Result, ensure};
use burn::tensor::{Int, Tensor, activation};
use std::sync::Arc;

use crate::data::encode::{Batch, BatchEncoder, FieldGroup, TargetTruth};
use crate::data::layout::{Layout, Readout, RowReads, Siblings, query_count};
use crate::leaftypes;
use crate::nn::attention::AttentionPattern;
use crate::nn::cells::{Bundle, Cells, Contents};
use crate::nn::contrast;
use crate::nn::layer::{AttentionBlock, Cross, Linear, Norm};
use crate::nn::mixer::{self, Lists, Mix, Site};
use crate::nn::ops::{self, Turns};
use crate::nn::reduction::{self, Reading, Reduce};
use crate::nn::weights::{Builder, Id, Spec, WeightPart, Weights};
use crate::tensors::{Bounds, Crops, Init, Positions, state};

/// Everything the layers of a model are, apart from the values of their weights.
pub struct Network {
    pub encoder: Arc<BatchEncoder>,
    pub specs: Vec<Spec>,
    /// A vector for each state of each input leaf.
    states: Id<2>,
    /// Layers of each group of fields.
    bundles: Vec<Bundle>,
    branches: Vec<BranchEncoder>,
    targets: Vec<Target>,
}

/// How one branch reads its records.
struct BranchEncoder {
    /// Tells each record what its parent record says.
    condition: Option<Linear>,
    /// Relates the fields of one record to each other.
    cross: Option<Cross>,
    /// Pools the fields of one record into one token, in a branch with `fieldwise=False`.
    pool: Option<FieldPool>,
    mix: Option<Box<dyn Mix>>,
    reduce: Box<dyn Reduce>,
}

impl BranchEncoder {
    fn new(builder: &mut Builder, encoder: &BatchEncoder, branch: usize) -> Result<Self> {
        let (schema, width) = (&encoder.schema, encoder.schema.declared.width);
        let node = &schema.branches[branch];
        let site = Site::new(width, &node.shape, encoder.capacity[branch]);
        let slots = schema.crossed(branch);
        // Glorot's bound for a square matrix.
        let init = Init::Uniform((3.0 / width as f32).sqrt());
        let conditioned = node.parent.is_some_and(|parent| encoder.fields(parent) > 0);
        Ok(Self {
            condition: conditioned.then(|| Linear::with(builder, "condition", width, width, init, None)),
            // `Cross` relates the slots that bring a token, and a target alone brings none.
            cross: (slots.len() > 1).then(|| Cross::new(builder, "cross", width, &slots, site.dropout)),
            pool: node.rowwise.then(|| FieldPool::new(builder, "pool", &site)),
            mix: builder.within("mixer", |builder| mixer::build(&node.shape, &site, builder)),
            reduce: builder.within("reduction", |builder| reduction::build(&node.shape, &site, builder)),
        })
    }

    /// The tokens of some lists after they read each other.
    fn mixed(&self, weights: &Weights, tokens: Tensor<2>, lists: &Lists) -> Result<Tensor<2>> {
        match &self.mix {
            Some(mix) => mix.run(weights, tokens, lists),
            None => Ok(tokens),
        }
    }
}

/// Pools the fields of a record into one token: a learned query of each record reads the tokens of its fields.
struct FieldPool {
    queries: Id<2>,
    block: AttentionBlock,
    norm: Norm,
}

/// How one target is read from its row.
struct Target {
    leaf: usize,
    /// `None` in a branch with one token for each record: the target is read from its record's, and so sees no more of
    /// the list than that token does.
    reader: Option<RowReader>,
    state: Linear,
    bundle: Bundle,
}

impl Target {
    fn new(builder: &mut Builder, encoder: &BatchEncoder, leaf: usize) -> Result<Self> {
        let (schema, field) = (&encoder.schema, &encoder.schema.leaves[leaf]);
        let codec = &*encoder.codecs[leaf];
        let head = codec.head().context("a target has no head")?.outline();
        let (reader, state) = builder.within(&format!("{}.decode", field.address), |builder| {
            let reader = !schema.branches[field.branch].rowwise;
            let reader = reader.then(|| RowReader::new(builder, encoder, leaf));
            (reader, Linear::new(builder, "state", schema.declared.width, state::COUNT))
        });
        let layers = head.layers.sized(leaftypes::rooms(codec));
        let bundle = Bundle::new(builder, &[(format!("{}.head", field.address), layers)])?;
        Ok(Self { leaf, reader, state, bundle })
    }
}

/// How a target asks its row.
struct RowReader {
    queries: Id<2>,
    /// Turns what stands beside the target into part of its query.
    beside: Option<(Norm, Linear, Linear)>,
    block: AttentionBlock,
    norm: Norm,
}

/// What the network says about one target at every record of its branch.
pub struct TargetAnswer {
    /// How many records there are. Where there are none, the tensors hold a row that answers for nothing.
    pub records: usize,
    /// Scores of the states, `[records, 5]`.
    pub states: Tensor<2>,
    pub answer: Tensor<2>,
}

/// The loss of a batch: as one tracked number, and as what each objective adds to it.
pub struct Loss {
    pub total: Tensor<1>,
    /// In the order of [`Schema::objectives`](crate::schema::Schema::objectives), `None` where the batch asks nothing
    /// of one.
    pub each: Vec<Option<Scored>>,
}

/// What a batch scores one objective.
pub struct Scored {
    /// Its losses by the keys they are logged under, whose sum it adds to the loss of its batch: that of a target's
    /// states and that of its contents, if any record asked about has one, or the single one of a contrast.
    pub losses: Vec<(&'static str, Tensor<1>)>,
    /// What there is to measure beyond them, when [`Network::measure`] scored the batch.
    pub marks: Option<Marks>,
}

impl Scored {
    /// What it adds to the loss of its batch: its losses together.
    pub fn total(&self) -> Tensor<1> {
        let losses = self.losses.iter().map(|(_, loss)| loss.clone());
        losses.reduce(|sum, loss| sum + loss).expect("an objective that is scored has a loss")
    }
}

/// What a batch of held-out data says of one target beyond its losses.
pub struct Marks {
    /// The share of the records asked about whose state is the likeliest one.
    pub accuracy: Tensor<1>,
    /// Records asked about, those of them that hold a value, and those of these that are scored.
    pub asked: usize,
    pub valued: usize,
    pub cells: usize,
    /// What the target's head tallied of the cells scored: see [`Head::tally`](leaftypes::Head::tally).
    pub tally: Option<Tensor<1>>,
}

impl Network {
    pub fn new(encoder: Arc<BatchEncoder>) -> Result<Self> {
        let (schema, width) = (encoder.schema.clone(), encoder.schema.declared.width);
        let mut builder = Builder::default();
        let mut inputs: Vec<usize> = (0..schema.branches.len()).flat_map(|branch| schema.inputs(branch)).collect();
        inputs.sort_by_key(|&leaf| encoder.input_index[leaf].0);
        let states = inputs.iter().map(|&leaf| WeightPart {
            name: format!("{}.state", schema.leaves[leaf].address),
            shape: vec![state::COUNT, width],
            init: Init::Normal(1.0),
        });
        let states = builder.stack(states.collect(), [inputs.len() * state::COUNT, width], false);
        let mut bundles = Vec::with_capacity(encoder.groups.len());
        for group in &encoder.groups {
            let field = |&leaf: &usize| {
                let codec = &*encoder.codecs[leaf];
                (format!("{}.embed", schema.leaves[leaf].address), codec.layers().sized(leaftypes::rooms(codec)))
            };
            bundles.push(Bundle::new(&mut builder, &group.iter().map(field).collect::<Vec<_>>())?);
        }
        let mut branches = Vec::with_capacity(schema.branches.len());
        for (branch, node) in schema.branches.iter().enumerate() {
            let read = builder.within(&node.address, |builder| BranchEncoder::new(builder, &encoder, branch));
            branches.push(read.with_context(|| format!("branch '{}' could not be built", node.address))?);
        }
        let targets = schema.targets().map(|leaf| Target::new(&mut builder, &encoder, leaf));
        let targets = targets.collect::<Result<_>>()?;
        Ok(Self { specs: builder.specs, encoder, states, bundles, branches, targets })
    }

    /// Predict every target predictions write, in schema order.
    pub fn predict(&self, weights: &Weights, batch: Batch) -> Result<Vec<TargetAnswer>> {
        Ok(self.infer(weights, batch)?.0)
    }

    /// Predict every target predictions write, in schema order, and give the summary of every row
    /// if the model is asked to embed its rows.
    pub fn infer(&self, weights: &Weights, batch: Batch) -> Result<(Vec<TargetAnswer>, Option<Tensor<2>>)> {
        let schema = &self.encoder.schema;
        let RowsRead { targets: pooled, root, .. } = self.rows(weights, batch, &|leaf| schema.leaves[leaf].decoded)?;
        let targets = self.targets.iter().filter(|target| schema.leaves[target.leaf].decoded);
        let answers = targets.zip(pooled).map(|(target, (_, pooled))| {
            // A row of zeros stands in where the batch has no record of the target: see [`ops`].
            let [records, width] = pooled.dims();
            let pooled = if records == 0 { ops::zeros(1, width, &weights.device) } else { pooled };
            let bounds = Bounds::one(pooled.dims()[0]);
            let cells = Cells { weights, bundle: &target.bundle, bounds: &bounds, contents: &Contents::default() };
            let head = self.encoder.codecs[target.leaf].head().context("a target has no head")?;
            Ok(TargetAnswer {
                records,
                states: target.state.run(weights, pooled.clone()),
                answer: head.decode(&cells, pooled)?,
            })
        });
        let embedded = schema.branches[0].policy.embed;
        Ok((answers.collect::<Result<_>>()?, root.filter(|_| embedded)))
    }

    /// Score a batch that came with its truths, as training wants it scored.
    pub fn loss(&self, weights: &Weights, batch: Batch) -> Result<Loss> {
        self.score(weights, batch, false)
    }

    /// Score a batch that came with its truths, with what a pass over held-out data measures.
    pub fn measure(&self, weights: &Weights, batch: Batch) -> Result<Loss> {
        self.score(weights, batch, true)
    }

    fn score(&self, weights: &Weights, mut batch: Batch, measured: bool) -> Result<Loss> {
        let truths = std::mem::take(&mut batch.truths);
        // What no record of the batch asks for is not decoded, so that a task that draws a few fields a batch
        // costs those few.
        let asked = self.targets.iter().zip(&truths).filter(|(_, truth)| !truth.states.is_empty());
        let asked: Vec<usize> = asked.map(|(target, _)| target.leaf).collect();
        let rows = self.rows(weights, batch, &|leaf| asked.contains(&leaf))?;
        let mut pooled = rows.targets.into_iter();
        let mut each = Vec::with_capacity(truths.len() + rows.contrasts.len());
        for (target, truth) in self.targets.iter().zip(truths) {
            each.push(if truth.states.is_empty() {
                None
            } else {
                let (_, pooled) = pooled.next().context("a target the batch asks for was not read")?;
                Some(self.score_target(weights, target, truth, pooled, measured)?)
            });
        }
        let contrast = |loss| Scored { losses: vec![("loss", loss)], marks: None };
        each.extend(rows.contrasts.into_iter().map(|loss| loss.map(contrast)));
        let zero = Tensor::<1>::zeros([1], &weights.device);
        let total = each.iter().flatten().fold(zero, |total, scored| total + scored.total());
        Ok(Loss { total, each })
    }

    /// Score one target, given a vector for each record of its branch: whether each record asked about holds a value,
    /// and what the values are.
    fn score_target(
        &self,
        weights: &Weights,
        target: &Target,
        truth: TargetTruth,
        pooled: Tensor<2>,
        measured: bool,
    ) -> Result<Scored> {
        let pooled = chosen(pooled, truth.asked.as_ref());
        let shares: Vec<f32> = truth.states.iter().map(|&state| truth.balance[state as usize]).collect();
        let sum: f32 = shares.iter().sum();
        let asked = truth.states.len();
        let valued = truth.states.iter().filter(|&&state| state == state::VALUED as i64).count();
        let states: Tensor<2, Int> = ops::index(truth.states, &weights.device).unsqueeze_dim(1);
        let logs = activation::log_softmax(target.state.run(weights, pooled.clone()), 1);
        let mut marks = measured.then(|| {
            // The likeliest state, by chances without the loss's weights: see `balance`.
            let lean = truth.balance.iter().map(|weight| weight.ln()).collect();
            let named = (logs.clone() - ops::floats(lean, state::COUNT, &weights.device)).argmax(1);
            let accuracy = named.clone().equal(states.clone().cast(named.dtype())).float().mean();
            Marks { accuracy, asked, valued, cells: truth.count, tally: None }
        });
        let state = -(logs.gather(1, states) * ops::floats(shares, 1, &weights.device)).sum() / sum;
        if truth.count == 0 {
            return Ok(Scored { losses: vec![("loss.state", state)], marks });
        }
        let contents = Contents::new(truth.content, &weights.device);
        let bounds = Bounds::one(truth.count);
        let cells = Cells { weights, bundle: &target.bundle, bounds: &bounds, contents: &contents };
        let head = self.encoder.codecs[target.leaf].head().context("a target has no head")?;
        let answer = head.decode(&cells, chosen(pooled, truth.records.as_ref()))?;
        let scored = || format!("could not score '{}'", self.encoder.schema.leaves[target.leaf].address);
        let content = head.loss(&cells, answer.clone()).with_context(scored)?;
        if let Some(marks) = &mut marks {
            marks.tally = head.tally(&cells, answer).with_context(scored)?;
        }
        Ok(Scored { losses: vec![("loss.state", state), ("loss.content", content)], marks })
    }

    /// Read every row, and pool it into one vector per record for each target that is `wanted`.
    fn rows(&self, weights: &Weights, batch: Batch, wanted: &dyn Fn(usize) -> bool) -> Result<RowsRead> {
        let Batch { states, cells, groups, layouts, reads, readouts, crops, .. } = batch;
        let inputs = self.embed(weights, states, groups)?;
        let branches = (0..self.branches.len()).map(|_| None).collect();
        let mut pass = Pass { network: self, weights, inputs, cells, branches };
        let contrasting: Vec<usize> = self.encoder.schema.contrasts().collect();
        // A branch comes before its children, whose summaries it reads.
        for branch in (0..self.branches.len()).rev() {
            let crops = contrasting.iter().zip(&crops).find(|(contrasts, _)| **contrasts == branch);
            pass.branches[branch] = pass.read(branch, &layouts, crops.and_then(|(_, crops)| crops.as_ref()))?;
        }
        let targets = |branch: usize| -> Vec<&Target> {
            let own = self.targets.iter().filter(|target| self.encoder.schema.leaves[target.leaf].branch == branch);
            own.filter(|target| wanted(target.leaf)).collect()
        };
        let mut pooled = Vec::with_capacity(self.targets.len());
        for Readout { branch, take } in &readouts {
            let tokens = pass.record_tokens(*branch, take);
            pooled.extend(targets(*branch).into_iter().map(|target| (target.leaf, tokens.clone())));
        }
        for reads in &reads {
            pooled.extend(pass.ask(reads, targets(reads.branch))?);
        }
        pooled.sort_by_key(|(leaf, _)| *leaf);
        let loss = |branch: &usize| pass.branches[*branch].as_mut().and_then(|read| read.contrast.take());
        let contrasts = contrasting.iter().take(crops.len()).map(loss).collect();
        let root = pass.branches[0].take().map(|read| read.summary);
        Ok(RowsRead { targets: pooled, root, contrasts })
    }

    /// One vector for each input cell of a batch, branch after branch: what its type makes of its value, and the vector
    /// of its state.
    fn embed(&self, weights: &Weights, states: Vec<i64>, groups: Vec<FieldGroup>) -> Result<Tensor<2>> {
        let (mut ats, mut contents) = (Vec::new(), Vec::new());
        for ((group, bundle), leaves) in groups.into_iter().zip(&self.bundles).zip(&self.encoder.groups) {
            if group.at.is_empty() {
                continue;
            }
            let held = Contents::new(group.content, &weights.device);
            let cells = Cells { weights, bundle, bounds: &group.bounds, contents: &held };
            let leaf = &self.encoder.schema.leaves[leaves[0]];
            let content = self.encoder.codecs[leaves[0]].embed(&cells);
            let content =
                content.with_context(|| format!("{} '{}' could not embed its cells", leaf.kind, leaf.address))?;
            let (got, want) = (content.dims(), [group.at.len(), self.encoder.schema.declared.width]);
            ensure!(
                got == want,
                "type '{}' embedded its cells as {got:?}, but the model needs {want:?}. Return one vector of the model's width per cell",
                leaf.kind
            );
            ats.push(group.at);
            contents.push(content);
        }
        let cells = ops::take(weights.get(self.states), &states);
        if contents.is_empty() {
            return Ok(cells);
        }
        let ats: Vec<i64> = ats.iter().flat_map(|at| at.iter().copied()).collect();
        Ok(cells + ops::scatter(Tensor::cat(contents, 0), &ats, states.len()))
    }
}

/// A batch on its way through the network.
struct Pass<'a> {
    network: &'a Network,
    weights: &'a Weights,
    /// One vector for each input cell, branch after branch.
    inputs: Tensor<2>,
    /// Which of them are each branch's.
    cells: Bounds,
    /// What was read of each branch by now. `None` too where the batch has no token of it.
    branches: Vec<Option<BranchRead>>,
}

/// What was read of the rows of a batch.
struct RowsRead {
    /// One vector per record for each target wanted, with its leaf, in order.
    targets: Vec<(usize, Tensor<2>)>,
    /// The summaries of the root, if it has any.
    root: Option<Tensor<2>>,
    /// The loss of each of [`Batch::crops`].
    contrasts: Vec<Option<Tensor<1>>>,
}

/// What was read of one branch.
struct BranchRead {
    /// Every token after mixing.
    mixed: Tensor<2>,
    /// Summary tokens of every list that holds tokens.
    summary: Tensor<2>,
    /// The loss of its windows, if it cut some.
    contrast: Option<Tensor<1>>,
}

/// The mean of what stands beside each target, and which records have anything there when some do not.
type Beside = (Tensor<2>, Option<Vec<f32>>);

/// The rows of `x` at `take`, or all of them.
fn chosen(x: Tensor<2>, take: Option<&Arc<Vec<i64>>>) -> Tensor<2> {
    match take {
        Some(take) => ops::take(x, take),
        None => x,
    }
}

impl Pass<'_> {
    /// This many vectors of zeros.
    fn zeros(&self, rows: usize) -> Tensor<2> {
        ops::zeros(rows, self.inputs.dims()[1], &self.weights.device)
    }

    /// The input cells of a branch.
    fn cells(&self, branch: usize) -> Tensor<2> {
        let (cells, width) = (self.cells.run(branch), self.inputs.dims()[1]);
        if cells.is_empty() { self.zeros(0) } else { self.inputs.clone().slice([cells, 0..width]) }
    }

    /// The input cells of a branch, then the summary tokens of each child.
    fn cells_and_summaries(&self, branch: usize) -> Tensor<2> {
        let children = self.network.encoder.schema.branches[branch].children.iter();
        let summaries = children.filter_map(|&(child, _)| Some(self.branches[child].as_ref()?.summary.clone()));
        let summaries: Vec<_> = summaries.collect();
        if summaries.is_empty() {
            return self.cells(branch);
        }
        let inputs = Some(self.cells(branch)).filter(|cells| cells.dims()[0] > 0);
        Tensor::cat(inputs.into_iter().chain(summaries).collect(), 0)
    }

    /// Read every list of one branch, if the batch holds any, and tell the records of its windows apart, if it cut
    /// some.
    fn read(&self, branch: usize, layouts: &[Layout], crops: Option<&Crops>) -> Result<Option<BranchRead>> {
        let Pass { network, weights, .. } = *self;
        let (layout, encoder) = (&layouts[branch], &network.branches[branch]);
        if layout.tokens == 0 {
            return Ok(None);
        }
        let mut tokens = chosen(self.cells_and_summaries(branch), layout.take.as_ref());
        let parent = network.encoder.schema.branches[branch].parent;
        // What the parent record says: the mean of its fields that have a token.
        let parent_context = encoder.condition.as_ref().zip(parent).map(|(linear, parent)| {
            let (above, fields) = (self.cells(parent), network.encoder.fields(parent));
            let mean = match &layouts[parent].cells {
                Some((present, bounds)) => ops::mean_lists(ops::take(above, present), bounds),
                None => {
                    let records = above.dims()[0] / fields;
                    ops::mean_lists(above, &Bounds::even(records, fields))
                }
            };
            linear.run(weights, mean)
        });
        if let Some(context) = &parent_context {
            let parents = layout.fields.as_ref().map_or(&layout.token_parents, |fields| &fields.token_parents);
            tokens = tokens + ops::take(context.clone(), parents);
        }
        if let Some(cross) = &encoder.cross {
            let grid = layout.cross.as_ref().context("a crossed branch was laid out without its grid")?;
            tokens = cross.run(weights, tokens, grid);
        }
        if let Some(pool) = &encoder.pool {
            let fields = layout.fields.as_ref().context("a branch of records was laid out without its fields")?;
            tokens = pool.run(weights, tokens, &layout.records, &fields.records);
        }
        let contrast = crops.map(|crops| {
            let kept = ops::floats(crops.kept.clone(), 1, &weights.device);
            let cut = ops::take(tokens.clone(), &crops.take) * kept;
            let windows = layout.windows(crops, network.encoder.capacity[branch]);
            let mixed = encoder.mixed(weights, cut, &windows)?;
            anyhow::Ok(contrast::loss(mixed, crops))
        });
        let contrast = contrast.transpose()?;
        let lists = Lists {
            bounds: layout.lists.clone(),
            positions: layout.rotary_positions(),
            fill: layout.fill.clone(),
            steps: layout.fields.is_some().then(|| layout.positions.clone()),
        };
        let mixed = encoder.mixed(weights, tokens.clone(), &lists)?;
        let context = parent_context.map(|context| ops::take(context, &layout.list_parents));
        let reading = Reading { mixed: mixed.clone(), plain: tokens, context };
        let summary = encoder.reduce.run(weights, reading, &lists)?;
        Ok(Some(BranchRead { mixed, summary, contrast }))
    }

    /// The token of each record in a branch with one token for each, at `take`. The row after the last is for a record
    /// without one, and reads zeros.
    fn record_tokens(&self, branch: usize, take: &Arc<Vec<i64>>) -> Tensor<2> {
        match &self.branches[branch] {
            Some(read) => ops::take(Tensor::cat(vec![read.mixed.clone(), self.zeros(1)], 0), take),
            None => self.zeros(take.len()),
        }
    }

    /// Ask the whole row about targets of one branch: a vector for each, at every record, with its leaf.
    fn ask(&self, reads: &RowReads, targets: Vec<&Target>) -> Result<Vec<(usize, Tensor<2>)>> {
        if targets.is_empty() || reads.query_index.is_empty() {
            return Ok(targets.into_iter().map(|target| (target.leaf, self.zeros(0))).collect());
        }
        // The lists on the way down to the targets, or nothing to read where none holds a token.
        let above = reads.path.iter().filter_map(|&branch| self.branches[branch].as_ref());
        let above: Vec<_> = above.flat_map(|read| [read.summary.clone(), read.mixed.clone()]).collect();
        let whole = if above.is_empty() { self.zeros(0) } else { Tensor::cat(above.clone(), 0) };
        let memory = chosen(whole, reads.take.as_ref());
        let beside = self.beside(reads.branch, reads.siblings.as_ref());
        let declared = &self.network.encoder.schema.declared;
        let dim = declared.width / declared.decoder.heads;
        let turns = |positions: &Positions| Turns::new(positions, dim, &self.weights.device);
        let pattern = AttentionPattern {
            queries: reads.queries.clone(),
            memory: reads.memory.clone(),
            turns: reads.positions.as_ref().map(|(queries, memory)| (turns(queries), turns(memory))),
            causal: false,
        };
        let ask = |target: &Target| {
            let reader = target.reader.as_ref().context("a target has nothing to read its row with")?;
            let Some(own) = reads.input_targets.iter().find(|own| own.leaf == target.leaf) else {
                return Ok((target.leaf, reader.read(self.weights, reads, memory.clone(), beside.clone(), &pattern)));
            };
            // A target that is also read reads its own tokens too, and stands beside the other fields, not itself.
            let whole = Tensor::cat([above.clone(), vec![self.cells(reads.branch)]].concat(), 0);
            let queries = pattern.turns.as_ref().map(|(queries, _)| queries.clone());
            let turns = queries.zip(own.positions.as_ref().map(turns));
            let pattern = AttentionPattern { memory: own.memory.clone(), turns, ..pattern.clone() };
            let beside = self.beside(reads.branch, own.siblings.as_ref());
            Ok((target.leaf, reader.read(self.weights, reads, ops::take(whole, &own.take), beside, &pattern)))
        };
        targets.into_iter().map(ask).collect()
    }

    /// The mean of what stands beside each target of a branch, if anything does.
    fn beside(&self, branch: usize, siblings: Option<&Siblings>) -> Option<Beside> {
        let Siblings { take, bounds } = siblings?;
        let cells = match take {
            Some(take) => ops::take(self.cells_and_summaries(branch), take),
            None => self.cells(branch),
        };
        // A record with nothing beside its target gets no context at all, rather than zeros.
        let empty = bounds.runs().any(|run| run.is_empty());
        let keep = empty.then(|| bounds.runs().map(|run| f32::from(!run.is_empty())).collect());
        Some((ops::mean_lists(cells, bounds), keep))
    }
}

impl FieldPool {
    fn new(builder: &mut Builder, name: &str, site: &Site) -> Self {
        let (width, heads) = (site.width, site.heads);
        builder.within(name, |builder| Self {
            queries: builder.add("queries", [1, width], Init::Normal(0.01), false),
            block: AttentionBlock::new(builder, "block", width, heads, site.expand, site.dropout),
            norm: Norm::new(builder, "norm", width),
        })
    }

    /// One token of each record that has any, from those of its fields, which it reads in no order. `records` bounds
    /// the former, one or none to a record, and `fields` the latter.
    fn run(&self, w: &Weights, tokens: Tensor<2>, records: &Bounds, fields: &Bounds) -> Tensor<2> {
        let queries = ops::take(w.get(self.queries), &vec![0; records.total()]);
        let pattern = AttentionPattern { queries: records.clone(), memory: fields.clone(), turns: None, causal: false };
        self.norm.run(w, self.block.read(w, queries, tokens, &pattern))
    }
}

impl RowReader {
    fn new(builder: &mut Builder, encoder: &BatchEncoder, leaf: usize) -> Self {
        let (schema, field) = (&encoder.schema, &encoder.schema.leaves[leaf]);
        let (width, decoder) = (schema.declared.width, schema.declared.decoder);
        let mut children = schema.branches[field.branch].children.iter();
        let single = children.any(|&(child, _)| schema.branches[child].outputs == 1);
        // The fields beside a target leave out its own, when it is also read.
        let beside = encoder.fields(field.branch) > usize::from(field.input) || single;
        Self {
            queries: builder.add("queries", [query_count(schema, field.branch), width], Init::Normal(0.01), false),
            beside: beside.then(|| {
                let hidden = width * decoder.expand;
                (
                    Norm::new(builder, "beside_norm", width),
                    Linear::new(builder, "beside_up", width, hidden),
                    Linear::new(builder, "beside_down", hidden, width),
                )
            }),
            block: AttentionBlock::new(builder, "block", width, decoder.heads, decoder.expand, 0.0),
            norm: Norm::new(builder, "norm", width),
        }
    }

    /// Ask every record's query of its row. `pattern` bounds each row's queries and memory.
    fn read(
        &self,
        w: &Weights,
        reads: &RowReads,
        memory: Tensor<2>,
        beside: Option<Beside>,
        pattern: &AttentionPattern,
    ) -> Tensor<2> {
        let mut queries = ops::take(w.get(self.queries), &reads.query_index);
        if let (true, Some((positions, _))) = (reads.unbounded, &reads.positions) {
            let width = queries.dims()[1];
            queries = queries + ops::floats(signal(positions, width), width, &w.device);
        }
        if let (Some((norm, up, down)), Some((beside, keep))) = (&self.beside, beside) {
            let hidden = ops::gelu(up.run(w, norm.run(w, beside.clone())));
            let projected = down.run(w, hidden);
            queries = match keep {
                Some(keep) => {
                    let keep = ops::floats(keep, 1, &w.device);
                    queries + beside * keep.clone() + projected * keep
                }
                None => queries + beside + projected,
            };
        }
        self.norm.run(w, self.block.read(w, queries, memory, pattern))
    }
}

/// Sines and cosines of each position, which tell apart more queries than were learned.
fn signal(positions: &[f32], width: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(positions.len() * width);
    for &position in positions {
        for channel in 0..width {
            let angle = f64::from(position) * (-(10_000f64.ln()) * (channel / 2 * 2) as f64 / width as f64).exp();
            out.push(if channel % 2 == 0 { angle.sin() } else { angle.cos() } as f32);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;
    use serde_json::Value;

    /// Tokens and weights of relflow's row stage and what it made of them, which `tests/python/test_series.py` wrote.
    const FIXTURE: &str = include_str!("../../tests/fixtures/series.json");

    #[test]
    fn fields_pool_as_relflow_pools_them() {
        let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
        let size = |name: &str| fixture[name].as_u64().unwrap() as usize;
        let (width, heads, expand) = (size("width"), size("heads"), size("expand"));
        let case = fixture["cases"].as_array().unwrap().iter().find(|case| case["kind"] == "pool").unwrap();
        let floats = |value: &Value| -> Vec<f32> {
            value.as_array().unwrap().iter().map(|value| value.as_f64().unwrap() as f32).collect()
        };
        let site = Site { width, heads, expand, capacity: 1, dropout: 0.0, causal: false };
        let mut builder = Builder::default();
        let pool = FieldPool::new(&mut builder, "pool", &site);
        let named = |spec: &Spec| floats(&case["weights"][spec.parts[0].name.trim_start_matches("pool.")]);
        let values = builder.specs.iter().map(named).collect();
        let (mut x, mut fields) = (Vec::new(), vec![0]);
        for (tokens, present) in case["tokens"].as_array().unwrap().iter().zip(case["present"].as_array().unwrap()) {
            let there = tokens.as_array().unwrap().iter().zip(present.as_array().unwrap());
            there.filter(|(_, there)| there.as_bool().unwrap()).for_each(|(token, _)| x.extend(floats(token)));
            fields.push((x.len() / width) as u32);
        }
        let want: Vec<f32> = case["out"].as_array().unwrap().iter().flat_map(|row| floats(&row[0])).collect();
        let weights = Weights::new(&values, &Device::flex());
        let tokens = ops::floats(x, width, &weights.device);
        let got = pool.run(&weights, tokens, &Bounds::even(3, 1), &fields.into());
        let got = got.into_data().try_to_vec::<f32>().unwrap();
        let gap = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(got.len() == want.len() && gap < 3e-6, "off by {gap}");
    }
}
