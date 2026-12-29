import type { Value } from '../../lib/values/types';
import type { FlowCase, FlowMode } from '../../lib/data-flow/types.ts';
import type { TreeNode } from '../../lib/tree/types.ts';
import { parseSchema, type ModelNode } from '../../lib/model-explainer/schema.ts';
import { scenarios } from './scenarios.ts';
import { predictions } from './predictions.ts';

/** Attach historical answers without changing the shared inputs or their record alignment. */
function labeled(input: Value, answers: Value): Value {
  if (Array.isArray(answers)) {
    if (!Array.isArray(input) || input.length !== answers.length)
      throw new Error('Data Flow training answers must align with their supplied record collection.');
    return input.map((record, index) => labeled(record, answers[index]));
  }
  if (answers !== null && typeof answers === 'object') {
    if (input === null || typeof input !== 'object' || Array.isArray(input))
      throw new Error('Data Flow nested answers need a matching observation record.');
    const result = { ...input };
    for (const [name, value] of Object.entries(answers))
      result[name] = name in input ? labeled(input[name], value) : structuredClone(value);
    return result;
  }
  return answers;
}

/** Describe the encoded contract without inventing tensor values or embedding dimensions. */
function prepared(nodes: readonly ModelNode[], mode: FlowMode): TreeNode[] {
  return nodes.map((node) => ({
    label: node.name,
    detail: node.kind === 'branch'
      ? 'Collection structure + validity'
      : node.target
        ? mode === 'train' ? `${node.type} · hidden training answer` : `${node.type} · answer omitted`
        : `${node.type} · typed input + state`,
    ...(node.children.length ? { children: prepared(node.children, mode) } : {}),
  }));
}

/** Keep the declared branches and targets visible independently of the selected mode. */
function hierarchy(nodes: readonly ModelNode[]): TreeNode[] {
  return nodes.map((node) => ({
    label: node.name,
    detail: node.kind === 'branch'
      ? 'Branch · related records'
      : `${node.type}${node.target ? ' · masked target' : ''}`,
    ...(node.children.length ? { children: hierarchy(node.children) } : {}),
  }));
}

/** Describe public output fields at their actual nested target locations. */
function readouts(nodes: readonly ModelNode[]): TreeNode[] {
  return nodes.flatMap((node): TreeNode[] => {
    if (node.kind === 'branch') {
      const children = readouts(node.children);
      return children.length ? [{ label: node.name, detail: 'Aligned record list', children }] : [];
    }
    if (!node.target) return [];
    return [{ label: node.name, children: [
      { label: 'value', detail: node.type === 'Boolean' ? 'The likelier answer' : 'Numeric estimate' },
      ...(node.type === 'Boolean' ? [{ label: 'probability', detail: 'Probability of True' }] : []),
      { label: 'present', detail: 'Probability that there is a value' },
    ] }];
  });
}

export const flowCases: FlowCase[] = scenarios.map((scenario) => {
  const parsed = parseSchema(scenario.schema);
  const example = predictions.examples.find((item) => item.caseId === scenario.id);
  const result = example?.blocks.find((block) => block.kind === 'prediction');
  if (!result || result.kind !== 'prediction')
    throw new Error(`${scenario.id}: Data Flow needs its canonical illustrative prediction row.`);
  const training = labeled(scenario.inputs, scenario.answers);
  const targets: TreeNode[] = scenario.targets.map((target) => ({
    label: target.path,
    detail: target.type === 'Boolean' ? 'Boolean · probability of True' : 'Number · numeric estimate',
  }));
  const resources: TreeNode[] = [
    { label: 'Prediction', detail: 'Reuse fitted field state' },
    { label: 'Training', detail: 'Measure the data once, then admit new labels' },
  ];
  const model: TreeNode[] = [
    { label: '1 · Embed', detail: 'Represent known input values', children: [
      { label: 'Typed inputs', detail: 'Type-owned representations' },
      { label: 'Masked targets', detail: 'Withheld from input embedding' },
    ] },
    { label: '2 · Build context', detail: 'Combine fields and records', children: [
      { label: parsed.modelClass, detail: 'Root observation', children: hierarchy(parsed.nodes) },
    ] },
    { label: '3 · Decode', detail: 'Read context for each target', children: targets },
  ];
  const output: TreeNode[] = [
    { label: 'row', detail: 'Schema names and nesting', children: readouts(parsed.nodes) },
  ];
  const calls = [
    { mode: 'predict' as const, label: 'Run prediction with a fitted model', source:
      `# model is a fitted ${scenario.modelClass}.\nresults = model.predict("${scenario.id}/requests.parquet")` },
    { mode: 'train' as const, label: 'Fit the declared model', source:
      `model = ${scenario.modelClass}(preset="small")\nmodel.fit(train, preset="small")` },
  ];
  return {
    id: scenario.id,
    label: scenario.label,
    structure: scenario.structure,
    title: scenario.title,
    description: scenario.dataset.observation,
    stages: [
      {
        id: 'load', title: 'Load data',
        summary: 'Read observations while preserving their nested records.',
        description: 'relflow reads source chunks from prepared Parquet files. The flow follows one observation within that stream. Prediction records contain known context; historical training records also contain settled answers.',
        views: [
          { kind: 'dataset', label: 'Observation contract', dataset: scenario.dataset, schema: scenario.schema },
          { kind: 'records', label: 'Known source values', mode: 'predict', value: scenario.inputs },
          { kind: 'records', label: 'Context and historical answers', mode: 'train', value: training },
        ],
        code: [{ label: 'Configure application-prepared sources', source:
          `import relflow as rf\n\ntrain = rf.Data("${scenario.id}/train.parquet")\nvalid = rf.Data("${scenario.id}/validation.parquet")` }],
        note: 'The explorer describes the complete schema, including target fields. New prediction requests omit those answers. The file paths illustrate application-prepared sources.',
      },
      {
        id: 'preprocess', title: 'Preprocess', optional: true,
        summary: 'Apply any configured transformations to source records.',
        description: 'No custom preprocessor is configured in this example: the prepared records pass through. A preprocessor can rename, join, filter, sort, or group records using an eager Polars frame before the schema reads its fields. Learn more at [data](/advanced/data-modules/).',
        views: [
          { kind: 'text', label: 'Before', text: 'Prepared source records, with each history and nested collection already assembled.' },
          { kind: 'text', label: 'After · pass-through', text: 'The original prepared records pass through unchanged.' },
        ],
        note: 'The application chooses observation boundaries and cutoffs. A preprocessor sees a chunk of rows at a time, so it must not depend on rows outside of its chunk.',
      },
      {
        id: 'prepare', title: 'Prepare inputs',
        summary: 'Resolve field paths, encode typed values, and bind model resources.',
        description: 'Schema names and explicit source paths select values inside each record. Leaf types encode those values and their states; branch geometry keeps collections aligned. Model resources are then bound before the forward pass.',
        views: [
          { kind: 'tree', label: 'Schematic input contract', mode: 'predict', nodes: prepared(parsed.nodes, 'predict') },
          { kind: 'tree', label: 'Schematic input contract', mode: 'train', nodes: prepared(parsed.nodes, 'train') },
          { kind: 'tree', label: 'Model-owned field state', nodes: resources },
        ],
        code: [{ label: 'The class schema configures this stage', source: scenario.schema }],
        note: 'Before the first step, relflow reads the training data once to measure it: numeric normalizers and the labels it holds. Training then admits labels it had not seen. Prediction reuses fitted state. None of this is a gradient-based neural weight update.',
      },
      {
        id: 'model', title: 'Model',
        summary: 'Embed values, combine branch context, and decode the configured targets.',
        description: 'Embedders represent known input values. Branch encoders combine related fields and records through the hierarchy. Decoders use that context to estimate the masked targets at their declared locations.',
        views: [
          { kind: 'tree', label: 'Forward pass · schematic phases', nodes: model },
          { kind: 'text', label: 'Forward-pass behavior', mode: 'predict', text: 'The fitted model uses inference behavior and its learned parameters to produce estimates. No training answers are supplied.' },
          { kind: 'text', label: 'Forward-pass behavior', mode: 'train', text: 'The model estimates its targets while their observed answers remain hidden from input embedding. The next stage compares those estimates with the historical answers.' },
        ],
        code: calls,
        note: 'Class declarations describe the architecture. Prediction uses fitted parameters; training updates the participating trainable components.',
      },
      {
        id: 'write', title: 'Build prediction output', mode: 'predict',
        summary: 'Assemble typed results under their schema names and collection boundaries.',
        description: 'Each leaf type writes its decoded values into the public prediction format. Branch collections remain aligned lists of records. This step constructs output fields; saving a file is a separate application choice.',
        views: [
          { kind: 'tree', label: 'Before · decoded target estimates', nodes: targets },
          { kind: 'tree', label: 'After · prediction fields', nodes: output },
        ],
        note: 'present says how likely there is a value at all. A Boolean answer is its probability.',
      },
      {
        id: 'postprocess', title: 'Postprocess', mode: 'predict', optional: true,
        summary: 'Apply any configured application transformations to the prediction rows.',
        description: 'No postprocessor is configured here, so the prediction rows pass through. A postprocessor can select or reshape fields in an eager Polars frame for an application or warehouse.',
        views: [
          { kind: 'text', label: 'Before', text: 'Prediction rows with the names and nesting declared by the schema.' },
          { kind: 'text', label: 'After · pass-through', text: 'The same prediction rows, ready for the application to consume.' },
        ],
        note: 'A postprocessor sees a batch of predictions at a time, and returns one row for every row it got. The columns named in retain are among them.',
      },
      {
        id: 'result', title: 'Returned predictions', mode: 'predict',
        summary: 'Read the selected observation’s typed and nested answers.',
        description: 'The standard prediction call returns an eager Polars DataFrame with one row per processed observation. This tree shows the existing illustrative result row for the selected record.',
        views: [{ kind: 'prediction', label: 'One illustrative prediction row', value: result.value, inputs: scenario.inputs }],
        code: [{ label: 'Inspect a returned row', source:
          'import polars as pl\n\nresults: pl.DataFrame = model.predict(requests, batch_size=128)\nrow = results.row(0, named=True)' }],
        note: 'This is the same illustrative result row used in the Predictions examples.',
      },
      {
        id: 'loss', title: 'Compute loss', mode: 'train',
        summary: 'Compare target estimates with the corresponding historical answers.',
        description: 'Each target’s objective compares the model’s estimate with its observed answer. Boolean and numeric targets use the objectives provided by their respective types. Training reaches loss before constructing public prediction tables.',
        views: [
          { kind: 'records', label: 'Historical answers · aligned with their records', value: scenario.answers },
          { kind: 'tree', label: 'Type-owned objectives · no measured loss shown', nodes: [{
            label: 'Training objective', detail: 'Contributions from selected targets',
            children: scenario.targets.map((target) => ({ label: target.path, detail: `${target.type} objective` })),
          }] },
        ],
      },
      {
        id: 'backward', title: 'Propagate gradients', mode: 'train',
        summary: 'Differentiate the loss through the participating trainable parameters.',
        description: 'Backward propagation determines gradients for parameters participating in the objective, through target decoders, branch context, and trainable input representations.',
        views: [{ kind: 'tree', label: 'Schematic gradient path', nodes: [{
          label: 'Training loss', children: [{
            label: 'Gradients', detail: 'Participating trainable parameters', children: [
              { label: 'Target decoders' }, { label: 'Branch encoders' }, { label: 'Trainable input representations' },
            ],
          }],
        }] }],
        note: 'relflow runs the backward pass inside model.fit.',
      },
      {
        id: 'update', title: 'Update parameters', mode: 'train',
        summary: 'Let the optimizer update neural parameters, then continue with the next batch.',
        description: 'The optimizer uses accumulated gradients and its run state to update neural parameters at an optimizer step. Training continues with subsequent observations using the updated model.',
        views: [
          { kind: 'tree', label: 'Before', nodes: [{ label: 'Optimizer step', children: [
            { label: 'Gradients' }, { label: 'Optimizer state' }, { label: 'Learning rate', detail: 'Provided by the fit preset' },
          ] }] },
          { kind: 'tree', label: 'After', nodes: [{ label: 'Updated neural parameters' }, { label: 'Continue to the next batch' }] },
        ],
        code: [calls[1]],
        note: 'Gradient accumulation can span several batches. New labels were admitted earlier during input preparation; this step concerns neural weights. “Next batch” returns to the beginning of this illustration.',
      },
    ],
  };
});
