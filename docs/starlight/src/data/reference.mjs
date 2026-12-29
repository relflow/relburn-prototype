// @ts-check

/** @typedef {{title: string; text: string}} Note */

/** Authored reference explanations. Matching and annotation mechanics live in lib/code/config-notes.mjs. */
export const reference = {
  representations: /** @type {Record<string, string>} */ ({
    Model: 'Typed fields and related-record context are combined to predict the declared targets.',
    Branch:
      'Each record is encoded from its typed fields. The collection provides context to its parent while preserving record boundaries.',
    Number: 'Standardized raw and signed-log values preserve numeric magnitude for the model.',
    Ordinal: 'A declared label’s place, or an integer rank, is read as a number.',
    Duration: 'The time between two moments, in a fixed unit, is read as a number.',
    Boolean:
      'Fixed true/false value codes and a learned value-state representation describe this fact.',
    Category: 'A learned vocabulary looks up a representation for each known label.',
    Enum: 'A learned representation comes from the labels explicitly declared in this schema.',
    Set: 'Representations of the supplied labels are combined without imposing an order.',
    Hash: 'Batch-salted fingerprints preserve identifier matches without a persistent learned ID vocabulary.',
    Period: 'Selected calendar parts become cyclical coordinates, then project into model space.',
    Text: 'Weighted word pieces share one learned table; a projection of the field’s own reads it.',
  }),
  types: /** @type {Record<string, Note>} */ ({
    Model: {
      title: 'Model schema',
      text: 'Declare the fields, related records, and targets of a model. Defining a class allocates no network; instantiate it to create a trainable model.',
    },
    Branch: {
      title: 'Related records',
      text: 'Declare the fields in each record of a collection. Place a branch inside a model or another branch to retain that structure.',
    },
    Boolean: {
      title: 'Boolean outcome',
      text: 'Represent a true or false value. As a prediction target, this field returns the probability of true.',
    },
    Number: {
      title: 'Numeric magnitude',
      text: 'Represent a scalar measurement in its original units. relflow learns from raw and signed-log numeric representations and maintains normalization statistics.',
    },
    Ordinal: {
      title: 'Ordered labels and ranks',
      text: 'Represent explicitly ordered labels or integer ranks. Label order defines numeric rank; predictions return a declared label or a native integer, without a class-probability distribution.',
    },
    Category: {
      title: 'Learned labels',
      text: 'Represent one label using a vocabulary learned during training. Previously unseen labels use an unavailable representation until admitted during training.',
    },
    Enum: {
      title: 'Declared enum labels',
      text: 'Declare the allowed labels as positional arguments, such as rf.Enum("low", "normal", "high"). Other non-null labels are rejected.',
    },
    Set: {
      title: 'Unordered label membership',
      text: 'Represent an unordered collection of labels using a learned vocabulary. Use a Branch when each item has its own fields.',
    },
    Hash: {
      title: 'Identifier relationships',
      text: 'Represent identifiers without a learned vocabulary. Equal IDs preserve a matching representation across fields within an encoded batch.',
    },
    Period: {
      title: 'Calendar context',
      text: 'Encode selected calendar parts such as day_of_week or hour_of_day. Use Duration to derive elapsed time from timestamps, or Number for an already computed duration.',
    },
    Duration: {
      title: 'Elapsed time',
      text: 'Derive signed end minus start from explicit timestamp sources. Choose a fixed unit with granularity; the resulting value uses Number’s representations and numeric output. No wall clock is read.',
    },
    Text: {
      title: 'Text',
      text: 'Split strings into word pieces, and learn what each piece means for your task. Rare pieces weigh more than common ones. This field does not generate text.',
    },
    Vector: {
      title: 'Fixed-width numeric values',
      text: 'Represent an existing numeric vector with exactly size coordinates.',
    },
    Group: {
      title: 'Shared identity representations',
      text: 'Map known identities to a fixed number of shared representations, learned through downstream objectives while visible as context. Use assignments to inspect identity routing; group IDs have no predefined business meaning.',
    },
    Data: {
      title: 'Prepared data',
      text: 'Name a source and how to read it: files, frames, Arrow data, a query, or a function that makes records. Nothing is read until a model method starts. Keep training and validation sources separate.',
    },
    Checkpoint: {
      title: 'Checkpoint',
      text: 'Say what a run saves, which weights it ends with, and when it stops early. With resume=True, the same command carries on a run that was cut short.',
    },
    Profile: {
      title: 'Profile',
      text: 'What one pass over some data measured of every field and list. Two profiles of the same fields can be merged, or compared for drift.',
    },
    Index: {
      title: 'Record position',
      text: 'Position the records of a branch by an integer, date, or timestamp instead of their order. An index is never embedded or predicted.',
    },
    preprocess: {
      title: 'Preprocessor',
      text: 'Decorate a function that prepares rows before the model reads them. It takes and returns a frame, a chunk of rows at a time, and is saved with the model by its import path.',
    },
    postprocess: {
      title: 'Postprocessor',
      text: 'Decorate a function that turns predictions into what callers want. It takes a frame of retained columns and predictions, and returns one row for each row it got.',
    },
    get: {
      title: 'Node selection',
      text: 'Pick nodes of the schema by address, such as rf.get("/orders"), or by a setting, such as rf.get("predict"). Combine tests with &, |, and ~.',
    },
    load: {
      title: 'Load a saved model',
      text: 'Load a saved relflow model with its schema, learned state, and processors.',
    },
    reconstruct: {
      title: 'Reconstruction selection',
      text: 'Choose which observed values become pretraining answers. A rate samples answers, a query reads a Boolean selector, and a span groups consecutive branch rows.',
    },
    forecast: {
      title: 'Forecast selection',
      text: 'Predict the latest horizon rows of a branch from the rows before them. Targets are answers, and known covariates stay visible in those rows.',
    },
    contrast: {
      title: 'Contrastive objective',
      text: 'Pull the rows of two crops of one history together. Implies fieldwise=False; an unset width fits both crops in the branch.',
    },
  }),
  methods: /** @type {Record<string, Note>} */ ({
    'Group.assignments': {
      title: 'Learned identity assignments',
      text: 'Return each known identity’s selected group and softmax probabilities over its assignment logits. These describe input routing, rather than decoded model predictions.',
    },
    'Group.assign': {
      title: 'Assign an identity',
      text: 'Persistently assign a known or newly admitted identity to an integer group index. Use it between complete model operations.',
    },
    'Group.override': {
      title: 'Temporary assignments',
      text: 'Temporarily map identities to integer group indices within a with block. Assignments are restored on exit; the model cannot be saved or changed inside.',
    },
  }),
  options: {
    target: {
      title: 'Prediction target',
      text: 'Hide and supervise this leaf. Each supplied record keeps its position when its answers are predicted.',
    },
    length: (/** @type {{limit: string | number}} */ { limit }) => ({
      title: 'Collection limit',
      text: `Retain at most ${limit} records in each collection at this level, the latest by default. Prediction lists keep their retained lengths rather than being padded to ${limit}.`,
    }),
    overflowTail: {
      title: 'Keep the latest context',
      text: 'Keep the final records when a collection exceeds its limit. Supply histories oldest to newest; relflow does not sort them.',
    },
    overflowError: {
      title: 'Reject excess records',
      text: 'Raise an error when this collection exceeds its length limit, instead of dropping records.',
    },
    fitPreset: {
      title: 'Training defaults',
      text: 'Select the bundled fit recipe’s training defaults for this optimizer run. Explicit fit settings win; this does not change the model architecture.',
    },
    architecturePreset: {
      title: 'Architecture defaults',
      text: 'Construct a new, untrained model with the selected bundled architecture recipe. Training settings are selected separately on fit.',
    },
    embed: {
      title: 'Export a representation',
      text: 'Include a learned representation in prediction output. Exporting a representation does not itself add a training objective.',
    },
    vectorWidth: (/** @type {{width: string | number}} */ { width }) => ({
      title: 'Vector width',
      text: `Every valued vector must have exactly ${width} non-null numeric coordinates. A repeated collection of records belongs in a Branch.`,
    }),
    threshold: {
      title: 'Probability threshold',
      text: 'For Set, filter returned membership predictions at this threshold; None keeps all learned labels. For Boolean, configure decision metrics, leaving the probability output unchanged. Neither setting changes the training loss.',
    },
    top: {
      title: 'Additional top predictions',
      text: 'Also return this many of the likeliest labels, with their probabilities. The likeliest label is returned either way.',
    },
    objective: {
      title: 'Reconstruction loss',
      text: 'Choose the loss for this field’s answers. Number, Duration, and Ordinal use mae, mse, or huber; Vector uses l1 or l2. This option does not make a field a target by itself.',
    },
    hurdle: {
      title: 'Hurdle',
      text: 'Name a value that many records hold exactly, such as zero. The prediction then also says how likely the number is to clear it.',
    },
    into: {
      title: 'Prediction file',
      text: 'Write predictions to this file as they are made, instead of returning them. The suffix chooses the format: .parquet, .arrow, or .jsonl.',
    },
    groupCount: (/** @type {{count: string | number}} */ { count }) => ({
      title: 'Shared group count',
      text: `Use ${count} shared identity representations. The count is fixed and must exceed one; it does not establish that the data has that many meaningful segments.`,
    }),
    granularity: {
      title: 'Elapsed-time unit',
      text: 'Write and model Duration values in this fixed unit. Days are 24 hours and weeks are seven days; months and years are not fixed units.',
    },
    delta: {
      title: 'Gap between records',
      text: 'Subtract the preceding timestamp in the same branch collection, in source order and before cropping. A record without a predecessor has no duration.',
    },
    source: {
      title: 'Explicit source paths',
      text: 'Read source values through paths relative to this node’s parent record. Duration accepts a pair of paths in start, end order; ../ selects an ancestor record within branch geometry.',
    },
    endpoint: {
      title: 'Fixed timestamp endpoint',
      text: 'Use this configured timestamp as one Duration endpoint. Supply the other endpoint through the source record; the model never substitutes the current time.',
    },
    values: {
      title: 'Ordered label declaration',
      text: 'For Ordinal, this tuple declares labels in increasing rank order. The first label has rank zero; the next has rank one. Prediction returns a declared label after rounding and clamping.',
    },
    task: {
      title: 'Learning task',
      text: 'Declare a task on a leaf or branch. rf.reconstruct selects observations to hide and use as answers; rf.forecast predicts the latest rows of a branch; rf.contrast contrasts crops of a step branch.',
    },
    hide: {
      title: 'Hide training inputs',
      text: 'Hide selected values during training. A branch shares each row decision across its children.',
    },
    ablate: {
      title: 'Training ablation',
      text: 'Drop the input and its targets during training. A leaf samples per record. A child branch samples once per parent for the entire collection.',
    },
    batchSize: (/** @type {{size: string | number}} */ { size }) => ({
      title: 'Batch size',
      text: `Process up to ${size} observations per batch. Training uses this size per device.`,
    }),
    retain: {
      title: 'Retain application fields',
      text: 'Carry selected input fields into output for joining predictions back to your application. Retaining a field does not make it a model input.',
    },
  },
  workflows: /** @type {Record<string, Note>} */ ({
    fit: {
      title: 'Model workflow',
      text: 'Train the model on the supplied data. Each fit starts a new optimizer run; use a checkpoint to resume full training state.',
    },
    predict: {
      title: 'Model workflow',
      text: 'Return an eager Polars DataFrame with a column per target, nested like the records it was given. With into, write a file instead.',
    },
    save: {
      title: 'Model workflow',
      text: 'Save the model schema, learned state, and the names of its processors to one file for later loading.',
    },
    load: {
      title: 'Model workflow',
      text: 'Load a saved relflow model with its schema, learned state, and processors.',
    },
    learned: {
      title: 'Learned field state',
      text: 'Return what the field at this address learned: the labels and counts of a vocabulary, or the mean and spread of a number. This is a snapshot; editing it does not change the model.',
    },
  }),
  contracts: /** @type {Record<string, Note>} */ ({
    inputs: {
      title: 'Known inputs',
      text: 'This information is supplied when making a prediction. A field reads its matching name or the paths its source declares. Nested records preserve their fields and positions.',
    },
    answers: {
      title: 'Training answer',
      text: 'These are known labels, or source values used to derive labels, in training records. The schema masks the target values from model inputs. Nested containers identify the record each answer belongs to.',
    },
    training: {
      title: 'Complete training record',
      text: 'Training observations contain both known inputs and labels. The schema decides which values are visible as context and which are hidden targets.',
    },
    predictions: {
      title: 'Prediction output',
      text: 'One row of the prediction table. Output names and repeated collections follow the model schema.',
    },
  }),
  outputs: /** @type {Record<string, Note>} */ ({
    value: {
      title: 'Predicted value',
      text: 'The field type defines this result: a scalar for Number and Duration; a rank or ordered label for Ordinal; the likelier answer for Boolean; the likeliest label for Category and Enum; numeric coordinates for Vector; or one label of a Set.',
    },
    probability: {
      title: 'Prediction probability',
      text: 'Boolean reports the probability of true, whichever answer is likelier. Category and Enum labels are alternatives; Set memberships are independent and need not sum to one.',
    },
    present: {
      title: 'Presence probability',
      text: 'The probability that there is a value at all, rather than a missing one. It says nothing of how sure the value itself is.',
    },
    members: {
      title: 'Set memberships',
      text: 'Each label the field has learned, with the probability that it is a member. A threshold keeps only the likelier ones.',
    },
    top: {
      title: 'Candidate labels',
      text: 'The requested likeliest labels, ordered by probability. The list may cover only part of the vocabulary, so its probabilities need not sum to one.',
    },
    cleared: {
      title: 'Hurdle cleared',
      text: 'The probability that the number is none of the values its hurdle names, such as a refund that is not zero.',
    },
    inferred: {
      title: 'Inference flag',
      text: 'True means a learning task asked for this value. It is a routing flag, not a confidence score; only fields with a task have it.',
    },
    embedding: {
      title: 'Learned representation',
      text: 'One vector for this row, as wide as the model. Its coordinates are neither probabilities nor named features.',
    },
  }),
  fields: {
    source: (/** @type {{path: string}} */ { path }) => ({
      title: 'Source field',
      text: `Read ${path} from the source record. The path is relative to this node’s parent; ../ moves to an ancestor. This source name can differ from the declared model field.`,
    }),
    schema: (/** @type {{field: string}} */ { field }) => ({
      title: 'Schema field',
      text: `${field} declares a value or related collection. It reads the matching record member unless its source names another path. Use predict=True to make its answers supervised targets. Matching names are highlighted across this example.`,
    }),
    prediction: (/** @type {{field: string}} */ { field }) => ({
      title: 'Prediction field',
      text: `The result for ${field}, following its position in the model schema. Repeated records retain their input order.`,
    }),
  },
  syntax: {
    uvRun: {
      title: 'Run the example',
      text: 'Run this script in a Python environment managed by uv. The --with dependency below pins the example’s tested relflow version.',
    },
    list: {
      title: 'List-valued field',
      text: 'Keep this collection in the observation. A Branch represents repeated records; Set represents unordered labels; Vector represents fixed-width numeric coordinates.',
    },
  },
};
