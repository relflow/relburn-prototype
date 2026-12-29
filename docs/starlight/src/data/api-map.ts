/** Navigation only. Reference content is extracted from the checked-out Python source. */
export interface ApiEntry {
  name: string;
  guide?: string;
  upstream?: string;
}

export interface ApiSection {
  id: string;
  title: string;
  description: string;
  entries: ApiEntry[];
}

export const apiCatalog: ApiSection[] = [
  {
    id: 'schema',
    title: 'Build a model',
    description: 'Declare records, choose architecture defaults, and configure how context reaches prediction targets.',
    entries: [
      { name: 'rf.Model', guide: '/concepts/models/' },
      { name: 'rf.Branch', guide: '/concepts/branches/' },
      { name: 'rf.Branch.series', guide: '/advanced/chronological-branches/' },
      { name: 'rf.Index', guide: '/concepts/branches/#position-records-by-their-index' },
      { name: 'rf.Model.from_yaml' },
      { name: 'rf.reconstruct', guide: '/advanced/masking-and-pretraining/' },
      { name: 'rf.forecast', guide: '/advanced/chronological-branches/' },
      { name: 'rf.contrast', guide: '/advanced/chronological-branches/' },
      { name: 'rf.presets', guide: '/concepts/runtime/' },
      { name: 'rf.Preset', guide: '/concepts/runtime/' },
    ],
  },
  {
    id: 'types',
    title: 'Choose a representation',
    description: 'Give each value a meaning that determines its encoding, objectives, and decoded output contract.',
    entries: [
      { name: 'rf.Number', guide: '/data-types/number/' },
      { name: 'rf.Ordinal', guide: '/data-types/ordinal/' },
      { name: 'rf.Boolean', guide: '/data-types/boolean/' },
      { name: 'rf.Category', guide: '/data-types/category/' },
      { name: 'rf.Enum', guide: '/data-types/enum/' },
      { name: 'rf.Set', guide: '/data-types/set/' },
      { name: 'rf.Hash', guide: '/data-types/hash/' },
      { name: 'rf.Group', guide: '/data-types/group/' },
      { name: 'rf.Period', guide: '/data-types/period/' },
      { name: 'rf.Duration', guide: '/data-types/duration/' },
      { name: 'rf.Text', guide: '/data-types/text/' },
      { name: 'rf.Vector', guide: '/data-types/vector/' },
      { name: 'rf.Coordinates', guide: '/data-types/coordinates/' },
    ],
  },
  {
    id: 'data',
    title: 'Load and prepare data',
    description: 'Supply data and turn source records into the observations described by your schema.',
    entries: [
      { name: 'rf.Data', guide: '/advanced/data-modules/' },
      { name: 'rf.preprocess', guide: '/advanced/data-modules/' },
      { name: 'rf.Processor', guide: '/advanced/data-modules/' },
    ],
  },
  {
    id: 'inspection',
    title: 'Measure data',
    description: 'Check what a model reads, and compare one set of records with another.',
    entries: [
      { name: 'model.profile', guide: '/advanced/profiles/' },
      { name: 'rf.Profile', guide: '/advanced/profiles/' },
    ],
  },
  {
    id: 'training',
    title: 'Train and evaluate',
    description: 'Fit a model, evaluate held-out data, and choose what a run saves and when it stops.',
    entries: [
      { name: 'model.fit', guide: '/concepts/runtime/' },
      { name: 'model.validate', guide: '/concepts/runtime/' },
      { name: 'model.test', guide: '/concepts/runtime/' },
      { name: 'model.track', guide: '/advanced/training/' },
      { name: 'rf.Checkpoint', guide: '/advanced/checkpoints-and-state/' },
      { name: 'rf.Callback', guide: '/advanced/training/' },
      { name: 'rf.adamw', guide: '/advanced/training/' },
      { name: 'rf.AdamW', guide: '/advanced/training/' },
      { name: 'rf.seed' },
    ],
  },
  {
    id: 'prediction',
    title: 'Predict, save, and serve',
    description: 'Read Polars prediction results, persist model artifacts, and answer requests over HTTP.',
    entries: [
      { name: 'model.predict', guide: '/concepts/runtime/' },
      { name: 'model.save', guide: '/advanced/checkpoints-and-state/' },
      { name: 'rf.load', guide: '/advanced/checkpoints-and-state/' },
      { name: 'rf.Model.load', guide: '/advanced/checkpoints-and-state/' },
      { name: 'rf.postprocess', guide: '/advanced/inference-and-deployment/' },
      { name: 'model.serve', guide: '/advanced/inference-and-deployment/' },
      { name: 'rf.Server', guide: '/advanced/inference-and-deployment/' },
    ],
  },
  {
    id: 'mutation',
    title: 'Inspect and evolve a schema',
    description: 'Select nodes and keep the model\u2019s network synchronized with intentional schema changes.',
    entries: [
      { name: 'rf.get', guide: '/advanced/mutations/' },
      { name: 'rf.predicate', guide: '/advanced/mutations/' },
      { name: 'model.select', guide: '/advanced/mutations/' },
      { name: 'model.update', guide: '/advanced/mutations/' },
      { name: 'model.extend', guide: '/advanced/mutations/' },
      { name: 'model.delete', guide: '/advanced/mutations/' },
      { name: 'model.reset', guide: '/advanced/mutations/' },
      { name: 'model.override', guide: '/advanced/mutations/' },
      { name: 'model.weights' },
      { name: 'model.restore' },
    ],
  },
  {
    id: 'contracts',
    title: 'Supporting contracts',
    description: 'Look up the exported types used by model, data, and schema APIs.',
    entries: [
      { name: 'rf.Leaf', guide: '/concepts/data-types/' },
      { name: 'rf.Node', guide: '/advanced/mutations/' },
      { name: 'rf.NodeAttribute' },
      { name: 'rf.NodePredicate' },
      { name: 'rf.NodeSelector' },
      { name: 'model.encode' },
    ],
  },
];
