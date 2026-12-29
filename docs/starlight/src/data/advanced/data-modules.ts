import { stringify } from 'yaml';
import { scenarios } from '../concepts/scenarios';
import type { CaseId, Concept } from '../concepts/types';

const observations: Record<CaseId, { title: string; description: string; preparation: string; source: string; takeaway: string }> = {
  tickets: {
    title: 'Keep a ticket conversation inside one observation',
    description: 'Each row is a ticket as known at triage. Its messages remain together inside the row; escalation and resolution labels are added only to training and evaluation records.',
    preparation: `@rf.preprocess
def prepare_ticket(frame):
    return frame.rename({"source_product": "product"})

`,
    source: `train = rf.Data("tickets/train.parquet")
valid = rf.Data("tickets/validation.parquet")`,
    takeaway: 'This optional rename handles a source that calls product source_product. It runs before the schema reads its fields, and is saved with the model. The application has already assembled each conversation and cut it at triage.',
  },
  churn: {
    title: 'Keep both subscriber histories under the same cutoff',
    description: 'One row contains a subscriber’s usage and support histories at one cutoff. Arrange later evaluation cutoffs and complete 90-day labels before handing the splits to the model.',
    preparation: '',
    source: `train = rf.Data("churn/train.parquet")
valid = rf.Data("churn/validation.parquet")
test = rf.Data("churn/test.parquet")`,
    takeaway: 'Training shuffles observations, not individual months between subscribers. It does not define the time split or decide whether overlapping subscriber windows create leakage.',
  },
  demand: {
    title: 'Batch forecast origins with their supplied horizon slots',
    description: 'One row is a store and product at one forecast origin. Its past history and complete requested horizon travel together; observed future units are labels on the horizon during training.',
    preparation: '',
    source: `train = rf.Data("demand/train/*.parquet")
valid = rf.Data("demand/validation/*.parquet")`,
    takeaway: 'File shards can stream without flattening the horizon. A batch size counts store-product observations; the horizon branch separately limits future slots. Keep evaluation labels and available promotions consistent with each forecast origin.',
  },
  credit: {
    title: 'Assemble accounts and inquiries before loading applications',
    description: 'Each row is an application with accounts and inquiries known then. Prepare the joins and the settled default label in the source pipeline, with later evaluation applications kept separate.',
    preparation: '',
    source: `train = rf.Data("credit/applications/train.parquet")
valid = rf.Data("credit/applications/validation.parquet")
test = rf.Data("credit/applications/test.parquet")`,
    takeaway: 'Arrow preserves the account and inquiry collections. A field’s source selects within that prepared structure; it does not join a bureau table or remove post-application updates for you.',
  },
  maintenance: {
    title: 'Scan asset snapshots while preserving their event histories',
    description: 'One row is an asset at an assessment time, with sensor readings and completed work known then. The source dataset contains these nested snapshots, not a flat stream of unrelated sensor points.',
    preparation: '',
    source: `train = rf.Data("maintenance/train/*.parquet")
valid = rf.Data("maintenance/validation/*.parquet")`,
    takeaway: 'The file shards are scanned again for each pass. relflow can stream snapshots, but the application must still bound and order each history and avoid including work performed after the assessment.',
  },
  claims: {
    title: 'Preserve claim, invoice, and line-item boundaries',
    description: 'One row is a policy review containing submitted claims and their invoice evidence. Each claim’s payout and fraud labels remain attached to that claim in the labeled splits.',
    preparation: '',
    source: `train = rf.Data("claims/policy-reviews/train.parquet")
valid = rf.Data("claims/policy-reviews/validation.parquet")`,
    takeaway: 'Do not turn every line item into an independent root row unless you intend to change the learning problem. Streaming the nested observation preserves which provider billed which items and which claim owns the answers.',
  },
};

export const dataModules: Concept = {
  id: 'data-modules',
  title: 'Data modules',
  description: 'Deliver complete observations and separate splits to a model.',
  intro: [
    'A model reads training, validation, test, and prediction observations from the data you hand it. The model schema describes what those observations mean; an rf.Data says where the prepared rows are and how they are read.',
    'Nested Parquet files are the usual starting point. The paths below name files prepared by your application. The explorer describes one processed input observation, with exact values available as YAML; supervised training and evaluation files also contain its answer fields.',
  ],
  principles: [
    {
      title: 'Preprocess before the schema reads',
      text: 'Preprocessors receive eager Polars frames and produce the canonical records used by the schema. Use them for renaming, filtering, and derived values, and your source pipeline for joins and ordering. A field’s source selects within those records; it does not infer joins. A preprocessor sees a chunk of rows at a time.',
    },
    {
      title: 'Stream repeatable sources with a stable schema',
      text: 'Files are read in batches without requiring a full split in memory. Every pass reads its data afresh, so a function that makes records must start over each time it is called. Keep the processed columns consistent across chunks.',
    },
    {
      title: 'Hand data to each method',
      text: 'Fit, validate, test, and predict each take the data they need. An rf.Data holds no model and never changes, so one can go to several methods and several models.',
    },
  ],
  examples: scenarios.map((scenario) => ({
    caseId: scenario.id,
    title: observations[scenario.id].title,
    description: observations[scenario.id].description,
    blocks: [
      {
        label: 'One processed prediction observation',
        lang: 'yaml', records: true,
        code: stringify(scenario.inputs, { indent: 2, lineWidth: 0 }),
        note: 'The enclosing row stays intact. Training and evaluation add the answer fields shown on the Targets page.',
      },
      {
        label: 'Read prepared splits and fit',
        lang: 'python',
        code: `import relflow as rf

${observations[scenario.id].preparation}${observations[scenario.id].source}

model = ${scenario.modelClass}(preset="small"${scenario.id === 'tickets' ? ', preprocess=prepare_ticket' : ''})
model.fit(train, validate=valid, preset="small")`,
        note: scenario.id === 'tickets'
          ? 'Use the selected TicketModel definition. In this source-renaming variant, input files call the product column source_product; the preprocessor produces the illustrated product field.'
          : `Use the selected ${scenario.modelClass} definition. The files are application-supplied; constructing the model starts it untrained.`,
      },
    ],
    takeaway: observations[scenario.id].takeaway,
  })),
  takeaway: 'Prepare meaningful observation boundaries and splits first. Then stream and batch those records through the same schema contract, keeping source preparation separate from learned feature extraction.',
  links: [
    { label: 'Describe the observation with a model tree', href: '/concepts/models/' },
    { label: 'Follow training and learned state', href: '/advanced/training/' },
    { label: 'Find data and processors in the API', href: '/api-map/?section=data' },
    { label: 'Inspect experimental data and controls', href: '/evidence/' },
  ],
};
