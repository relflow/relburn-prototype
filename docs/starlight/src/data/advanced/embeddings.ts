import { scenarios } from '../concepts/scenarios';
import type { CaseId, Concept } from '../concepts/types';

const context: Record<CaseId, { title: string; description: string; retain: string }> = {
  tickets: { title: 'Represent a ticket and its conversation', description: 'Train on escalation and resolution time, then export the learned representation of the same ticket observations.', retain: 'ticket_id' },
  churn: { title: 'Represent a subscriber using both histories', description: 'The churn objective trains context shared by account details, monthly usage, and support history. Export a representation from that fitted model.', retain: 'subscriber_id' },
  demand: { title: 'Represent a store-product forecast origin', description: 'Learn the per-week sales targets, then export context for the store, product, history, and supplied horizon at that forecast origin.', retain: 'series_id' },
  credit: { title: 'Represent an application at assessment', description: 'The default objective trains from the application and its supplied account and inquiry snapshots. Export that model’s application-level context.', retain: 'application_id' },
  maintenance: { title: 'Represent an asset assessment', description: 'Train from failure outcomes using the sensor and maintenance histories known at each cutoff, then export the asset’s context.', retain: 'asset_id' },
  claims: { title: 'Represent a policy review and its claim context', description: 'The per-claim payout and fraud objectives train from nested invoices and line items. An embedding represents the supplied policy review.', retain: 'policy_id' },
};

export const embeddings: Concept = {
  id: 'embeddings', title: 'Embeddings',
  description: 'Export learned representations while preserving observation identity and model provenance.',
  intro: [
    'Relflow models allow users to set embed=True to export learned representations from a fitted model. Export context for a complete observation, then evaluate those vectors for your downstream purposes.',
    'Representations are returned separately from target predictions. Use them for a downstream experiment such as retrieval or another model, and evaluate that use explicitly: a useful supervised target does not automatically establish semantically meaningful distances between embeddings.',
  ],
  examples: scenarios.map((scenario) => ({
    caseId: scenario.id,
    title: context[scenario.id].title,
    description: context[scenario.id].description,
    blocks: [
      {
        label: 'Train the model and request its representation', lang: 'python' as const,
        code: `import polars as pl
import relflow as rf

# Use the complete ${scenario.modelClass} class schema below.
# inputs holds the matching known records without target answers.
model = ${scenario.modelClass}(preset="small", embed=True)
model.fit("${scenario.id}/train.parquet", batch_size=128, epochs=20)
outputs: pl.DataFrame = model.predict(inputs)
representations: pl.Series = outputs["embedding"]`,
        note: 'The constructor creates an untrained model. The existing supervised targets provide its objectives; embed=True adds an output request without adding another loss. Every vector is as wide as the model.',
      },
      {
        label: 'Keep each vector with its source row', lang: 'python' as const,
        code: `outputs = model.predict(inputs, retain=["${context[scenario.id].retain}"])
vectors = outputs.select("${context[scenario.id].retain}", "embedding")`,
        note: `Supply ${context[scenario.id].retain} beside the inputs; the model does not read it. Do not treat record order alone as a stable join key. Vector coordinates are returned values, not probabilities or human-named features.`,
      },
      {
        label: 'Ask a model that was trained without it', lang: 'python' as const,
        code: `# model is fitted and no model operation is active.
with model.override(rf.get("/"), embed=True):
    outputs: pl.DataFrame = model.predict(inputs)`,
        note: 'An embedding needs no training of its own. The temporary schema setting is restored on exit; model.update(rf.get("/"), embed=True) keeps it.',
      },
    ],
    takeaway: 'Record the model artifact and the observation’s identifier alongside downstream vectors. Rebuild or re-evaluate the downstream representation set when those assumptions change.',
  })),
  principles: [
    { title: 'Output selection is separate from an objective', text: 'predict=True makes a field a supervised target. embed=True only requests a representation in the output; it adds no loss. A target-free model can export representations, but creating that output alone provides no learning objective.' },
    { title: 'Preserve the observation’s key', text: 'Each output row belongs to one input row. Retain the identifier that your application knows it by in the same call, so that a vector never travels without it.' },
    { title: 'Outputs determine how many vectors appear', text: 'A model reduces each observation to one vector by default. With outputs=4 it keeps four, and each row of the embedding column holds all of them, in the same order for every observation.' },
    { title: 'Keep the representation space tied to its model', text: 'Further training, schema mutations, vocabulary changes, and normalization changes can alter representations. Independent model instances need not share a coordinate space. Version the model and data preparation used to create an index or train a downstream model.' },
  ],
  takeaway: 'Export context from a trained model, keep it with its observation, and measure the downstream use of those representations independently.',
  links: [
    { label: 'Read target predictions', href: '/concepts/runtime/' },
    { label: 'Mutate output selection', href: '/advanced/mutations/' },
    { label: 'Save model state', href: '/advanced/checkpoints-and-state/' },
    { label: 'Prepare and load data', href: '/advanced/data-modules/' },
  ],
};
