import { datasets } from './datasets.ts';
import type { CaseId } from './concepts/types';
import type { Dataset } from '../lib/datasets/types';

/** Collection names in the canonical class schemas, keyed by child entity. */
const collections: Record<CaseId, Record<string, string>> = {
  tickets: { message: 'messages' },
  churn: { monthly_usage: 'monthly_usage', support_ticket: 'support_tickets' },
  demand: { sales_week: 'history', forecast_week: 'horizon' },
  credit: { account: 'accounts', inquiry: 'inquiries' },
  maintenance: { sensor_reading: 'sensor_readings', work_order: 'work_orders' },
  claims: { claim: 'claims', invoice: 'invoices', line_item: 'line_items' },
};

/** Reuse field meanings while showing the nested records consumed by the examples. */
export const observationDatasets = Object.fromEntries(datasets.map((dataset) => {
  const names = collections[dataset.id as CaseId];
  const observation: Dataset = {
    ...dataset,
    id: `${dataset.id}-observation`,
    entities: dataset.entities.map((entity) => ({
      ...entity,
      columns: [
        ...entity.columns.filter((column) => column.role !== 'key' && column.role !== 'reference'),
        ...dataset.relations.filter((relation) => relation.from === entity.id).map((relation) => ({
          name: names[relation.to], type: 'records[]', role: 'collection' as const,
          description: dataset.entities.find((item) => item.id === relation.to)!.description,
        })),
      ],
    })),
    relations: dataset.relations.map((relation) => ({ from: relation.from, to: relation.to, fromColumn: names[relation.to], description: relation.description })),
  };
  return [dataset.id, observation];
})) as Record<CaseId, Dataset>;
