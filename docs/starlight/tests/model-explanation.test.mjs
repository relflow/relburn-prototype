import assert from 'node:assert/strict';
import test from 'node:test';
import { explainerByCase, explainerCases } from '../src/data/model-explainer.ts';
import { explain, outputAddress } from '../src/lib/model-explainer/explanation.ts';
import { flatten } from '../src/lib/model-explainer/schema.ts';

test('prediction addresses preserve root targets, repeated forecast slots, and claim targets', () => {
  const expected = {
    tickets: ['escalated.probability', 'hours_to_resolve.value'],
    churn: ['churn_90d.probability', 'retained_revenue_90d.value'],
    demand: ['horizon[i].units_sold.value', 'horizon[i].stockout.probability'],
    credit: ['default_12m.probability', 'loss_12m.value'],
    maintenance: ['failure_30d.probability', 'repair_cost_30d.value'],
    claims: ['claims[i].paid_amount.value', 'claims[i].is_fraudulent.probability'],
  };
  for (const model of explainerCases) {
    const full = model.stages.at(-1);
    const nodes = flatten(full.nodes);
    assert.deepEqual(
      nodes
        .filter((node) => node.target)
        .map((node) => explain(node, full, model.modelClass).address),
      expected[model.id],
    );
    for (const node of nodes.filter((node) => !node.target))
      assert.equal(
        explain(node, full, model.modelClass).address,
        '',
        `${model.id}${node.path}: context does not invent a prediction output`,
      );
  }
});

test('deep output addresses retain each repeated ancestor rather than flattening to slash keys', () => {
  const full = explainerByCase.claims.stages.at(-1);
  const item = flatten(full.nodes).find(
    (node) => node.path === '/claims/invoices/line_items/amount',
  );
  assert.ok(item);
  assert.equal(outputAddress(item, full.nodes), 'claims[i].invoices[j].line_items[k].amount.value');
});

test('new training-label requirements survive inspection and unsupported heads fail closed', () => {
  for (const model of explainerCases) {
    const full = model.stages.at(-1);
    for (const node of flatten(full.nodes).filter((node) => node.added)) {
      assert.ok(explain(node, full, model.modelClass).requirement);
    }
  }
  const full = explainerByCase.tickets.stages.at(-1);
  const field = flatten(full.nodes).find((node) => node.type === 'Category');
  assert.throws(
    () => explain({ ...field, target: true }, full, 'TicketModel'),
    /verified target explanation/,
  );
});
