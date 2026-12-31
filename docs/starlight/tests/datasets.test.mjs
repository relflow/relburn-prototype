import assert from 'node:assert/strict';
import test from 'node:test';
import { layout } from '../src/lib/datasets/types.ts';

function graph(ids, relations = []) {
  return {
    id: 'layout-fixture',
    label: 'Relationships',
    observation: 'One graph.',
    description: 'A static layout fixture.',
    entities: ids.map((id) => ({
      id,
      name: id,
      description: id,
      columns: [{ name: 'id', type: 'string', description: 'Source key.' }],
    })),
    relations: relations.map(([from, to]) => ({
      from,
      to,
      description: `${from} relates to ${to}.`,
    })),
  };
}

test('a shared child, cycle, and disconnected table are each rendered exactly once', () => {
  const dataset = graph(
    ['root', 'left', 'right', 'shared', 'cycle-a', 'cycle-b', 'standalone'],
    [
      ['root', 'left'],
      ['root', 'right'],
      ['left', 'shared'],
      ['right', 'shared'],
      ['cycle-a', 'cycle-b'],
      ['cycle-b', 'cycle-a'],
    ],
  );
  const actual = layout(dataset)
    .flat()
    .map((entity) => entity.id);
  assert.equal(actual.length, dataset.entities.length);
  assert.equal(new Set(actual).size, dataset.entities.length);
  assert.deepEqual([...actual].sort(), dataset.entities.map((entity) => entity.id).sort());
});

test('bad relation endpoints and duplicate entity IDs fail before a diagram can omit data', () => {
  assert.throws(() => layout(graph(['root'], [['root', 'missing']])), /unknown entity/);
  assert.throws(() => layout(graph(['root'], [['missing', 'root']])), /unknown entity/);
  assert.throws(() => layout(graph(['root', 'root'])), /unique entity IDs/);
  assert.throws(() => layout(graph([])), /at least one entity/);
});

test('relation column anchors must exist on the specified entity', () => {
  for (const anchor of ['fromColumn', 'toColumn']) {
    const dataset = graph(['root', 'child'], [['root', 'child']]);
    dataset.relations[0][anchor] = 'missing';
    assert.throws(() => layout(dataset), /unknown column/);
    dataset.relations[0][anchor] = 'id';
    assert.equal(layout(dataset).flat().length, 2);
  }
});
