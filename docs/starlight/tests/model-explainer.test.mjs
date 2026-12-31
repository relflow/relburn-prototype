import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { flatten, parseSchema } from '../src/lib/model-explainer/schema.ts';

const originals = JSON.parse(
  readFileSync(new URL('../src/data/use-cases.json', import.meta.url), 'utf8'),
);

test('every use case has a schema that the model diagrams can read', () => {
  assert.equal(originals.length, 6);
  for (const original of originals) {
    const parsed = parseSchema(original.code);
    const nodes = flatten(parsed.nodes);
    assert.equal(new Set(nodes.map(({ path }) => path)).size, nodes.length, original.id);
    assert.ok(
      nodes.some(({ target }) => target),
      `${original.id}: a model has a target`,
    );
  }
});

test('literal string contents cannot create a target', () => {
  const source = `import relflow as rf


class Item(rf.Branch):
    """One supplied item."""

    label = rf.Enum("predict=True", "ordinary")


class Example(rf.Model):
    """An observation with item context."""

    items = Item(length=8, overflow="tail")
    result = rf.Boolean(predict=True)


model = Example(preset="small")`;
  const parsed = parseSchema(source);
  assert.deepEqual(
    flatten(parsed.nodes)
      .filter(({ target }) => target)
      .map(({ path }) => path),
    ['/result'],
  );
});

test('unsupported class bodies, recursive branches, and unknown references fail instead of omitting nodes', () => {
  const source = originals[0].code;
  for (const malformed of [
    source.replace('    product = rf.Category', '    product: str'),
    source.replace('    product = rf.Category', '    product = make_field()'),
    source.replace('messages = TicketMessage(', 'messages = UnknownBranch('),
    source.replace('body = rf.Text', 'body = rf.Text(option=custom())'),
    source.replace('body = rf.Text', 'body = TicketMessage'),
    source.replace(
      '    product = rf.Category',
      '    product = rf.Category\n    product = rf.Number',
    ),
  ])
    assert.throws(() => parseSchema(malformed), /Schema|schema|branch/);
});
