import type { Value, ValueNotes } from './types';

export interface Candidate {
  value: Value;
  probability: number;
}

export type PredictionView =
  | { kind: 'scalar'; value: Value }
  | { kind: 'probability'; probability: number }
  | { kind: 'category'; value: Value; probability: number; candidates: Candidate[] }
  | { kind: 'memberships'; candidates: Candidate[] }
  | { kind: 'vector'; values: number[] }
  | { kind: 'empty' }
  | { kind: 'structured' };

export interface ValueNodeData {
  id: string;
  name: string;
  field?: string;
  context?: string;
  note?: string;
  kind: 'record' | 'list' | 'value' | 'prediction';
  value?: Value;
  children: ValueNodeData[];
  view?: PredictionView;
  returned?: ValueNodeData[];
}

interface TreeOptions {
  id: string;
  predictions?: boolean;
  inputs?: Record<string, Value>;
  notes?: ValueNotes;
}

function record(value: Value | undefined): value is Record<string, Value> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function probability(value: Value | undefined): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1;
}

function candidate(value: Value): value is Record<string, Value> & Candidate {
  return record(value) && 'value' in value && probability(value.probability);
}

/** Recognize only the public answers; unknown outputs retain their full value tree. */
export function predictionView(answer: Record<string, Value>): PredictionView {
  if (Array.isArray(answer.members)) {
    if (!answer.members.length) return { kind: 'empty' };
    if (answer.members.every(candidate))
      return { kind: 'memberships', candidates: answer.members as Candidate[] };
    return { kind: 'structured' };
  }
  const { value } = answer;
  if (probability(answer.probability)) {
    if (typeof value === 'boolean') return { kind: 'probability', probability: answer.probability };
    if (answer.top !== undefined && (!Array.isArray(answer.top) || !answer.top.every(candidate)))
      return { kind: 'structured' };
    return {
      kind: 'category',
      value,
      probability: answer.probability,
      candidates: (answer.top as Candidate[]) || [],
    };
  }
  if (value === null || typeof value !== 'object') return { kind: 'scalar', value };
  if (
    Array.isArray(value) &&
    value.length &&
    value.every((item) => typeof item === 'number' && Number.isFinite(item))
  )
    return { kind: 'vector', values: value as number[] };
  return { kind: 'structured' };
}

/** What a target returns: how likely there is a value at all, beside the value or a Set's members. */
function answered(value: Value): value is Record<string, Value> {
  return record(value) && probability(value.present) && ('value' in value || 'members' in value);
}

/** Strings stay quoted so decoded codes, empty strings, booleans, and null are distinct. */
export function formatValue(value: Value): string {
  return JSON.stringify(value);
}

export function percent(value: number): string {
  return `${Number((value * 100).toFixed(4))}%`;
}

/** Per-vector relative magnitudes describe coordinates, never prediction uncertainty. */
export function magnitudes(values: readonly number[]): number[] {
  let largest = 0;
  for (const value of values) largest = Math.max(largest, Math.abs(value));
  return values.map((value) => (largest ? (Math.abs(value) / largest) * 100 : 0));
}

/** A lossless display projection; the original values are never normalized or mutated. */
export function tree(value: Value, options: TreeOptions): ValueNodeData {
  if (!options.id || /\s/.test(options.id))
    throw new Error('ValueTree needs a page-unique id without whitespace.');
  let ordinal = 0;
  function visit(
    current: Value,
    name: string,
    path: (string | number)[],
    input?: Value,
    raw = false,
  ): ValueNodeData {
    const node: ValueNodeData = {
      id: `${options.id}-node-${ordinal++}`,
      name,
      kind: 'value',
      value: current,
      children: [],
      note: options.notes?.[
        path.map((part) => `/${String(part).replaceAll('~', '~0').replaceAll('/', '~1')}`).join('')
      ],
    };
    const part = path.at(-1);
    if (typeof part === 'string' && part !== 'embedding') node.field = part;
    if (typeof part === 'number' && record(input)) {
      const context = Object.entries(input)
        .filter(([, value]) => value !== null && typeof value !== 'object')
        .slice(0, 2);
      if (context.length)
        node.context = context.map(([key, value]) => `${key}: ${formatValue(value)}`).join(' · ');
    }
    if (!raw && options.predictions && answered(current)) {
      node.kind = 'prediction';
      node.view = predictionView(current);
      node.returned = Object.entries(current).map(([key, child]) =>
        visit(child, key, [...path, key], undefined, true),
      );
      return node;
    }
    if (Array.isArray(current)) {
      node.kind = 'list';
      node.children = current.map((child, index) =>
        visit(
          child,
          `[${index}]`,
          [...path, index],
          Array.isArray(input) ? input[index] : undefined,
          raw,
        ),
      );
    } else if (record(current)) {
      node.kind = 'record';
      node.children = Object.entries(current).map(([key, child]) => {
        return visit(child, key, [...path, key], record(input) ? input[key] : undefined, raw);
      });
    }
    return node;
  }
  return visit(value, 'row', [], options.inputs);
}
