import type { Value } from '../lib/values/types';
import type { Dataset } from '../lib/datasets/types';

export interface TypeExample {
  id: string;
  label: string;
  summary: string;
  title: string;
  description: string;
  dataset: Dataset;
  schema: string;
  inputs: Record<string, Value>;
  answers: Record<string, Value>;
  answerNote?: string;
  /** One illustrative row from model.predict(...). */
  output: Record<string, Value>;
  outputNote: string;
  takeaway: string;
}

/** One target's answer as predict returns it. `present` is how likely there is a value at all. */
export function prediction(answer: Value): Record<string, Value> {
  const present = 0.96;
  if (answer === null || typeof answer !== 'object') return { value: answer, present };
  if (Array.isArray(answer))
    return answer.every((item) => typeof item === 'number') && answer.length
      ? { value: answer, present }
      : { members: answer, present };
  // A Boolean's value is its likelier answer.
  const value = 'value' in answer ? answer.value : Number(answer.probability) >= 0.5;
  return { value, ...answer, present };
}

