import type { Value } from '../../lib/values/types';
import type { CaseId } from './types';

/** One target's answer as predict returns it. `present` is how likely there is a value at all. */
function prediction(answer: number | { probability: number }): Record<string, Value> {
  const present = 0.96;
  if (typeof answer === 'number') return { value: answer, present };
  // A Boolean's value is its likelier answer.
  return { value: answer.probability >= 0.5, ...answer, present };
}

/** One illustrative row of model.predict(...) for each use case. */
export const predictions: Record<CaseId, Record<string, Value>> = {
  tickets: {
    escalated: prediction({ probability: 0.28 }),
    hours_to_resolve: prediction(7.5),
  },
  churn: { churn_90d: prediction({ probability: 0.64 }) },
  demand: {
    horizon: [{ units_sold: prediction(23.5) }, { units_sold: prediction(18.2) }],
  },
  credit: { default_12m: prediction({ probability: 0.08 }) },
  maintenance: { failure_30d: prediction({ probability: 0.12 }) },
  claims: {
    claims: [
      {
        paid_amount: prediction(890),
        is_fraudulent: prediction({ probability: 0.06 }),
      },
    ],
  },
};
