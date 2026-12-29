import type { Value, ValueNotes } from '../../lib/values/types';

interface Output {
  value: Record<string, Value>;
  notes: ValueNotes;
}

const present = 0.96;
const sharedNotes = {
  '/answer': 'The field is named answer here; predictions use your schema’s actual field names.',
  '/answer/present': 'The probability that there is a value at all, not answer confidence.',
};

/** What predict returns for one target, independent of any dataset or application scenario. */
function decoded(content: Record<string, Value>, note: string, more: ValueNotes = {}): Output {
  const [first] = Object.keys(content);
  return {
    value: { answer: { ...content, present } },
    notes: { ...sharedNotes, [`/answer/${first}`]: note, ...more },
  };
}

/** Illustrative output shapes, not measurements or results from executed models. */
export const outputs = {
  number: decoded(
    { value: 42.5 },
    'A number in the training labels’ original units. With a hurdle, cleared stands beside it: the probability that the number is none of the hurdle’s values.',
  ),
  vector: decoded(
    { value: [0.12, -0.34, 0.08] },
    'A fixed-width numeric vector matching size=3; coordinates are not probabilities.',
  ),
  coordinates: decoded(
    { value: [40.7128, -74.006] },
    'A latitude and longitude pair in degrees, in that order.',
  ),
  ordinal: decoded(
    { value: 'medium' },
    'A declared ordered label, preserving its scalar type. With no declared labels, value is an integer rank. No label probability is returned.',
  ),
  category: decoded(
    {
      value: 'label_a',
      probability: 0.72,
      top: [
        { value: 'label_a', probability: 0.72 },
        { value: 'label_b', probability: 0.18 },
      ],
    },
    'The likeliest label, in the type of its column.',
    { '/answer/top': 'With top=2. Without top, a prediction has no such field.' },
  ),
  boolean: decoded(
    { value: true, probability: 0.82 },
    'The likelier answer.',
    {
      '/answer/probability':
        'Probability of True, whichever answer is likelier; apply your decision threshold separately.',
    },
  ),
  enum: decoded(
    {
      value: 'low',
      probability: 0.72,
      top: [
        { value: 'low', probability: 0.72 },
        { value: 'high', probability: 0.28 },
      ],
    },
    'A label from Enum("low", "high"), in the type it was declared in.',
    { '/answer/top': 'With top=2. Without top, a prediction has no such field.' },
  ),
  set: decoded(
    {
      members: [
        { value: 'label_a', probability: 0.86 },
        { value: 'label_b', probability: 0.64 },
      ],
    },
    'Independent membership probabilities. threshold filters returned labels; an empty result is [].',
  ),
  duration: decoded(
    { value: 3.5 },
    'Elapsed time in the configured granularity, for example days; not a timestamp or formatted duration.',
  ),
} satisfies Record<string, Output>;
