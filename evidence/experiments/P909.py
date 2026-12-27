# %% [markdown]
# ---
# evidence-id: P909
# title: &question Does a profile see embeddings turn, grow and shift?
# description: Change the embeddings of a new batch in three ways, and compare each profile with the usual one.
# evidence-group: Profile
# evidence-readout:
# - {label: Turned, metric: &turned [checks, score of embeddings turned by 45 degrees, value], format: number}
# - {label: Longer, metric: &longer [checks, score of embeddings three tenths longer, value], format: number}
# - label: Shifted
#   metric: &shifted [checks, score of embeddings shifted where they are narrowest, value]
#   format: number
# evidence-review:
#   question: *question
#   modeling: Each record holds an embedding of 16 numbers, eight times as wide in the first as in the last. In 10,000
#     records it is turned by 45 degrees between those two, or longer by three tenths, or shifted by one standard
#     deviation of the last. Their profile is compared with that of 10,000 usual records.
#   note: Nothing is trained. A score of 0.1 is the line for a move that matters. A turn moves neither the mean nor the
#     length.
#   comparison:
#     kind: Recorded conditions
#     metric: Drift score
#     definition: How far the embeddings moved from one profile to another, from 0 for nothing to 1 for nothing in
#       common, less what sampling alone gives.
#     direction: Higher is better for a move, and lower where nothing moved
#     conditions:
#     - {label: Turned by 45 degrees, path: *turned, format: number}
#     - {label: Three tenths longer, path: *longer, format: number}
#     - {label: Shifted by one standard deviation, path: *shifted, format: number}
#     - {label: Nothing moved, path: [checks, score when nothing moved, value], format: number}
# ---
#
# ## Example
#
# ```yaml
# embedding: [1.62, -0.41, 0.88, 0.12, -0.36]
# late: false
# ```
#
# ## Comparison
#
# Every score is against the same profile of usual records. Each move must score over 0.1, and a fresh sample of usual
# records under half of that.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Vector"]
# conditions = ["transformations", "fresh-records"]
# ///

import numpy as np
import polars as pl
import relflow as rf

WIDTHS = np.geomspace(2.0, 0.25, 16)


class Record(rf.Model):
    embedding = rf.Vector(size=16)
    late = rf.Boolean(predict=True)


def records(rng, turn=0.0, longer=1.0, shift=0.0, count=10_000):
    embedding = rng.normal(size=(count, 16)) * WIDTHS * longer
    cosine, sine = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    embedding[:, [0, 15]] = embedding[:, [0, 15]] @ np.array([[cosine, sine], [-sine, cosine]])
    embedding[:, 15] += shift * WIDTHS[15]
    return pl.DataFrame({"embedding": embedding, "late": rng.random(count) < 0.5})


def evidence(seed=90901):
    rng = np.random.default_rng(seed)
    usual = Record().profile(records(rng))

    def score(**moved):
        found = Record().profile(records(rng, **moved)).drift(usual)
        return found.filter(field="/embedding", part="values")["score"].item()

    yield "score of embeddings turned by 45 degrees", score(turn=45), ">", 0.1
    yield "score of embeddings three tenths longer", score(longer=1.3), ">", 0.1
    yield "score of embeddings shifted where they are narrowest", score(shift=1.0), ">", 0.1
    yield "score when nothing moved", score(), "<", 0.05
