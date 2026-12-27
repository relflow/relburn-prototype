# %% [markdown]
# ---
# evidence-id: P905
# title: &question Can a drift score tell a move from chance when labels are many?
# description: Compare fresh samples of 10 to 100,000 codes in 1,000 to 100,000 rows, then move the codes.
# evidence-group: Profile
# evidence-readout:
# - {label: Fresh samples, metric: &fresh [checks, largest score between fresh samples, value], format: number}
# - label: The top code more common
#   metric: &top [checks, score of a top code at 30% of the rows, value]
#   format: number
# evidence-review:
#   question: *question
#   modeling: Codes are drawn by Zipf's law, so that a few are common and most are rare. With 100,000 codes, two samples
#     of the same codes share few of the rare ones and look far apart. The score takes off what sampling alone gives.
#   note: Nothing is trained. A score of 0.1 is the line for a move that matters.
#   comparison:
#     kind: Recorded conditions
#     metric: Drift score
#     definition: How far the codes moved from one profile to another, from 0 for nothing to 1 for nothing in common,
#       less what sampling alone gives. The distance is the same before that is taken off.
#     direction: Lower is better for fresh samples, and higher for a move
#     conditions:
#     - label: "Fresh samples, their distance"
#       path: [checks, largest distance between fresh samples, value]
#       format: number
#     - {label: "Fresh samples, their score", path: *fresh, format: number}
#     - {label: "The top code from 13% to 30%", path: *top, format: number}
#     - label: "A third of the rows with new codes"
#       path: [checks, score of new codes in a third of the rows, value]
#       format: number
# ---
#
# ## Example
#
# ```yaml
# code: c4711
# answer: 0.3
# ```
#
# ## Comparison
#
# Fresh samples are compared for every count of codes and rows, and the worst of them counts. The moves are made where
# codes are hardest to tell apart, with 100,000 of them in 100,000 rows.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Category"]
# conditions = ["noise", "fresh-records", "unseen-values"]
# ///

import itertools

import numpy as np
import polars as pl
import relflow as rf


class Coded(rf.Model):
    code = rf.Category
    answer = rf.Number(predict=True)


def evidence(seed=90501):
    rng = np.random.default_rng(seed)

    def profile(codes, rows, top=None, new=0.0):
        share = np.arange(1, codes + 1) ** -1.1
        share[0] = share[0] if top is None else share[1:].sum() * top / (1 - top)
        code = rng.choice(codes, rows, p=share / share.sum())
        code = np.where(rng.random(rows) < new, code + codes, code)
        return Coded().profile(pl.DataFrame({"code": code, "answer": rng.normal(size=rows)}))

    def drift(one, other):
        """The score of the codes, and their distance before what sampling gives is taken off."""
        found = one.drift(other).row(
            by_predicate=(pl.col("field") == "/code") & (pl.col("part") == "values"), named=True
        )
        return found["score"], {each["name"]: each["value"] for each in found["measures"]}["js"]

    sizes = itertools.product((10, 1_000, 100_000), (1_000, 10_000, 100_000))
    scores, distances = zip(*(drift(profile(*size), profile(*size)) for size in sizes), strict=True)
    yield "largest score between fresh samples", max(scores), "<", 0.1
    yield "largest distance between fresh samples", max(distances), ">", 0.1
    usual = profile(100_000, 100_000)
    yield "score of a top code at 30% of the rows", drift(profile(100_000, 100_000, top=0.3), usual)[0], ">", 0.1
    yield "score of new codes in a third of the rows", drift(profile(100_000, 100_000, new=1 / 3), usual)[0], ">", 0.1
