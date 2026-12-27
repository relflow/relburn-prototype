# %% [markdown]
# ---
# evidence-id: P128
# title: &question Does a target learn as well from half its answers?
# description: Learn two results of every replicate in a list, one of which loses half its answers while training.
# evidence-group: Masking
# evidence-readout:
# - {label: Half its answers, metric: &half [checks, variance explained from half the answers, value], format: percent}
# - {label: All of its answers, metric: &all [checks, variance explained from all answers, value], format: percent}
# evidence-review:
#   question: *question
#   modeling: Each record holds a reference and one to four replicates, some of them null, and every replicate predicts
#     two results, twice the reference and its negative. Half the answers of the second are dropped at random in every
#     training batch, by `ablate=0.5` on the field.
#   note: The answers come from the reference in the record above, so nothing in the list itself tells them.
#   comparison:
#     kind: Controlled comparison
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of a result. Zero is no better than its mean.
#     direction: Higher is better, but for the last
#     domain: [-1, 1]
#     conditions:
#     - {label: The result with half its answers, path: *half, format: percent}
#     - {label: The result with all of them, path: *all, format: percent}
#     - label: Half its answers and another reference
#       path: [checks, variance explained with another reference, value]
#       format: percent
# ---
#
# ## Example
#
# ```yaml
# reference: 0.4
# replicates: [{doubled: 0.8, inverted: -0.4}, null, {doubled: 0.8, inverted: -0.4}]
# ```
#
# ## Comparison
#
# Both results must be learned, and be wrong once a record gets the reference of another. A null replicate must get no
# answer, and every other exactly one.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "training"
# types = ["Number"]
# conditions = ["missing-inputs", "changed-associations", "varying-collections"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Replicates(rf.Model):
    reference = rf.Number
    replicates = rf.Branch(length=4, doubled=rf.Number(predict=True), inverted=rf.Number(predict=True, ablate=0.5))


def records(count, rng):
    rows = []
    for reference in rng.uniform(-1, 1, count):
        there = [True, *(rng.random(rng.integers(4)) > 0.1)]
        answers = {"doubled": 2 * reference, "inverted": -reference}
        rows.append({"reference": reference, "replicates": [answers if one else None for one in there]})
    return pl.DataFrame(rows)


def evidence(seed=12701):
    rng = np.random.default_rng(seed)
    train, test = records(2048, rng), records(1024, rng)
    model = Replicates(width=32, heads=2)
    model.fit(train, epochs=10, batch_size=32, learning_rate=0.002, seed=seed)

    truth, there = test["replicates"].explode().struct, test["replicates"].explode().is_not_null()

    def explained(name, rows=test):
        said = model.predict(rows)["replicates"].explode().struct[name].struct["value"].filter(there).to_numpy()
        actual = truth[name].filter(there).to_numpy()
        return 1 - np.mean((said - actual) ** 2) / actual.var()

    yield "variance explained from half the answers", explained("inverted"), ">", 0.94
    yield "variance explained from all answers", explained("doubled"), ">", 0.94
    other = test.with_columns(pl.col("reference").shuffle(seed))
    yield "variance explained with another reference", explained("inverted", other), "<", 0.2
    answered = model.predict(test)["replicates"].explode().is_not_null()
    yield "replicates with an answer too many or too few", (answered != there).sum(), "<", 1
