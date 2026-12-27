# %% [markdown]
# ---
# evidence-id: P053
# title: &question Can it do without a list that is sometimes gone, and use it when it is there?
# description: Train with whole histories dropped half the time, then answer with a history, without one and with a
#   wrong one.
# evidence-group: Masking
# evidence-readout:
# - {label: With its history, metric: &full [checks, error with its history, value], format: error}
# - {label: Without a history, metric: &none [checks, error without a history, value], format: error}
# evidence-review:
#   question: *question
#   modeling: Each record has an offset and a history of one to four readings that are all the same, and the model
#     predicts the sum of the offset and the reading. While training, half the histories are dropped whole, by
#     `ablate=0.5` on the branch, so the model learns both to use a history and to go by the offset alone.
#   note: Without the history the best answer is the offset, since readings are as often above zero as below.
#   comparison:
#     kind: Controlled comparison
#     metric: Error, in standard deviations of the sums
#     definition: The root of the mean squared error over the standard deviation of the sums. The offset alone leaves
#       0.71.
#     direction: Lower is better with its history, and 0.71 is best without
#     conditions:
#     - {label: With its history, path: *full, format: number}
#     - {label: Without a history, path: *none, format: number}
#     - label: With another record's history
#       path: [checks, error with the history of another record, value]
#       format: number
# ---
#
# ## Example
#
# ```yaml
# offset: 0.3
# history: [{reading: -0.8}, {reading: -0.8}]
# total: -0.5
# ```
#
# ## Comparison
#
# The same records are asked about with their history, with an empty one, and with that of another record, which must
# make the answers worse than having none.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Number"]
# conditions = ["missing-inputs", "changed-associations", "varying-collections"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Total(rf.Model):
    offset = rf.Number
    history = rf.Branch(length=4, ablate=0.5, reading=rf.Number)
    total = rf.Number(predict=True)


def records(count, rng):
    offset, reading = rng.uniform(-1, 1, (2, count))
    history = [[{"reading": each}] * many for each, many in zip(reading, rng.integers(1, 5, count), strict=True)]
    return pl.DataFrame({"offset": offset, "history": history, "total": offset + reading})


def evidence(seed=5301):
    rng = np.random.default_rng(seed)
    train, test = records(4096, rng), records(2048, rng)
    model = Total(width=64, heads=2)
    model.fit(train, epochs=10, learning_rate=0.002, seed=seed)

    def error(rows, truth="total"):
        said = model.predict(rows)["total"].struct["value"].to_numpy()
        return np.sqrt(np.mean((said - test[truth].to_numpy()) ** 2)) / test["total"].std()

    without = test.with_columns(pl.col("history").list.head(0))
    yield "error with its history", error(test), "<", 0.2
    yield "error without a history", error(without), "<", 0.75
    yield "distance from the offset without a history", error(without, "offset"), "<", 0.15
    yield (
        "error with the history of another record",
        error(test.with_columns(pl.col("history").shuffle(seed))),
        ">",
        0.85,
    )
