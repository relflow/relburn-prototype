# %% [markdown]
# ---
# evidence-id: P031
# title: &question Can an instruction change the calculation?
# description: Answer with the sum, the mean, the smallest or the largest of eight values, whichever is asked for.
# evidence-group: Relational
# evidence-readout:
# - label: The hardest operation
#   metric: &worst [checks, variance explained of the worst operation, value]
#   format: percent
# - label: Without the operation
#   metric: &blind [checks, variance explained with the operation hidden, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record is a list of eight values with an operation, and the model predicts what it gives. Each list
#     comes four times, once for each operation, so the values alone cannot say which answer is wanted. Six values are
#     middling, one is low and one is high, which keeps the four answers apart.
#   note: Every list holds eight values.
#   comparison:
#     kind: Controlled comparison
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of an operation's answers. One is exact, zero is no
#       better than always giving the mean of its answers, and below zero is worse than that.
#     direction: Higher is better, and it cannot be high with the operation hidden
#     domain: [0, 1]
#     conditions:
#     - {label: "The worst of the four, operation given", path: *worst, format: percent}
#     - {label: "The best of the four, operation hidden", path: *blind, format: percent}
# ---
#
# ## Example
#
# ```yaml
# operation: max
# items: [{value: 0.2}, {value: -0.9}, {value: 0.4}, {value: 1.3}, {value: 0.1}]
# answer: 1.3
# ```
#
# ## Comparison
#
# Every operation must be answered well by itself. With the operation hidden, the four requests of a list look the same,
# so they must get the same answer, which is then right for none of them. Reading the items backwards must change
# nothing.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "structure"
# types = []
# conditions = ["missing-inputs", "transformations"]
# ///

import numpy as np
import polars as pl
import relflow as rf

OPERATIONS = {"sum": np.sum, "mean": np.mean, "min": np.min, "max": np.max}


class Item(rf.Branch):
    value = rf.Number


class Request(rf.Model):
    operation = rf.Category
    items = Item(length=8, layers=2)
    answer = rf.Number(predict=True)


def requests(lists, rng):
    rows = []
    for _ in range(lists):
        values = rng.permutation([*rng.uniform(-0.2, 0.6, 6), rng.uniform(-1.3, -0.7), rng.uniform(0.9, 1.7)])
        items = [{"value": value} for value in values]
        rows += [{"operation": name, "items": items, "answer": result(values)} for name, result in OPERATIONS.items()]
    return pl.DataFrame(rows)


def evidence(seed=15):
    rng = np.random.default_rng(seed)
    train, test = requests(768, rng), requests(256, rng)
    model = Request(width=64, heads=4, layers=2)
    model.fit(train, epochs=66, batch_size=128, learning_rate=0.001, seed=seed)

    def said(rows):
        return model.predict(rows)["answer"].struct["value"].to_numpy()

    def explained(answers):
        """The share of the variance explained for each operation by itself."""
        rows = test.with_columns(off=pl.Series((answers - test["answer"].to_numpy()) ** 2))
        return (
            rows.group_by("operation").agg(share=1 - pl.col("off").mean() / pl.col("answer").var())["share"].to_numpy()
        )

    plain, blind = said(test), said(test.with_columns(operation=pl.lit(None, pl.String)))
    yield "variance explained of the worst operation", explained(plain).min(), ">", 0.9
    yield "variance explained with the operation hidden", explained(blind).max(), "<", 0.5
    backwards = said(test.with_columns(pl.col("items").list.reverse()))
    yield "movement of lists read backwards", np.abs(backwards - plain).mean() / test["answer"].std(), "<", 0.05
    yield (
        "spread of a list's four answers with the operation hidden",
        np.ptp(blind.reshape(-1, 4), axis=1).max(),
        "<",
        1e-5,
    )
