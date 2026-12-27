# %% [markdown]
# ---
# evidence-id: P014
# title: &question Does each value in a list keep its own weight?
# description: Predict the sum of every value times its own weight, then hand the weights round.
# evidence-group: Aggregation
# evidence-readout:
# - {label: New lists, metric: &new [checks, variance explained on new lists, value], format: percent}
# - label: Weights handed round
#   metric: &round [checks, variance explained once the weights are handed round, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record is a list of six items, each with a value between -1 and 1 and a weight between 0.15 and 1.5,
#     and the model predicts the sum of every value times its own weight.
#   note: Every list holds six items.
#   comparison:
#     kind: Controlled comparison
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the totals. One is exact, and zero is no better
#       than answering with their mean.
#     direction: Higher is better for new lists, and lower once the weights are handed round
#     domain: [0, 1]
#     conditions:
#     - {label: New lists, path: *new, format: percent}
#     - {label: The same lists with their weights handed round, path: *round, format: percent}
# ---
#
# ## Example
#
# ```yaml
# items:
# - {value: 0.5, weight: 1.0}
# - {value: -0.4, weight: 0.5}
# - {value: 0.8, weight: 0.25}
# - {value: -0.6, weight: 1.5}
# - {value: 0.1, weight: 1.0}
# - {value: 0.9, weight: 1.0}
# total: 0.6
# ```
#
# ## Comparison
#
# Handing the weights round keeps every number and changes the answer, so the model must then be wrong. What it still
# gets right comes from the values alone. The order of whole items must hardly matter, and weights 0.75 times as large
# must give answers 0.75 times as large.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "computation"
# types = ["Number"]
# conditions = ["changed-associations", "transformations"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Item(rf.Branch):
    value = rf.Number
    weight = rf.Number


class Weighted(rf.Model):
    items = Item(length=6, layers=2)
    total = rf.Number(predict=True)


def lists(count, rng):
    value, weight = rng.uniform(-1, 1, 6 * count), rng.uniform(0.15, 1.5, 6 * count)
    rows = pl.DataFrame({"list": np.repeat(np.arange(count), 6), "value": value, "weight": weight})
    return rows.group_by("list", maintain_order=True).agg(
        items=pl.struct("value", "weight"), total=pl.col("value").dot("weight")
    )


def evidence(seed=3304):
    rng = np.random.default_rng(seed)
    train, test = lists(1024, rng), lists(512, rng)
    total, spread = test["total"].to_numpy(), test["total"].std()
    model = Weighted(width=32, heads=4, layers=2)
    model.fit(train, epochs=56, learning_rate=0.001, seed=seed)

    def said(items):
        """The answers once each list's items are changed to these."""
        return model.predict(test.with_columns(pl.col("items").list.eval(items)))["total"].struct["value"].to_numpy()

    item = pl.element().struct
    plain = said(pl.element())
    yield "variance explained on new lists", 1 - np.mean((plain - total) ** 2) / spread**2, ">", 0.91
    handed = said(pl.struct(value=item["value"], weight=item["weight"].reverse()))
    yield (
        "variance explained once the weights are handed round",
        1 - np.mean((handed - total) ** 2) / spread**2,
        "<",
        0.8,
    )

    moved = np.abs(said(pl.element().reverse()) - plain).mean() / spread
    yield "movement of lists read backwards (standard deviations)", moved, "<", 0.08
    lighter = said(pl.struct(value=item["value"], weight=0.75 * item["weight"]))
    apart = np.abs(lighter - 0.75 * plain).mean() / spread
    yield "distance from 0.75 times with weights 0.75 times (standard deviations)", apart, "<", 0.12
