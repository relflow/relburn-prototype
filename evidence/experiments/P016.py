# %% [markdown]
# ---
# evidence-id: P016
# title: &question Can it learn a weighted average?
# description: Predict the average of the values in a list, each counted by its own weight, then hand the weights round.
# evidence-group: Aggregation
# evidence-readout:
# - {label: New lists, metric: &new [checks, variance explained on new lists, value], format: percent}
# - label: Weights handed round
#   metric: &round [checks, variance explained once the weights are handed round, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record is a list of two to six items, each with a value between -1 and 1 and a weight from 0.03 to 3,
#     and the model predicts the average of the values, each counted by its weight. Weights spread over two orders of
#     magnitude, so a plain average is far off.
#   note: Lists hold up to six items, and only those of two or three are also tried with every item held twice.
#   comparison:
#     kind: Controlled comparison
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the averages. One is exact, and zero is no better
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
# items: [{value: 0.8, weight: 3.0}, {value: -0.4, weight: 1.0}]
# average: 0.5
# ```
#
# ## Comparison
#
# Handing the weights round must make the model wrong. Lighter weights all round, another order of the items, and every
# item held twice all keep the average, so they must hardly move the answers.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "computation"
# types = ["Number"]
# conditions = ["changed-associations", "transformations", "varying-collections"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Item(rf.Branch):
    value = rf.Number
    weight = rf.Number


class Weighted(rf.Model):
    items = Item(length=6, layers=2)
    average = rf.Number(predict=True)


def lists(count, rng, longest=6):
    owner = np.repeat(np.arange(count), rng.integers(2, longest + 1, count))
    value, weight = rng.uniform(-1, 1, len(owner)), np.exp(rng.uniform(np.log(0.03), np.log(3), len(owner)))
    rows = pl.DataFrame({"list": owner, "value": value, "weight": weight})
    average = pl.col("value").dot("weight") / pl.col("weight").sum()
    return rows.group_by("list", maintain_order=True).agg(items=pl.struct("value", "weight"), average=average)


def evidence(seed=3313):
    rng = np.random.default_rng(seed)
    train, test, short = lists(1536, rng), lists(768, rng), lists(256, rng, longest=3)
    average, spread = test["average"].to_numpy(), test["average"].std()
    model = Weighted(width=32, heads=4, layers=2)
    model.fit(train, epochs=46, learning_rate=0.001, seed=seed)

    def said(rows, items=None):
        """The answers, once each list's items are changed to these if there are any."""
        rows = rows if items is None else rows.with_columns(items=items)
        return model.predict(rows)["average"].struct["value"].to_numpy()

    item, plain = pl.element().struct, said(test)
    yield "variance explained on new lists", 1 - np.mean((plain - average) ** 2) / spread**2, ">", 0.84
    handed = said(test, pl.col("items").list.eval(pl.struct(value=item["value"], weight=item["weight"].reverse())))
    yield (
        "variance explained once the weights are handed round",
        1 - np.mean((handed - average) ** 2) / spread**2,
        "<",
        0.6,
    )

    lighter = said(test, pl.col("items").list.eval(pl.struct(value=item["value"], weight=0.75 * item["weight"])))
    backwards = said(test, pl.col("items").list.reverse())
    twice = said(short, pl.concat_list("items", "items"))
    yield (
        "movement with every weight 0.75 times (standard deviations)",
        np.abs(lighter - plain).mean() / spread,
        "<",
        0.1,
    )
    yield "movement of lists read backwards (standard deviations)", np.abs(backwards - plain).mean() / spread, "<", 0.1
    yield "movement of lists held twice (standard deviations)", np.abs(twice - said(short)).mean() / spread, "<", 0.1
