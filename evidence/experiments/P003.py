# %% [markdown]
# ---
# evidence-id: P003
# title: &question Does a list pooled by its mean answer with its average, however long it is?
# description: Predict the average of a bag from a plain mean of its items, then hold the same bag twice.
# evidence-group: Aggregation
# evidence-readout:
# - {label: New bags, metric: [checks, variance explained on new bags, value], format: percent}
# - {label: Bags held twice, metric: &twice [checks, movement of bags held twice, value], format: number}
# evidence-review:
#   question: *question
#   modeling: Each record is a bag of one to six amounts between -1 and 1, and the model predicts their average. The
#     items are pooled by a plain mean, without attention or mixing between them.
#   note: The pooled summary also says how full the list is, which holding a bag twice doubles. The answer must not
#     follow it.
#   comparison:
#     kind: Recorded conditions
#     metric: Movement of the answers
#     definition: The mean distance between the answers before and after a change that keeps every average, in standard
#       deviations of the averages. Zero is no movement.
#     direction: Lower is better
#     conditions:
#     - {label: Items read backwards, path: [checks, movement of bags read backwards, value], format: number}
#     - {label: Every item held twice, path: *twice, format: number}
# ---
#
# ## Example
#
# ```yaml
# items: [{amount: 0.5}, {amount: -0.2}, {amount: 0.9}]
# average: 0.4
# ```
#
# ## Comparison
#
# The order of the amounts must not matter at all, and a bag held twice must keep its answer. A model that always says
# the same would pass both, so it must also be right on new bags, which it is not before training.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "computation"
# types = ["Number"]
# conditions = ["transformations", "varying-collections"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Item(rf.Branch):
    amount = rf.Number


class Bag(rf.Model):
    items = Item(length=12, layers=0, reducer="mean")
    average = rf.Number(predict=True)


def bags(count, rng):
    bag = np.repeat(np.arange(count), rng.integers(1, 7, count))
    rows = pl.DataFrame({"bag": bag, "amount": rng.uniform(-1, 1, len(bag))})
    return rows.group_by("bag", maintain_order=True).agg(items=pl.struct("amount"), average=pl.col("amount").mean())


def evidence(seed=3600):
    rng = np.random.default_rng(seed)
    train, test = bags(768, rng), bags(384, rng)
    average, spread = test["average"].to_numpy(), test["average"].std()
    model = Bag(width=32, heads=4, layers=2)

    def said(rows=test):
        return model.predict(rows)["average"].struct["value"].to_numpy()

    model.fit(train, steps=0, seed=seed)
    yield "variance explained before training", 1 - np.mean((said() - average) ** 2) / spread**2, "<", 0.8
    model.fit(train, epochs=29, learning_rate=0.001, seed=seed)
    yield "variance explained on new bags", 1 - np.mean((said() - average) ** 2) / spread**2, ">", 0.94

    backwards, twice = pl.col("items").list.reverse(), pl.concat_list("items", "items")
    yield (
        "movement of bags read backwards",
        np.abs(said(test.with_columns(backwards)) - said()).mean() / spread,
        "<",
        1e-5,
    )
    yield "movement of bags held twice", np.abs(said(test.with_columns(twice)) - said()).mean() / spread, "<", 0.05
