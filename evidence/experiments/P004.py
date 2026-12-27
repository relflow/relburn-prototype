# %% [markdown]
# ---
# evidence-id: P004
# title: &question Can a count carry a total to lists longer than any in training?
# description: Predict the total of copies of one amount from their mean and their number, for more copies than in
#   training.
# evidence-group: Aggregation
# evidence-readout:
# - {label: New bags, metric: &new [checks, variance explained on new bags, value], format: percent}
# - {label: Longer bags, metric: &longer [checks, variance explained on bags of seven to ten, value], format: percent}
# evidence-review:
#   question: *question
#   modeling: Each record is a bag of one to six copies of one amount between -1 and 1, with the number of copies beside
#     it, and the model predicts the total. The items are pooled by a plain mean, which is the same for one copy as for
#     six, so the count has to carry the length.
#   note: How well the longer bags do varies with the seed, more than anything else here.
#   comparison:
#     kind: Recorded conditions
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the totals. One is exact, and zero is no better
#       than answering with their mean.
#     direction: Higher is better
#     domain: [0, 1]
#     conditions:
#     - {label: Before training, path: [checks, variance explained before training, value], format: percent}
#     - {label: New bags of one to six, path: *new, format: percent}
#     - {label: Bags of seven to ten, path: *longer, format: percent}
# ---
#
# ## Example
#
# ```yaml
# items: [{amount: 0.7}, {amount: 0.7}, {amount: 0.7}]
# count: 3
# total: 2.1
# ```
#
# ## Comparison
#
# The model trains on one to six copies, and then answers for seven to ten. A bag with every item held twice and its
# count doubled must have double the answer.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "computation"
# types = ["Number"]
# conditions = ["longer-collections", "extrapolation", "transformations", "varying-collections"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Item(rf.Branch):
    amount = rf.Number


class Bag(rf.Model):
    items = Item(length=12, layers=0, reducer="mean")
    count = rf.Number
    total = rf.Number(predict=True)


def bags(count, rng, shortest=1, longest=6):
    copies, amount = rng.integers(shortest, longest + 1, count), rng.uniform(-1, 1, count)
    items = [[{"amount": each}] * many for each, many in zip(amount, copies, strict=True)]
    return pl.DataFrame({"items": items, "count": copies, "total": amount * copies})


def evidence(seed=3605):
    rng = np.random.default_rng(seed)
    train, test, longer = bags(1024, rng), bags(512, rng), bags(512, rng, 7, 10)
    model = Bag(width=32, heads=4, layers=2)

    def said(rows):
        return model.predict(rows)["total"].struct["value"].to_numpy()

    def explained(rows):
        return 1 - np.mean((said(rows) - rows["total"].to_numpy()) ** 2) / rows["total"].var()

    model.fit(train, steps=0, seed=seed)
    yield "variance explained before training", explained(test), "<", 0.5
    model.fit(train, epochs=44, learning_rate=0.001, seed=seed)
    yield "variance explained on new bags", explained(test), ">", 0.94
    yield "variance explained on bags of seven to ten", explained(longer), ">", 0.6

    doubled = test.with_columns(pl.concat_list("items", "items"), count=2 * pl.col("count"))
    apart = np.abs(said(doubled) - 2 * said(test)).mean() / (2 * test["total"].std())
    yield "distance of doubled bags from double (standard deviations)", apart, "<", 0.4
