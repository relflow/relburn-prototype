# %% [markdown]
# ---
# evidence-id: P013
# title: &question Does the average of a list still tell how long the list was?
# description: Predict the average and the total of copies of one amount, pooled by a mean that is the same for any
#   number.
# evidence-group: Aggregation
# evidence-readout:
# - {label: Totals, metric: &totals [checks, variance of the totals explained, value], format: percent}
# - {label: Averages, metric: &averages [checks, variance of the averages explained, value], format: percent}
# evidence-review:
#   question: *question
#   modeling: Each record is a bag of one to six copies of one amount between -1.25 and 1.25, and the model predicts
#     both the average of the amounts and their total. The items are pooled by a plain mean, which is the same for one
#     copy as for six. Only how full the list is, which the summary also carries, tells them apart.
#   note: No field gives the number of copies.
#   comparison:
#     kind: Recorded conditions
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the answers. One is exact, and zero is no better
#       than answering with their mean.
#     direction: Higher is better
#     domain: [0, 1]
#     conditions:
#     - label: Totals before training
#       path: [checks, variance of the totals explained before training, value]
#       format: percent
#     - {label: Averages, path: *averages, format: percent}
#     - {label: Totals, path: *totals, format: percent}
# ---
#
# ## Example
#
# ```yaml
# items: [{amount: 0.75}, {amount: 0.75}]
# average: 0.75
# total: 1.5
# ```
#
# ## Comparison
#
# The averages need nothing but the pooled mean. The totals need the number of copies too. One and six copies of 0.75
# have the same mean and must still get totals of 0.75 and 4.5.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "computation"
# types = ["Number"]
# conditions = ["varying-collections"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Item(rf.Branch):
    amount = rf.Number


class Bag(rf.Model):
    items = Item(length=6, layers=0, reducer="mean")
    average = rf.Number(predict=True)
    total = rf.Number(predict=True)


def bags(amount, copies):
    items = [[{"amount": each}] * many for each, many in zip(amount, copies, strict=True)]
    return pl.DataFrame({"items": items, "average": amount, "total": amount * copies})


def evidence(seed=3309):
    rng = np.random.default_rng(seed)
    train, test = (bags(rng.uniform(-1.25, 1.25, count), rng.integers(1, 7, count)) for count in (1024, 512))
    model = Bag(width=24, heads=4)

    def explained(target):
        said = model.predict(test)[target].struct["value"].to_numpy()
        return 1 - np.mean((said - test[target].to_numpy()) ** 2) / test[target].var()

    model.fit(train, steps=0, seed=seed)
    yield "variance of the totals explained before training", explained("total"), "<", 0.5
    model.fit(train, epochs=40, learning_rate=0.003, seed=seed)
    yield "variance of the totals explained", explained("total"), ">", 0.88
    yield "variance of the averages explained", explained("average"), ">", 0.94

    probes = bags(np.array([0.75, 0.75]), np.array([1, 6]))
    one, six = model.predict(probes)["total"].struct["value"].to_numpy()
    yield "furthest miss on one and six copies of 0.75", max(abs(one - 0.75), abs(six - 4.5)), "<", 0.5
