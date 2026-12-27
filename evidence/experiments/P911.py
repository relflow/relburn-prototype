# %% [markdown]
# ---
# evidence-id: P911
# title: &question Does a profile see values go missing and lists grow?
# description: Lose more amounts, break some, and add items to orders, and compare each profile with that of the usual
#   orders.
# evidence-group: Profile
# evidence-readout:
# - label: More amounts missing
#   metric: &missing [checks, score of amounts missing four times as often, value]
#   format: number
# - {label: Longer lists, metric: &longer [checks, score of lists two items longer, value], format: number}
# evidence-review:
#   question: *question
#   modeling: One order in twenty lacks its amount, and an order has three items on average, of which the model reads
#     the first eight. In 10,000 orders amounts are missing four times as often, or one in twenty is no number at all,
#     or orders have five items on average. Their profile is compared with that of 10,000 usual orders.
#   note: Nothing is trained. A score of 0.1 is the line for a move that matters.
#   comparison:
#     kind: Recorded conditions
#     metric: Drift score
#     definition: How far the shares of missing and broken values, or the lengths of lists, moved from one profile to
#       another, from 0 for nothing to 1 for nothing in common, less what sampling alone gives.
#     direction: Higher is better for a move, and lower where nothing moved
#     conditions:
#     - {label: Amounts missing four times as often, path: *missing, format: number}
#     - {label: Two more items on average, path: *longer, format: number}
#     - {label: Nothing moved, path: [checks, largest score when nothing moved, value], format: number}
# ---
#
# ## Example
#
# ```yaml
# amount: null
# items: [{price: 21.5}, {price: 14.0}]
# late: false
# ```
#
# ## Comparison
#
# Beside the score, a profile measures how much more often values are missing, broken or cut off. Those shares are known
# here, from how the orders are drawn.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Number"]
# conditions = ["missing-inputs", "value-states", "varying-collections", "fresh-records"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Order(rf.Model):
    amount = rf.Number
    items = rf.Branch(price=rf.Number, length=8)
    late = rf.Boolean(predict=True)


def orders(rng, missing=0.05, broken=0.0, items=3.0, count=10_000):
    amount = np.where(rng.random(count) < broken, np.nan, rng.normal(100, 15, count))
    gone = rng.random(count) < missing
    lengths = rng.poisson(items, count)
    rows = {
        "amount": [None if lost else each for each, lost in zip(amount.tolist(), gone, strict=True)],
        "items": [[{"price": price} for price in rng.lognormal(3, 0.5, length)] for length in lengths],
        "late": rng.random(count) < 0.5,
    }
    return pl.DataFrame(rows), np.mean(lengths > 8)


def evidence(seed=91101):
    rng = np.random.default_rng(seed)
    rows, usually_cut = orders(rng)
    usual = Order().profile(rows)

    def drift(rows, field, part):
        """The score of a part of a field, and what was measured of it."""
        found = Order().profile(rows).drift(usual).filter(field=field, part=part).row(0, named=True)
        return found["score"], {each["name"]: each["value"] for each in found["measures"]}

    score, measured = drift(orders(rng, missing=0.2)[0], "/amount", "states")
    yield "score of amounts missing four times as often", score, ">", 0.1
    yield "error of the share of amounts gone missing", abs(measured["null"] - 0.15), "<", 0.015
    measured = drift(orders(rng, broken=0.05)[0], "/amount", "states")[1]
    yield "error of the share of amounts gone broken", abs(measured["other"] - 0.05 * 0.95), "<", 0.01
    rows, cut = orders(rng, items=5.0)
    score, measured = drift(rows, "/items", "lengths")
    yield "score of lists two items longer", score, ">", 0.1
    yield "error of the share of lists cut off", abs(measured["over"] - (cut - usually_cut)), "<", 0.001
    rows = orders(rng)[0]
    still = max(drift(rows, "/amount", "states")[0], drift(rows, "/items", "lengths")[0])
    yield "largest score when nothing moved", still, "<", 0.05
