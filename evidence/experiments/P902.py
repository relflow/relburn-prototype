# %% [markdown]
# ---
# evidence-id: P902
# title: &question Does a profile see numbers move, and say how far?
# description: Move amounts, waits, ratings and prices one at a time, and compare each profile with that of the usual
#   orders.
# evidence-group: Profile
# evidence-readout:
# - label: Amounts half a deviation higher
#   metric: &amounts [checks, score of amounts half a standard deviation higher, value]
#   format: number
# - {label: Waits half as long again, metric: &waits [checks, score of waits half as long again, value], format: number}
# - label: Ratings half a point lower
#   metric: &ratings [checks, score of ratings half a point lower, value]
#   format: number
# evidence-review:
#   question: *question
#   modeling: An order has an amount, a wait before it ships, a rating of one to five, and one to five items with
#     prices. Only amounts are spread like a normal, as waits are exponential, ratings take five values, and prices have
#     a long tail. One of them at a time is moved in 10,000 orders, whose profile is compared with that of 10,000 usual
#     ones.
#   note: Nothing is trained. A score of 0.1 is the line for a move that matters, about what a quarter of a standard
#     deviation moves a number.
#   comparison:
#     kind: Recorded conditions
#     metric: Drift score
#     definition: How far a field's values moved from one profile to another, from 0 for nothing to 1 for nothing in
#       common, less what sampling alone gives.
#     direction: Higher is better for a move, and lower where nothing moved
#     conditions:
#     - {label: Amounts half a standard deviation higher, path: *amounts, format: number}
#     - label: Amounts spread twice as wide
#       path: [checks, score of amounts spread twice as wide, value]
#       format: number
#     - {label: Waits half as long again, path: *waits, format: number}
#     - {label: Ratings half a point lower, path: *ratings, format: number}
#     - {label: Prices a fifth higher, path: [checks, score of prices a fifth higher, value], format: number}
#     - label: Fields that did not move
#       path: [checks, largest score of a field that did not move, value]
#       format: number
# ---
#
# ## Example
#
# ```yaml
# amount: 104.5
# shipped: 2026-01-06 14:05:12
# rating: 4
# items: [{price: 21.5}, {price: 14.0}]
# late: true
# ```
#
# ## Comparison
#
# Every score is against the same profile of usual orders. Each move must score over 0.1, and whatever did not move
# under half of that. How far amounts went is also measured, in standard deviations.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Number", "Duration", "Ordinal"]
# conditions = ["transformations", "fresh-records"]
# ///

import datetime

import numpy as np
import polars as pl
import relflow as rf

PLACED = datetime.datetime(2026, 1, 5)


class Order(rf.Model):
    amount = rf.Number
    wait = rf.Duration(source="shipped", start=PLACED, granularity="hours")
    rating = rf.Ordinal(values=(1, 2, 3, 4, 5))
    items = rf.Branch(price=rf.Number, length=5)
    late = rf.Boolean(predict=True)


def orders(rng, amount=100, spread=15, wait=30, ratings=(0.05, 0.1, 0.2, 0.35, 0.3), price=3.0, count=10_000):
    hours, order = rng.exponential(wait, count), np.repeat(np.arange(count), rng.integers(1, 6, count))
    items = pl.DataFrame({"order": order, "price": rng.lognormal(price, 0.5, len(order))})
    return (
        items.group_by("order", maintain_order=True)
        .agg(items=pl.struct("price"))
        .with_columns(
            amount=pl.Series(rng.normal(amount, spread, count)),
            shipped=PLACED + pl.duration(seconds=pl.Series(hours * 3600)),
            rating=pl.Series(rng.choice(5, count, p=ratings) + 1),
            late=pl.Series(hours > 24),
        )
    )


def evidence(seed=90201):
    rng = np.random.default_rng(seed)
    usual, still = Order().profile(orders(rng)), []

    def drift(field, **moved):
        """What the profile of moved orders says of a field, noting the scores of the others."""
        found = Order().profile(orders(rng, **moved)).drift(usual).filter(part="values")
        still.append(found.filter(~pl.col("field").is_in([field, "/late"]))["score"].max())
        return found.row(by_predicate=pl.col("field") == field, named=True)

    yield "score of amounts half a standard deviation higher", drift("/amount", amount=107.5)["score"], ">", 0.1
    yield "score of amounts spread twice as wide", drift("/amount", spread=30)["score"], ">", 0.1
    yield "score of waits half as long again", drift("/wait", wait=45)["score"], ">", 0.1
    yield (
        "score of ratings half a point lower",
        drift("/rating", ratings=(0.1, 0.2, 0.25, 0.25, 0.2))["score"],
        ">",
        0.1,
    )
    yield "score of prices a fifth higher", drift("/items/price", price=3.2)["score"], ">", 0.1
    yield "largest score of a field that did not move", max(still), "<", 0.05
    quarter = {each["name"]: each["value"] for each in drift("/amount", amount=103.75)["measures"]}
    yield "error of a move by a quarter of a standard deviation", abs(quarter["mean"] - 0.25), "<", 0.05
