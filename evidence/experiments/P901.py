# %% [markdown]
# ---
# evidence-id: P901
# title: &question Does a profile find nothing moved where nothing did?
# description: Compare profiles of fresh samples, of merged parts and of a tenth of the same orders, with every type of
#   field.
# evidence-group: Profile
# evidence-readout:
# - label: Samples of 10,000
#   metric: &samples [checks, largest score between samples of 10000, value]
#   format: number
# - label: Parts merged
#   metric: &parts [checks, largest score of four merged parts against the whole, value]
#   format: number
# evidence-review:
#   question: *question
#   modeling: An order has a field of every type and a list of items. Two profiles of orders drawn in the same way are
#     compared, from samples of the same size or not. So are the profiles of four parts, merged into one, with that of
#     the whole, and the profile of a tenth of the orders with that of all of them.
#   note: Nothing is trained. A score of 0.1 is the line for a move that matters.
#   comparison:
#     kind: Recorded conditions
#     metric: Largest drift score
#     definition: The largest score of any part of any field or list. A score says how far something moved from one
#       profile to another, from 0 for nothing to 1 for nothing in common, less what sampling alone gives.
#     direction: Lower is better, except where amounts did move
#     conditions:
#     - label: "Samples of 1,000"
#       path: [checks, largest score between samples of 1000, value]
#       format: number
#     - {label: "Samples of 10,000", path: *samples, format: number}
#     - label: "A sample of 10,000 and one of 100,000"
#       path: [checks, largest score of 10000 against 100000, value]
#       format: number
#     - {label: Four parts merged and the whole, path: *parts, format: number}
#     - label: A tenth of the orders and all of them
#       path: [checks, largest score of a tenth against all, value]
#       format: number
#     - {label: Amounts that did move, path: [checks, largest score when amounts did move, value], format: number}
# ---
#
# ## Example
#
# ```yaml
# amount: 104.5
# placed: 2026-03-14 13:05:00
# shipped: 2026-03-15 09:40:00
# kind: k17
# tags: [t4, t31]
# items: [{price: 21.5}, {price: 14.0}]
# note: please leave the box at the door
# ```
#
# ## Comparison
#
# Small samples differ more by chance than large ones, and the score has to allow for that. To show that it does not
# allow for everything, amounts go up by half a standard deviation in the last comparison.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = [
#   "Number", "Duration", "Period", "Category", "Set", "Group", "Enum", "Boolean", "Ordinal", "Hash", "Vector",
#   "Coordinates", "Text",
# ]
# conditions = ["fresh-records", "noise"]
# ///

import datetime
import functools

import numpy as np
import polars as pl
import relflow as rf

START = datetime.datetime(2026, 1, 5)
WORDS = ("please", "leave", "the", "box", "at", "door", "ring", "twice", "before", "noon")


class Order(rf.Model):
    amount = rf.Number
    placed = rf.Period("day_of_week", "hour_of_day")
    wait = rf.Duration(source=("placed", "shipped"), granularity="hours")
    kind = rf.Category
    tags = rf.Set
    region = rf.Group(8)
    tier = rf.Enum("bronze", "silver", "gold")
    gift = rf.Boolean
    rating = rf.Ordinal
    account = rf.Hash
    embedding = rf.Vector(size=8)
    place = rf.Coordinates
    note = rf.Text
    items = rf.Branch(price=rf.Number, length=8)
    total = rf.Number(predict=True)


def orders(count, rng, amount=100.0):
    def some(values):
        """A list for each row of these values, of none to all of them."""
        return [row[:end] for row, end in zip(values, rng.integers(values.shape[1] + 1, size=count), strict=True)]

    placed, wait = rng.uniform(0, 300 * 86400, count), rng.exponential(30 * 3600, count)
    return pl.DataFrame(
        {
            "amount": rng.normal(amount, 15, count),
            "kind": [f"k{which:.0f}" for which in 200 * rng.random(count) ** 3],
            "tags": some(np.char.add("t", rng.integers(50, size=(count, 4)).astype(str))),
            "region": [f"r{which}" for which in rng.integers(20, size=count)],
            "tier": rng.choice(["bronze", "silver", "gold"], count, p=[0.6, 0.3, 0.1]),
            "gift": rng.random(count) < 0.2,
            "rating": rng.integers(1, 6, count),
            "account": (20_000 * rng.random(count) ** 2).astype(int),
            "embedding": rng.normal(size=(count, 8)),
            "place": rng.normal([48.9, 2.4], [0.09, 0.13], (count, 2)),
            "note": [" ".join(words) for words in rng.choice(WORDS, (count, 6))],
            "items": some(rng.lognormal(3, 0.5, (count, 9))),
            "total": rng.normal(size=count),
        }
    ).with_columns(
        placed=START + pl.duration(seconds=pl.Series(placed)),
        shipped=START + pl.duration(seconds=pl.Series(placed + wait)),
        items=pl.col("items").list.eval(pl.struct(price=pl.element())),
    )


def evidence(seed=90101):
    rng = np.random.default_rng(seed)

    def profile(count, **moved):
        return Order().profile(orders(count, rng, **moved))

    def largest(one, other):
        return one.drift(other)["score"].max()

    usual = profile(10_000)
    yield "largest score between samples of 1000", largest(profile(1_000), profile(1_000)), "<", 0.1
    yield "largest score between samples of 10000", largest(profile(10_000), usual), "<", 0.05
    everything = orders(100_000, rng)
    whole = Order().profile(everything)
    yield "largest score of 10000 against 100000", largest(usual, whole), "<", 0.05
    merged = functools.reduce(rf.Profile.merge, (Order().profile(part) for part in everything.iter_slices(25_000)))
    yield "largest score of four merged parts against the whole", largest(merged, whole), "<", 0.001
    tenth = Order().profile(rf.Data(everything, sample=0.1), seed=seed)
    yield "largest score of a tenth against all", largest(tenth, whole), "<", 0.05
    yield "largest score when amounts did move", largest(profile(1_000, amount=107.5), usual), ">", 0.1
