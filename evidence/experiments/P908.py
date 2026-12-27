# %% [markdown]
# ---
# evidence-id: P908
# title: &question Does a profile see orders move to another hour or day?
# description: Place orders four hours later, or more of them on weekends, and compare each profile part by part.
# evidence-group: Profile
# evidence-readout:
# - label: "Four hours later, the hour"
#   metric: &hour [checks, score of the hour when orders come four hours later, value]
#   format: number
# - label: "More weekends, the weekday"
#   metric: &day [checks, score of the weekday when half the orders come on weekends, value]
#   format: number
# evidence-review:
#   question: *question
#   modeling: An order has the moment it was placed, around one in the afternoon and on any day of the year. In 10,000
#     orders that moment is four hours later, or half of them fall on weekends. Their profile is compared with that of
#     10,000 usual orders, for every part that a moment has, from the second of the minute to the day of the year.
#   note: Nothing is trained. A score of 0.1 is the line for a move that matters.
#   comparison:
#     kind: Recorded conditions
#     metric: Drift score
#     definition: How far one part of the moments moved from one profile to another, from 0 for nothing to 1 for nothing
#       in common, less what sampling alone gives.
#     direction: Higher is better for the part that moved, and lower for every other
#     conditions:
#     - {label: "Four hours later, the hour", path: *hour, format: number}
#     - label: "Four hours later, every other part"
#       path: [checks, largest score of another part than the hour, value]
#       format: number
#     - {label: "More weekends, the weekday", path: *day, format: number}
#     - {label: Nothing moved, path: [checks, score when nothing moved, value], format: number}
# ---
#
# ## Example
#
# ```yaml
# placed: 2026-03-14 13:05:22
# late: false
# ```
#
# ## Comparison
#
# Every score is against the same profile of usual orders. The part that moved must score over 0.1. What did not move,
# and a fresh sample of usual orders, must stay under half of that.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Period"]
# conditions = ["transformations", "fresh-records"]
# ///

import datetime

import numpy as np
import polars as pl
import relflow as rf

MONDAY = datetime.datetime(2026, 1, 5)


class Order(rf.Model):
    placed = rf.Period("day_of_week", "hour_of_day")
    late = rf.Boolean(predict=True)


def orders(rng, hour=13.0, weekends=2 / 7, count=10_000):
    day = np.where(rng.random(count) < weekends, rng.integers(5, 7, count), rng.integers(5, size=count))
    hours = 24 * (day + 7 * rng.integers(51, size=count)) + rng.normal(hour, 2.5, count)
    placed = pl.select(MONDAY + pl.duration(seconds=pl.Series(hours * 3600))).to_series()
    return pl.DataFrame({"placed": placed, "late": rng.random(count) < 0.5})


def evidence(seed=90801):
    rng = np.random.default_rng(seed)
    usual = Order().profile(orders(rng))

    def parts(**moved):
        """The score of every part of a moment."""
        found = Order().profile(orders(rng, **moved)).drift(usual)
        (measures,) = found.filter(field="/placed", part="values")["measures"]
        return {each["name"]: each["value"] for each in measures}

    later = parts(hour=17.0)
    yield "score of the hour when orders come four hours later", later.pop("hour_of_day"), ">", 0.1
    yield "largest score of another part than the hour", max(later.values()), "<", 0.05
    weekday = parts(weekends=0.5)["day_of_week"]
    yield "score of the weekday when half the orders come on weekends", weekday, ">", 0.1
    yield "score when nothing moved", max(parts().values()), "<", 0.05
