# %% [markdown]
# ---
# evidence-id: P920
# title: &question Does a profile tell when the share of missing values moves, and how far beyond chance?
# description: Miss more amounts, lose every missing one, miss some where none were, lose a rare few and read a small
#   batch, and compare each profile with that of orders drawn before it.
# evidence-group: Profile
# evidence-readout:
# - label: More amounts missing
#   metric: &shift [checks, times_noise of amounts missing at 9% instead of 5%, value]
#   format: number
# - label: Missing amounts gone
#   metric: &gone [checks, times_noise when missing amounts disappear, value]
#   format: number
# - label: Amounts newly missing
#   metric: &new [checks, times_noise of amounts missing at 3% where none were, value]
#   format: number
# evidence-review:
#   question: *question
#   modeling: An order has an amount, missing in one order in twenty, and whether it is late. Amounts go missing at 9%,
#     stop going missing, go missing at 3% where none were, stop going missing at a rare 0.4%, or exactly three go
#     missing or stop, in 10,000 orders whose profile is compared with that of 10,000 others. A batch of 1,000 orders
#     that misses one amount is compared with 100,000 orders that miss one. A move from 5% to 9% barely moves the drift
#     score, so only how many times the noise it is tells it from chance.
#   note: Nothing is trained. A fixed line of 0.1 on the score misses the move from 5% to 9% and the rare loss, and a
#     line of 2 on times_noise finds both.
#   comparison:
#     kind: Recorded conditions
#     metric: Times the noise of sampling
#     definition: How far the states of an amount moved from one profile to another, as a multiple of the most that
#       sampling alone gives two samples of the same data, about ninety-nine times in a hundred. Under 1 is chance.
#     direction: Higher is better where the share of missing amounts moved, and lower where chance explains it
#     conditions:
#     - {label: "Missing at 9% instead of 5%", path: *shift, format: number}
#     - {label: "Missing amounts gone", path: *gone, format: number}
#     - {label: "Missing at 3% where none were", path: *new, format: number}
#     - label: "A missing share of 0.4% gone"
#       path: [checks, times_noise of 0.4% missing amounts gone, value]
#       format: number
#     - label: "Three missing amounts gone"
#       path: [checks, times_noise of three missing amounts gone, value]
#       format: number
#     - label: "One missing in a small batch"
#       path: [checks, times_noise of one amount missing in a small batch, value]
#       format: number
#     - label: "Nothing moved"
#       path: [checks, times_noise of a fresh sample, value]
#       format: number
# ---
#
# ## Example
#
# ```yaml
# amount: null
# late: false
# ```
#
# ## Comparison
#
# Every move is compared with a profile of orders drawn before it. A share that moves from 5% to 9%, missing amounts
# that vanish or turn up, and a rare share that vanishes must each pass 2 times the noise, while the scores of the first
# and the last stay under the fixed line of 0.1. A fresh sample, three rows, and one missing amount in a small batch
# stay under the noise.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Number"]
# conditions = ["missing-inputs", "value-states", "fresh-records", "limited-information"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Order(rf.Model):
    amount = rf.Number
    late = rf.Boolean(predict=True)


def orders(rng, missing, count=10_000):
    """Orders whose amount is missing with this chance each, and whether they are late, which no amount tells."""
    amount = rng.normal(100, 15, count)
    gone = rng.random(count) < missing
    rows = {
        "amount": [None if lost else each for each, lost in zip(amount.tolist(), gone, strict=True)],
        "late": rng.random(count) < 0.5,
    }
    return pl.DataFrame(rows)


def planted(rng, rows, count=10_000):
    """Orders with every amount but for exactly `rows` of them, at places drawn from `rng`."""
    found = orders(rng, 0.0, count)
    places = set(rng.choice(count, rows, replace=False).tolist())
    amounts = [None if place in places else each for place, each in enumerate(found["amount"])]
    return found.with_columns(amount=pl.Series(amounts))


def evidence(seed=92001):
    rng = np.random.default_rng(seed)
    usual = Order().profile(orders(rng, 0.05))

    def drift(current, reference=usual):
        """The score of the states of the amounts of `current` against `reference`'s, and how many times the noise."""
        found = current.drift(reference).filter(field="/amount", part="states").row(0, named=True)
        return found["score"], {each["name"]: each["value"] for each in found["measures"]}["times_noise"]

    def profile(missing):
        return Order().profile(orders(rng, missing))

    def exactly(rows, count=10_000):
        return Order().profile(planted(rng, rows, count))

    yield "times_noise of a fresh sample", drift(profile(0.05))[1], "<", 1
    score, times = drift(profile(0.09))
    yield "times_noise of amounts missing at 9% instead of 5%", times, ">", 2
    yield "score of amounts missing at 9% instead of 5% which a fixed 0.1 line on the score misses", score, "<", 0.1
    none = profile(0.0)
    yield "times_noise when missing amounts disappear", drift(none)[1], ">", 2
    yield "times_noise of amounts missing at 3% where none were", drift(profile(0.03), none)[1], ">", 2
    score, times = drift(none, profile(0.004))
    yield "times_noise of 0.4% missing amounts gone", times, ">", 2
    yield "score of 0.4% missing amounts gone which a fixed 0.1 line on the score misses", score, "<", 0.1
    yield "times_noise of three missing amounts gone", drift(none, exactly(3))[1], "<", 1
    yield "times_noise of three amounts newly missing", drift(exactly(3), none)[1], "<", 1
    yield "times_noise of one amount missing in a small batch", drift(exactly(1, 1_000), exactly(1, 100_000))[1], "<", 1
