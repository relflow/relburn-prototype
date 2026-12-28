# %% [markdown]
# ---
# evidence-id: P920
# title: &question Does a profile tell when the share of missing values moves, and how far beyond chance?
# description: Miss more amounts, lose every missing one, miss some where none were and lose a rare few, and compare
#   each profile with that of orders drawn before it.
# evidence-group: Profile
# evidence-readout:
# - label: More amounts missing
#   metric: &shift [checks, states_z of amounts missing at 9% instead of 5%, value]
#   format: number
# - label: Missing amounts gone
#   metric: &gone [checks, missed_from_current when missing amounts disappear, value]
#   format: number
# - label: Amounts newly missing
#   metric: &new [checks, missed_from_reference of amounts missing at 3% where none were, value]
#   format: number
# evidence-review:
#   question: *question
#   modeling: An order has an amount, missing in one order in twenty, and whether it is late. Amounts go missing at 9%,
#     stop going missing, go missing at 3% where none were, stop going missing at a rare 0.4%, or exactly three go
#     missing or stop, in 10,000 orders whose profile is compared with that of 10,000 others. A move from 5% to 9%
#     barely moves the drift score, so only the z of the share tells it, and three rows are as few as chance leaves out.
#   note: Nothing is trained. The z of a state is the pooled two-proportion z of its share, which takes rows to be
#     independent of each other, and states_z is the largest of them by size. The surprise is in powers of ten, and 0
#     where chance explains a state going missing. A fixed line of 0.1 on the score misses the move from 5% to 9% and
#     the rare loss.
#   comparison:
#     kind: Recorded conditions
#     metric: Largest z of the states
#     definition: The largest pooled two-proportion z, by size, of how far the shares of an amount's states moved from
#       one profile to another, valued and missing among them. Rows are taken to be independent of each other.
#     direction: Higher is better where the share of missing amounts moved, and lower for a fresh sample
#     conditions:
#     - {label: "Missing at 9% instead of 5%", path: *shift, format: number}
#     - label: "Missing amounts gone"
#       path: [checks, states_z when missing amounts disappear, value]
#       format: number
#     - label: "Missing at 3% where none were"
#       path: [checks, states_z of amounts missing at 3% where none were, value]
#       format: number
#     - label: "A missing share of 0.4% gone"
#       path: [checks, states_z of 0.4% missing amounts gone, value]
#       format: number
#     - label: "Nothing moved"
#       path: [checks, states_z of a fresh sample, value]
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
# Every move is compared with a profile of orders drawn before it. A share that moves from 5% to 9% must pass a z of 5
# while its score stays under the fixed line of 0.1, and missing amounts that vanish or turn up must pass a surprise of
# 6 and a z of 10. A fresh sample stays under a z of 5 and a surprise of 0.5, and three rows under a surprise of 0.01.
# The rare share is compared with a profile of orders that hold it, and must pass a z of 3 and a surprise of 2 while
# its score stays under 0.1.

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


def planted(rng, rows=3, count=10_000):
    """Orders with every amount but for exactly `rows` of them, at places drawn from `rng`."""
    found = orders(rng, 0.0, count)
    places = set(rng.choice(count, rows, replace=False).tolist())
    amounts = [None if place in places else each for place, each in enumerate(found["amount"])]
    return found.with_columns(amount=pl.Series(amounts))


def evidence(seed=92001):
    rng = np.random.default_rng(seed)
    usual = Order().profile(orders(rng, 0.05))

    def drift(current, reference=usual):
        """The score of the states of the amounts of `current` against `reference`'s, and its measures by name."""
        found = current.drift(reference).filter(field="/amount", part="states").row(0, named=True)
        return found["score"], {each["name"]: each["value"] for each in found["measures"]}

    def profile(missing):
        return Order().profile(orders(rng, missing))

    fresh = drift(profile(0.05))[1]
    yield "states_z of a fresh sample", fresh["states_z"], "<", 5
    yield "vanished_mass of a fresh sample", fresh["vanished_mass"], "<", 0.001
    yield "missed_from_current of a fresh sample", fresh["missed_from_current"], "<", 0.5
    yield "missed_from_reference of a fresh sample", fresh["missed_from_reference"], "<", 0.5
    score, more = drift(profile(0.09))
    yield "states_z of amounts missing at 9% instead of 5%", more["states_z"], ">", 5
    yield "score of amounts missing at 9% instead of 5% which a fixed 0.1 line on the score misses", score, "<", 0.1
    gone = drift(profile(0.0))[1]
    yield "missed_from_current when missing amounts disappear", gone["missed_from_current"], ">", 6
    yield "vanished_mass when missing amounts disappear", gone["vanished_mass"], ">", 0.03
    yield "states_z when missing amounts disappear", gone["states_z"], ">", 10
    none = profile(0.0)
    new = drift(profile(0.03), none)[1]
    yield "missed_from_reference of amounts missing at 3% where none were", new["missed_from_reference"], ">", 6
    yield "states_z of amounts missing at 3% where none were", new["states_z"], ">", 10
    yield "missed_from_current when amounts only began to go missing", new["missed_from_current"], "<", 0.5
    rare = profile(0.004)
    score, lost = drift(profile(0.0), rare)
    yield "states_z of 0.4% missing amounts gone", lost["states_z"], ">", 3
    yield "missed_from_current of 0.4% missing amounts gone", lost["missed_from_current"], ">", 2
    yield "score of 0.4% missing amounts gone which a fixed 0.1 line on the score misses", score, "<", 0.1
    reference = Order().profile(planted(rng))
    few = drift(profile(0.0), reference)[1]
    yield "missed_from_current of three missing amounts gone", few["missed_from_current"], "<", 0.01
    reference = profile(0.0)
    few = drift(Order().profile(planted(rng)), reference)[1]
    yield "missed_from_reference of three amounts newly missing", few["missed_from_reference"], "<", 0.01
