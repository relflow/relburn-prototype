# %% [markdown]
# ---
# evidence-id: P919
# title: &question Does a profile tell when labels vanish or turn up, and how surprising that is?
# description: Take a kind away, add a new one, lose a rare one and plant three rows of a kind, and compare each profile
#   with that of the usual orders.
# evidence-group: Profile
# evidence-readout:
# - {label: A kind gone, metric: &gone [checks, missed_from_current when d disappears, value], format: number}
# - label: A new kind
#   metric: &new [checks, missed_from_reference of a new kind at a tenth, value]
#   format: number
# - label: A rare kind gone
#   metric: &rare [checks, missed_from_current of a 0.4% kind gone, value]
#   format: number
# evidence-review:
#   question: *question
#   modeling: An order has a kind, one of four labels held by 60, 25, 10 and 5 percent of the orders. A kind vanishes,
#     a new one turns up, a rare one is lost, or three orders bring a kind the other side lacks, in 10,000 orders whose
#     profile is compared with that of 10,000 others. A kind of 0.4% barely moves the drift score, so only the
#     surprise of its loss tells it, and three rows are as few as chance leaves out.
#   note: Nothing is trained. The surprise is in powers of ten, less the power of ten of how many labels a side has, and
#     0 where chance explains a label going missing. A fixed line of 0.1 on the score misses the rare kind.
#   comparison:
#     kind: Recorded conditions
#     metric: Surprise of labels missing
#     definition: How surprising it is that one side holds none of the labels that the other has, in powers of ten. It
#       is 0 where chance alone could leave them out.
#     direction: Higher is better where a kind vanished or turned up, and lower for a fresh sample and for three rows
#     conditions:
#     - {label: "A kind of 5% gone", path: *gone, format: number}
#     - {label: "A new kind in a tenth of the orders", path: *new, format: number}
#     - {label: "A kind of 0.4% gone", path: *rare, format: number}
#     - label: "Three rows of a kind gone"
#       path: [checks, missed_from_current of three rows of a kind gone, value]
#       format: number
#     - label: "Three rows of a new kind"
#       path: [checks, missed_from_reference of three rows of a new kind, value]
#       format: number
#     - label: "Nothing moved, a kind gone"
#       path: [checks, missed_from_current of a fresh sample, value]
#       format: number
#     - label: "Nothing moved, a new kind"
#       path: [checks, missed_from_reference of a fresh sample, value]
#       format: number
# ---
#
# ## Example
#
# ```yaml
# kind: b
# total: 0.4
# ```
#
# ## Comparison
#
# Every move is compared with a profile of orders drawn as the usual ones are. A kind that vanishes or turns up must
# pass a surprise of 6, and a fresh sample and three rows stay under 0.5 and 0.01. The rare kind is compared with a
# profile of orders that hold it, and its score must stay under 0.1 while the surprise of its loss passes 2.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Category"]
# conditions = ["unseen-values", "transformations", "fresh-records", "limited-information"]
# ///

import numpy as np
import polars as pl
import relflow as rf

USUAL = {"a": 0.60, "b": 0.25, "c": 0.10, "d": 0.05}
GONE = {"a": 0.6316, "b": 0.2632, "c": 0.1052, "d": 0.0}
NEW = {"a": 0.50, "b": 0.25, "c": 0.10, "d": 0.05, "e": 0.10}


class Order(rf.Model):
    kind = rf.Category
    total = rf.Number(predict=True)


def orders(rng, shares, count=10_000):
    """Orders whose kind is drawn with these shares, and a total that no kind tells."""
    kinds, weights = list(shares), np.array(list(shares.values()))
    kind = rng.choice(kinds, count, p=weights / weights.sum())
    return pl.DataFrame({"kind": kind.tolist(), "total": rng.normal(size=count)})


def planted(rng, kind, rows=3, count=10_000):
    """Usual orders, but for exactly `rows` of them, at places drawn from `rng`, of a kind no other order has."""
    found = orders(rng, USUAL, count)
    places = set(rng.choice(count, rows, replace=False).tolist())
    kinds = [kind if place in places else each for place, each in enumerate(found["kind"])]
    return found.with_columns(kind=pl.Series(kinds))


def evidence(seed=91901):
    rng = np.random.default_rng(seed)
    usual = Order().profile(orders(rng, USUAL))

    def drift(current, reference=usual):
        """The score of the kinds of `current` against those of `reference`, and its measures by name."""
        found = current.drift(reference)
        row = found.row(by_predicate=(pl.col("field") == "/kind") & (pl.col("part") == "values"), named=True)
        return row["score"], {each["name"]: each["value"] for each in row["measures"]}

    def profile(shares):
        return Order().profile(orders(rng, shares))

    fresh = drift(profile(USUAL))[1]
    yield "vanished_mass of a fresh sample", fresh["vanished_mass"], "<", 0.001
    yield "missed_from_current of a fresh sample", fresh["missed_from_current"], "<", 0.5
    yield "missed_from_reference of a fresh sample", fresh["missed_from_reference"], "<", 0.5
    gone = drift(profile(GONE))[1]
    yield "vanished_mass when d disappears", gone["vanished_mass"], ">", 0.03
    yield "missed_from_current when d disappears", gone["missed_from_current"], ">", 6
    new = drift(profile(NEW))[1]
    yield "missed_from_reference of a new kind at a tenth", new["missed_from_reference"], ">", 6
    yield "unseen share of a new kind at a tenth", new["unseen"], ">", 0.07
    yield "missed_from_current when only a new kind came", new["missed_from_current"], "<", 0.5
    rare = profile({"a": 0.996, "b": 0.004})
    score, lost = drift(profile({"a": 1.0}), rare)
    yield "score of a 0.4% kind gone which a fixed 0.1 line on the score misses", score, "<", 0.1
    yield "vanished_mass of a 0.4% kind gone", lost["vanished_mass"], ">", 0.001
    yield "missed_from_current of a 0.4% kind gone", lost["missed_from_current"], ">", 2
    reference = Order().profile(planted(rng, "f"))
    few = drift(Order().profile(planted(rng, "e")), reference)[1]
    yield "missed_from_current of three rows of a kind gone", few["missed_from_current"], "<", 0.01
    yield "missed_from_reference of three rows of a new kind", few["missed_from_reference"], "<", 0.01
