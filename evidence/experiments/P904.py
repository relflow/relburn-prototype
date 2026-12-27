# %% [markdown]
# ---
# evidence-id: P904
# title: &question Does a profile see labels move, and count the ones it never saw?
# description: Move the labels of orders one field at a time, and compare each profile with that of the usual orders.
# evidence-group: Profile
# evidence-readout:
# - label: The top kind more common
#   metric: &top [checks, score of a top kind that doubles its share, value]
#   format: number
# - {label: New kinds, metric: &new [checks, error of a tenth of new kinds, value], format: error}
# evidence-review:
#   question: *question
#   modeling: An order has a kind, tags, a region, a tier and a mark for gifts, each a field of labels of another type.
#     One of them at a time is moved in 10,000 orders, whose profile is compared with that of 10,000 usual ones.
#   note: Nothing is trained. A score of 0.1 is the line for a move that matters, about ten points of share moved
#     between two labels.
#   comparison:
#     kind: Recorded conditions
#     metric: Drift score
#     definition: How far a field's values moved from one profile to another, from 0 for nothing to 1 for nothing in
#       common, less what sampling alone gives.
#     direction: Higher is better for a move, and lower where nothing moved
#     conditions:
#     - {label: "A Category, its top label twice as common", path: *top, format: number}
#     - {label: "A Set, with twice as many members", path: [checks, score of twice as many tags, value], format: number}
#     - label: "A Group, with half as many labels again"
#       path: [checks, score of half as many regions again, value]
#       format: number
#     - label: "An Enum, a tenth of it in another label"
#       path: [checks, score of gold for a tenth more orders, value]
#       format: number
#     - label: "A Boolean, true for 0.15 more"
#       path: [checks, score of gifts for 0.15 more orders, value]
#       format: number
#     - {label: Nothing moved, path: [checks, largest score when nothing moved, value], format: number}
# ---
#
# ## Example
#
# ```yaml
# kind: k17
# tags: [t4, t31]
# region: r3
# tier: gold
# gift: false
# total: 0.4
# ```
#
# ## Comparison
#
# Every score is against the same profile of usual orders. Each move must score over 0.1, and a fresh sample of usual
# orders under half of that. Of kinds that the usual orders never had, the profile must also count how many orders have
# one.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Category", "Set", "Group", "Enum", "Boolean"]
# conditions = ["unseen-values", "transformations", "fresh-records"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Order(rf.Model):
    kind = rf.Category
    tags = rf.Set
    region = rf.Group(8)
    tier = rf.Enum("bronze", "silver", "gold")
    gift = rf.Boolean
    total = rf.Number(predict=True)


def orders(rng, top=0.2, new=0.0, tags=2, regions=20, gold=0.1, gift=0.2, count=10_000):
    kind = np.where(rng.random(count) < top, 0, 1 + 199 * rng.random(count) ** 2).astype(int)
    kind = np.where(rng.random(count) < new, 1000 + kind, kind)
    tagged = rng.integers(50, size=(count, 20)), rng.poisson(tags, count)
    return pl.DataFrame(
        {
            "kind": [f"k{which}" for which in kind],
            "tags": [[f"t{which}" for which in drawn[:some]] for drawn, some in zip(*tagged, strict=True)],
            "region": [f"r{which}" for which in rng.integers(regions, size=count)],
            "tier": rng.choice(["bronze", "silver", "gold"], count, p=[0.7 - gold, 0.3, gold]),
            "gift": rng.random(count) < gift,
            "total": rng.normal(size=count),
        }
    )


def evidence(seed=90401):
    rng = np.random.default_rng(seed)
    usual = Order().profile(orders(rng))

    def drift(field, **moved):
        found = Order().profile(orders(rng, **moved)).drift(usual)
        return found.row(by_predicate=(pl.col("field") == field) & (pl.col("part") == "values"), named=True)

    yield "score of a top kind that doubles its share", drift("/kind", top=0.4)["score"], ">", 0.1
    yield "score of twice as many tags", drift("/tags", tags=4)["score"], ">", 0.1
    yield "score of half as many regions again", drift("/region", regions=30)["score"], ">", 0.1
    yield "score of gold for a tenth more orders", drift("/tier", gold=0.2)["score"], ">", 0.1
    yield "score of gifts for 0.15 more orders", drift("/gift", gift=0.35)["score"], ">", 0.1
    still = max(drift(field)["score"] for field in ("/kind", "/tags", "/region", "/tier", "/gift"))
    yield "largest score when nothing moved", still, "<", 0.05
    unseen = {each["name"]: each["value"] for each in drift("/kind", new=0.1)["measures"]}["unseen"]
    yield "error of a tenth of new kinds", abs(unseen - 0.1), "<", 0.015
