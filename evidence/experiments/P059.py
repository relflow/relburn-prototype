# %% [markdown]
# ---
# evidence-id: P059
# title: &question Does a label that is let in later start out knowing nothing, and leave the rest alone?
# description: Let new shops and new regions into a trained model without a step of training, then train on them.
# evidence-group: Vocabulary
# evidence-readout:
# - label: New regions once let in
#   metric: &admitted [checks, accuracy on new shops once they are let in, value]
#   format: percent
# - label: New regions once learned
#   metric: &learned [checks, accuracy on new shops once they are learned, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record names a shop, and the model predicts the region it is in. It first trains on 64 shops of two
#     regions. Then records of 64 more shops in two more regions are encoded for training, which lets their names in
#     without a step. Last it trains on all of them.
#   note: Labels are let in while training, in the order they come. Validating and predicting let none in.
#   comparison:
#     kind: Before and after
#     metric: Accuracy
#     definition: The share of records whose region is named right.
#     direction: Higher is better once learned
#     domain: [0, 1]
#     conditions:
#     - {label: "New shops, let in", path: *admitted, format: percent}
#     - {label: "New shops, learned", path: *learned, format: percent}
#     - label: "First shops, after learning the new ones"
#       path: [checks, accuracy on the first shops after learning new ones, value]
#       format: percent
# ---
#
# ## Example
#
# ```yaml
# shop: shop-071
# region: east
# ```
#
# ## Comparison
#
# Letting names in must make room for them and move no answer about the first shops, not in the last digit. It cannot
# make the model right about new ones. Only training does, and the first shops must not be forgotten over it.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "training"
# types = ["Category"]
# conditions = ["unseen-identities", "unseen-values", "training-updates"]
# ///

import numpy as np
import polars as pl
import relflow as rf

REGIONS = ("north", "south", "east", "west")


class Shop(rf.Model):
    shop = rf.Category
    region = rf.Category(predict=True)


def records(count, rng, first, last):
    """Records of shops `first` to `last`. The first 64 are in the north or the south, and the others east or west."""
    shops = rng.integers(first, last, count)
    regions = [REGIONS[2 * (shop >= 64) + shop % 2] for shop in shops]
    return pl.DataFrame({"shop": [f"shop-{shop:03d}" for shop in shops], "region": regions})


def evidence(seed=5901):
    rng = np.random.default_rng(seed)
    old, new, later = records(1024, rng, 0, 64), records(1024, rng, 64, 128), records(4096, rng, 64, 128)
    model = Shop(width=32, heads=4)
    model.fit(records(4096, rng, 0, 64), epochs=6, learning_rate=0.002, seed=seed)

    def answers(rows):
        return model.predict(rows)["region"].struct["value"]

    def held():
        return len(model.profiled.learned("/shop")["labels"]) + len(model.profiled.learned("/region")["labels"])

    yield "accuracy on the first shops", (answers(old) == old["region"]).mean(), ">", 0.95
    model.validate(new)
    yield "names let in by validating and predicting", held() - 66, "<", 1

    before = answers(old)
    model.encode(later, strata="train")
    yield "names missing or extra once they are let in", abs(held() - 132), "<", 1
    yield "answers about the first shops that letting in moved", (answers(old) != before).sum(), "<", 1
    yield "accuracy on new shops once they are let in", (answers(new) == new["region"]).mean(), "<", 0.05

    model.fit(records(8192, rng, 0, 128), epochs=6, learning_rate=0.002, seed=seed)
    yield "accuracy on new shops once they are learned", (answers(new) == new["region"]).mean(), ">", 0.95
    yield "accuracy on the first shops after learning new ones", (answers(old) == old["region"]).mean(), ">", 0.95
