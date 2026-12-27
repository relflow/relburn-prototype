# %% [markdown]
# ---
# evidence-id: P021
# title: &question Can it recognize matching IDs it has never seen?
# description: Tell whether two IDs are the same, where every ID is new, by reading them through hashes.
# evidence-group: Identity
# evidence-readout:
# - {label: Read through hashes, metric: &hashes [checks, ranking of pairs read through hashes, value], format: auc}
# - {label: Read as categories, metric: &labels [checks, ranking of pairs read as categories, value], format: auc}
# evidence-review:
#   question: *question
#   modeling: Each record holds two IDs, and the model predicts whether they are the same, which they are in half the
#     records. No ID of a record is ever seen in another, in training or after. One model reads the IDs through hashes.
#     The other reads them as categories, for which every new ID is the same unknown.
#   note: The IDs of a pair stand in two fields of one record. Finding an ID in a list is another question.
#   comparison:
#     kind: Controlled comparison
#     metric: Ranking of matching pairs above others
#     definition: How often a matching pair gets a higher chance than another, ties counting half. One half is chance.
#     direction: Higher is better through hashes, and no better than chance as categories
#     domain: [0, 1]
#     conditions:
#     - {label: Read through hashes, path: *hashes, format: auc}
#     - {label: Read as categories, path: *labels, format: auc}
# ---
#
# ## Example
#
# ```yaml
# left: test-00712
# right: test-00712
# same: true
# ```
#
# ## Comparison
#
# Both models have the same shape and the same training. The one that reads categories has nothing to go by, so if it
# did better than chance, something else would give the answers away.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "structure"
# types = ["Category", "Hash"]
# conditions = ["unseen-identities", "representations"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Hashed(rf.Model):
    left = rf.Hash
    right = rf.Hash
    same = rf.Boolean(predict=True)


class Labelled(rf.Model):
    left = rf.Category
    right = rf.Category
    same = rf.Boolean(predict=True)


def pairs(count, rng, name):
    same = rng.integers(2, size=count) == 1
    left = [f"{name}-{row:05d}" for row in range(count)]
    right = [one if alike else f"{one}-other" for one, alike in zip(left, same, strict=True)]
    turned = rng.integers(2, size=count) == 1  # so that a longer ID is on either side
    swapped = [(b, a) if turn else (a, b) for a, b, turn in zip(left, right, turned, strict=True)]
    return pl.DataFrame({"left": [a for a, _ in swapped], "right": [b for _, b in swapped], "same": same})


def evidence(seed=29):
    rng = np.random.default_rng(seed)
    train, test = pairs(4096, rng, "train"), pairs(2048, rng, "test")

    def ranking(model):
        model.fit(train, epochs=20, batch_size=128, learning_rate=0.003, seed=seed)
        chance, same = model.predict(test)["same"].struct["probability"].to_numpy(), test["same"].to_numpy()
        return np.mean(chance[same][:, None] > chance[~same]) + np.mean(chance[same][:, None] == chance[~same]) / 2

    yield "ranking of pairs read through hashes", ranking(Hashed(width=48, heads=4, layers=2)), ">", 0.95
    yield "ranking of pairs read as categories", ranking(Labelled(width=48, heads=4, layers=2)), "<", 0.6
