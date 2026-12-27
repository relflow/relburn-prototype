# %% [markdown]
# ---
# evidence-id: P073
# title: &question Do embeddings learned without labels help where only few have one?
# description: Classify records from eight labels a class through the vectors of a model that never saw a label.
# evidence-group: Representation
# evidence-readout:
# - label: After filling in fields
#   metric: &trained [checks, accuracy from trained embeddings, value]
#   format: percent
# - label: Before any training
#   metric: &untrained [checks, accuracy from untrained embeddings, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record holds two noisy codes and a list of 16 numbers, of which two lean towards one of four hidden
#     classes. The model learns to fill in fields that are hidden from it, and writes a vector for each record. Then
#     eight labeled records of each class give it a center, and a new record gets the class of the nearest.
#   note: The class itself is never shown to the model, nor that there are four.
#   comparison:
#     kind: Controlled comparison
#     metric: Accuracy
#     definition: The share of new records whose class is that of the nearest center. Guessing gets a quarter.
#     direction: Higher is better
#     domain: [0, 1]
#     conditions:
#     - {label: Before any training, path: *untrained, format: percent}
#     - {label: After filling in fields, path: *trained, format: percent}
#     - label: After filling in fields of mixed up records
#       path: [checks, accuracy from embeddings of mixed up records, value]
#       format: percent
# ---
#
# ## Example
#
# ```yaml
# first: dune
# second: cove
# numbers: [-0.9, 1.2, 0.4, -2.6, 1.8]
# ```
#
# ## Comparison
#
# A third model trains on records whose fields come from different records. It sees the same values, and nothing by
# which one field tells of another, so what it learns should help less.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "training"
# types = []
# conditions = ["changed-associations", "transfer", "objectives"]
# ///

import numpy as np
import polars as pl
import relflow as rf

CODES = ("arch", "bay", "cove", "dune", "elm", "ford", "glen", "hill")
HIDDEN = rf.reconstruct(rate=0.35)


class Views(rf.Model):
    first = rf.Enum(*CODES, task=HIDDEN)
    second = rf.Enum(*CODES, task=HIDDEN)
    numbers = rf.Vector(size=16, task=HIDDEN)


def records(count, rng):
    """Records, and the hidden class of each."""
    kind = rng.permutation(np.arange(count) % 4)
    codes = [np.where(rng.random(count) < 0.25, rng.integers(4, size=count), kind) for _ in range(2)]
    first, second = (np.array(CODES)[2 * code + rng.integers(2, size=count)] for code in codes)
    numbers = rng.normal(0, 2, (count, 16))
    numbers[:, :2] = np.stack([2 * (kind // 2) - 1, 2 * (kind % 2) - 1], axis=1) + rng.normal(0, 0.8, (count, 2))
    return pl.DataFrame({"first": first, "second": second, "numbers": numbers}), kind


def evidence(seed=7301):
    rng = np.random.default_rng(seed)
    (train, _), (few, kinds), (test, truth) = records(4096, rng), records(32, rng), records(2048, rng)

    def accuracy(rows, **training):
        model = Views(width=64, heads=2, embed=True)
        model.fit(rows, learning_rate=0.002, seed=seed, **training)
        known, new = (model.predict(asked)["embedding"].to_numpy() for asked in (few, test))
        centers = np.stack([known[kinds == kind].mean(axis=0) for kind in range(4)])
        return np.mean(np.square(new[:, None] - centers).sum(axis=2).argmin(axis=1) == truth)

    untrained, trained = accuracy(train, steps=0), accuracy(train, epochs=20)
    yield "accuracy from trained embeddings", trained, ">", 0.77
    yield "accuracy from untrained embeddings", untrained, "<", 0.77
    yield "accuracy gained by training", trained - untrained, ">", 0.05
    mixed = train.with_columns(pl.col("first").shuffle(seed), pl.col("second").shuffle(seed + 1))
    yield "accuracy from embeddings of mixed up records", accuracy(mixed, epochs=20), "<", 0.77
