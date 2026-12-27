# %% [markdown]
# ---
# evidence-id: P007
# title: &question Can it tell how spread out a list is?
# description: Predict the variance of eight raw values, which takes their center and the distances from it.
# evidence-group: Aggregation
# evidence-readout:
# - {label: New lists, metric: &new [checks, variance explained on new lists, value], format: percent}
# - label: Gap between a wide and a narrow list
#   metric: [checks, gap between two spreads around one center, value]
#   format: number
# evidence-review:
#   question: *question
#   modeling: Each record is a list of eight values with a center and a spread of its own, and the model predicts their
#     variance. It sees the raw values alone, so it has to find the center and the distances from it by itself.
#   note: Every list holds eight values.
#   comparison:
#     kind: Before and after
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the answers. One is exact, and zero is no better
#       than answering with their mean.
#     direction: Higher is better
#     domain: [0, 1]
#     conditions:
#     - {label: Before training, path: [checks, variance explained before training, value], format: percent}
#     - {label: After training, path: *new, format: percent}
# ---
#
# ## Example
#
# ```yaml
# items:
#   [{value: 0.1}, {value: 0.4}, {value: -0.2}, {value: 0.9}, {value: 0.3}, {value: 0.6}, {value: 0.2}, {value: 0.5}]
# variance: 0.0975
# ```
#
# ## Comparison
#
# New lists are drawn as those in training. Then two lists share their center and their shape, but not their scale: one
# has a variance of 0.04 and one of 1.1. A model that reads the average alone would answer the same for both.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "computation"
# types = ["Number"]
# conditions = ["transformations"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Item(rf.Branch):
    value = rf.Number


class Spread(rf.Model):
    items = Item(length=8, layers=2)
    variance = rf.Number(predict=True)


def lists(values):
    """A record for each row of values."""
    return pl.DataFrame(
        {"items": [[{"value": each} for each in row] for row in values], "variance": values.var(axis=1)}
    )


def drawn(count, rng):
    center, scale = rng.uniform(-0.8, 0.8, (count, 1)), rng.uniform(0.12, 1.25, (count, 1))
    return lists(center + scale * rng.normal(size=(count, 8)))


def evidence(seed=3504):
    rng = np.random.default_rng(seed)
    train, test = drawn(1280, rng), drawn(640, rng)
    model = Spread(width=32, heads=4, layers=2)

    def said(rows):
        return model.predict(rows)["variance"].struct["value"].to_numpy()

    def explained(rows):
        return 1 - np.mean((said(rows) - rows["variance"].to_numpy()) ** 2) / rows["variance"].var()

    model.fit(train, steps=0, seed=seed)
    yield "variance explained before training", explained(test), "<", 0.5
    model.fit(train, epochs=45, learning_rate=0.001, seed=seed)
    yield "variance explained on new lists", explained(test), ">", 0.9
    narrow, wide = said(lists(0.3 + np.array([[0.3], [1.6]]) * np.linspace(-1, 1, 8)))
    yield "gap between two spreads around one center", wide - narrow, ">", 0.65
