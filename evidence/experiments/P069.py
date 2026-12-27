# %% [markdown]
# ---
# evidence-id: P069
# title: &question Does declaring a class teach the model what it means?
# description: Learn four declared labels from opaque names, one of them only after the others.
# evidence-group: Representation
# evidence-readout:
# - label: "The held back label, declared"
#   metric: &declared [checks, accuracy on the label held back, value]
#   format: percent
# - label: "The held back label, taught"
#   metric: &taught [checks, accuracy on the label once it is taught, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record holds a route and a channel, whose names mean nothing, and the model predicts which of four
#     declared labels the two make together. At first one label is held back from the training records, though it is
#     declared and may be predicted. Then training goes on with all four.
#   note: Every combination of a route and a channel makes one label, so nothing is left to chance.
#   comparison:
#     kind: Before and after
#     metric: Accuracy
#     definition: The share of new records whose label is named right. Guessing gets a quarter.
#     direction: Higher is better once a label is taught
#     domain: [0, 1]
#     conditions:
#     - label: The three labels taught first
#       path: [checks, accuracy on the three labels taught first, value]
#       format: percent
#     - {label: "The fourth, declared", path: *declared, format: percent}
#     - {label: "The fourth, taught", path: *taught, format: percent}
# ---
#
# ## Example
#
# ```yaml
# route: cove
# channel: store
# label: amber
# ```
#
# ## Comparison
#
# A declared label takes part in every answer from the start, but only examples say when it is right. Once they do, the
# three others must not be forgotten.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Enum"]
# conditions = ["unseen-values", "limited-information", "training-updates"]
# ///

import numpy as np
import polars as pl
import relflow as rf

ROUTES = ("arch", "bay", "cove", "dune", "elm", "ford", "glen", "hill")
LABELS = ("amber", "blue", "coral", "green")


class Route(rf.Model):
    route = rf.Enum(*ROUTES)
    channel = rf.Enum("web", "store")
    label = rf.Enum(*LABELS, predict=True)


def records(count, rng):
    route, channel = rng.integers(8, size=count), rng.integers(2, size=count)
    label = (route + 2 * channel) % 4
    names = {
        "route": np.array(ROUTES)[route],
        "channel": np.where(channel, "store", "web"),
        "label": np.array(LABELS)[label],
    }
    return pl.DataFrame(names)


def evidence(seed=6901):
    rng = np.random.default_rng(seed)
    train, test, held = records(4096, rng), records(2048, rng), pl.col("label") == "green"
    model = Route(width=64, heads=2)

    def accuracy(rows):
        return (model.predict(rows)["label"].struct["value"].cast(pl.String) == rows["label"]).mean()

    model.fit(train.filter(~held), epochs=8, learning_rate=0.002, seed=seed)
    yield "accuracy on the three labels taught first", accuracy(test.filter(~held)), ">", 0.95
    yield "accuracy on the label held back", accuracy(test.filter(held)), "<", 0.05
    model.fit(train, epochs=8, learning_rate=0.002, seed=seed)
    yield "accuracy on the label once it is taught", accuracy(test.filter(held)), ">", 0.95
    yield "accuracy on the first three after the fourth", accuracy(test.filter(~held)), ">", 0.95
