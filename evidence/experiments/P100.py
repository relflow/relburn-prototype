# %% [markdown]
# ---
# evidence-id: P100
# title: &question Can an ordered target name a rank that training never showed?
# description: Predict ranks between those seen in training, as an Ordinal and as a Category.
# evidence-group: Representation
# evidence-readout:
# - label: "Ranks in between, as an Ordinal"
#   metric: &ordinal [checks, accuracy of an Ordinal on ranks in between, value]
#   format: percent
# - label: "Ranks in between, as a Category"
#   metric: &category [checks, accuracy of a Category on ranks in between, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record holds a signal, which is an integer rank and a little noise, and the model predicts the rank.
#     Training shows only the even ranks from -8 to 8. One model has the rank as an Ordinal, which knows its order, and
#     one as a Category, which can only name what it has seen.
#   note: Of the eight ranks in between, one or two may come out one too high or too low, depending on the seed, so the
#     limit is at 70%. Beyond the last rank seen, an Ordinal does not go on counting.
#   comparison:
#     kind: Controlled comparison
#     metric: Accuracy
#     definition: The share of new records whose rank is named exactly.
#     direction: Higher is better
#     domain: [0, 1]
#     conditions:
#     - label: "Ranks seen, Ordinal"
#       path: [checks, accuracy of an Ordinal on ranks it has seen, value]
#       format: percent
#     - {label: "Ranks in between, Ordinal", path: *ordinal, format: percent}
#     - label: "Ranks seen, Category"
#       path: [checks, accuracy of a Category on ranks it has seen, value]
#       format: percent
#     - {label: "Ranks in between, Category", path: *category, format: percent}
# ---
#
# ## Example
#
# ```yaml
# signal: 2.96
# rank: 3
# ```
#
# ## Comparison
#
# Both models learn the even ranks. The odd ones lie between two that they know, where only the ordered target has
# something to say.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Ordinal", "Category"]
# conditions = ["unseen-values", "representations"]
# ///

import numpy as np
import polars as pl
import relflow as rf


def records(count, rng, ranks):
    rank = rng.choice(ranks, count)
    return pl.DataFrame({"signal": rank + rng.normal(0, 0.05, count), "rank": rank})


def evidence(seed=10001):
    rng = np.random.default_rng(seed)
    seen, between = np.arange(-8, 9, 2), np.arange(-7, 8, 2)
    train = records(8192, rng, seen)
    for name, rank in (("an Ordinal", rf.Ordinal(predict=True)), ("a Category", rf.Category(predict=True))):
        model = rf.Model(width=64, heads=2, signal=rf.Number, rank=rank)
        model.fit(train, epochs=20, learning_rate=0.003, seed=seed)

        def accuracy(ranks, model=model):
            rows = records(2048, rng, ranks)
            return (model.predict(rows)["rank"].struct["value"].cast(pl.Int64) == rows["rank"]).mean()

        yield f"accuracy of {name} on ranks it has seen", accuracy(seen), ">", 0.95
        sign, limit = (">", 0.7) if name == "an Ordinal" else ("<", 0.001)
        yield f"accuracy of {name} on ranks in between", accuracy(between), sign, limit
