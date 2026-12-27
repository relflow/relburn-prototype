# %% [markdown]
# ---
# evidence-id: P048
# title: &question Can one target be learned over again without touching another?
# description: Reset one of two targets of a trained model, see that the other stays, and train on.
# evidence-group: Mutations
# evidence-readout:
# - label: Reset and learned again
#   metric: &again [checks, variance of the reset target explained after training on, value]
#   format: percent
# - label: Change of the other
#   metric: [checks, largest change of the other target from the reset, value]
#   format: error
# evidence-review:
#   question: *question
#   modeling: The model learns u = a + 2b and v = 2a - b from two numbers. Then `reset` starts u over, which has to lose
#     what was learned of u and of nothing else, and training goes on with both.
#   note: What the two targets share, such as how the inputs are read, is not u's own and stays. Random weights that
#     read it explain a little of u by luck.
#   comparison:
#     kind: Before and after
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the answers. Zero is no better than their mean,
#       and a target that starts over can be far below.
#     direction: Higher is better
#     conditions:
#     - {label: "u, before", path: [checks, variance of the target explained before its reset, value], format: percent}
#     - {label: "u, just reset", path: [checks, variance of the reset target explained at once, value], format: percent}
#     - {label: "u, after training on", path: *again, format: percent}
#     - label: "v, after training on"
#       path: [checks, variance of the other target explained after training on, value]
#       format: percent
# ---
#
# ## Example
#
# ```yaml
# a: 0.4
# b: -0.9
# u: -1.4
# v: 1.7
# ```
#
# ## Comparison
#
# The reset must take u back to knowing nothing and leave every answer about v as it was. After more training both are
# known again.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "training"
# types = []
# conditions = ["training-updates"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Two(rf.Model):
    a = rf.Number
    b = rf.Number
    u = rf.Number(predict=True)
    v = rf.Number(predict=True)


def records(count, rng):
    a, b = rng.uniform(-1, 1, (2, count))
    return pl.DataFrame({"a": a, "b": b, "u": a + 2 * b, "v": 2 * a - b})


def evidence(seed=4801):
    rng = np.random.default_rng(seed)
    train, test = records(4096, rng), records(2048, rng)
    model = Two(width=32, heads=4)
    model.fit(train, epochs=16, batch_size=128, learning_rate=0.003, seed=seed)

    def said(name):
        return model.predict(test)[name].struct["value"]

    def explained(name):
        return 1 - ((said(name) - test[name]) ** 2).mean() / test[name].var()

    other = said("v")
    yield "variance of the target explained before its reset", explained("u"), ">", 0.94
    rf.seed(seed)
    model.reset(rf.get("/u"))
    yield "variance of the reset target explained at once", explained("u"), "<", 0.36
    change = (said("v") - other).abs().max() / test["v"].std()
    yield "largest change of the other target from the reset", change, "<", 1e-6
    model.fit(train, epochs=8, batch_size=128, learning_rate=0.003, seed=seed)
    yield "variance of the reset target explained after training on", explained("u"), ">", 0.94
    yield "variance of the other target explained after training on", explained("v"), ">", 0.94
