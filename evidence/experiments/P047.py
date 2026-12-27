# %% [markdown]
# ---
# evidence-id: P047
# title: &question Can a trained model take on another target without losing the ones it has?
# description: Add a third target to a model trained on two, train on, and follow all three.
# evidence-group: Mutations
# evidence-readout:
# - label: The new target
#   metric: &new [checks, variance of the new target explained after training on, value]
#   format: percent
# - label: The old targets
#   metric: &old [checks, least variance of an old target explained after training on, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: The model learns u = a + 2b and v = 2a - b from two numbers. Then `extend` adds w = 3a + b as a target,
#     and training goes on with all three.
#   note: The three targets are different sums of the same two inputs, so what is learned for one can serve another. A
#     target that was just added has random weights, which explain a little of it by luck.
#   comparison:
#     kind: Before and after
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the answers. Zero is no better than their mean.
#     direction: Higher is better
#     domain: [0, 1]
#     conditions:
#     - label: "The new target, just added"
#       path: [checks, variance of the new target explained at once, value]
#       format: percent
#     - {label: "The new target, after training on", path: *new, format: percent}
#     - label: "The worse old target, before"
#       path: [checks, least variance of an old target explained before, value]
#       format: percent
#     - {label: "The worse old target, after training on", path: *old, format: percent}
# ---
#
# ## Example
#
# ```yaml
# a: 0.4
# b: -0.9
# u: -1.4
# v: 1.7
# w: 0.3
# ```
#
# ## Comparison
#
# Adding a target must not move what the model says of the other two. After more training it has to know all three.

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
    return pl.DataFrame({"a": a, "b": b, "u": a + 2 * b, "v": 2 * a - b, "w": 3 * a + b})


def evidence(seed=4701):
    rng = np.random.default_rng(seed)
    train, test = records(4096, rng), records(2048, rng)
    model = Two(width=32, heads=4)
    model.fit(train, epochs=16, batch_size=128, learning_rate=0.003, seed=seed)

    def said(name):
        return model.predict(test)[name].struct["value"]

    def explained(name):
        return 1 - ((said(name) - test[name]) ** 2).mean() / test[name].var()

    before = {name: said(name) for name in ("u", "v")}
    yield "least variance of an old target explained before", min(explained("u"), explained("v")), ">", 0.94
    rf.seed(seed)
    model.extend(rf.get("/"), w=rf.Number(predict=True))
    change = max((said(name) - answers).abs().max() / test[name].std() for name, answers in before.items())
    yield "largest change of an old answer from adding a target", change, "<", 1e-6
    model.fit(train, steps=0, seed=seed)
    yield "variance of the new target explained at once", explained("w"), "<", 0.36
    model.fit(train, epochs=8, batch_size=128, learning_rate=0.003, seed=seed)
    yield "variance of the new target explained after training on", explained("w"), ">", 0.94
    yield "least variance of an old target explained after training on", min(explained("u"), explained("v")), ">", 0.94
