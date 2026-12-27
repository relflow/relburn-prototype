# %% [markdown]
# ---
# evidence-id: P050
# title: &question Can a trained model lose an input and make the best of the other?
# description: Delete one of two related inputs of a trained model, train on, and compare with the best that one allows.
# evidence-group: Mutations
# evidence-readout:
# - {label: Just deleted, metric: &deleted [checks, error once an input is deleted, value], format: error}
# - {label: After training on, metric: &after [checks, error after training on without it, value], format: error}
# evidence-review:
#   question: *question
#   modeling: The model learns y = a + b, where b itself follows a, as 0.9a and something of its own. Then `delete`
#     takes b away, and training goes on with a alone. The best that a allows is to answer 1.9a, since b would have gone
#     along.
#   note: To answer a alone, as if b were always zero, is too little.
#   comparison:
#     kind: Baseline reference
#     metric: Error, in standard deviations of y
#     definition: The root of the mean squared error over the standard deviation of y. Zero is exact, and one is no
#       better than answering with the mean.
#     direction: Lower is better, down to what a alone allows
#     conditions:
#     - {label: Both inputs, path: [checks, error with both inputs, value], format: number}
#     - {label: b just deleted, path: *deleted, format: number}
#     - {label: After training on without b, path: *after, format: number}
#     - {label: The best that a allows, path: [checks, error of the best without it, value], format: number}
# ---
#
# ## Example
#
# ```yaml
# a: 0.5
# b: 0.1
# y: 0.6
# ```
#
# ## Comparison
#
# Without b the model is first too careful, and has to learn that a now speaks for both. If b is added back later,
# nothing of what was learned about it may come back with it.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "training"
# types = []
# conditions = ["training-updates", "missing-inputs"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Sum(rf.Model):
    a = rf.Number
    b = rf.Number
    y = rf.Number(predict=True)


def records(count, rng):
    a, own = rng.uniform(-1, 1, (2, count))
    b = 0.9 * a + 0.44 * own
    return pl.DataFrame({"a": a, "b": b, "y": a + b})


def evidence(seed=5001):
    rng = np.random.default_rng(seed)
    train, test = records(4096, rng), records(2048, rng)
    model = Sum(width=32, heads=4)
    model.fit(train, epochs=16, batch_size=128, learning_rate=0.003, seed=seed)

    def error(said):
        return np.sqrt(((said - test["y"]) ** 2).mean()) / test["y"].std()

    def answers():
        return model.predict(test)["y"].struct["value"]

    yield "error with both inputs", error(answers()), "<", 0.1
    model.delete(rf.get("/b"))
    yield "error once an input is deleted", error(answers()), ">", 0.25
    model.fit(train, epochs=16, batch_size=128, learning_rate=0.003, seed=seed)
    after, best = error(answers()), error(1.9 * test["a"])
    yield "error after training on without it", after, "<", 0.25
    yield "error of the best without it", best, ">", 0.2
    yield "error after training on as a multiple of the best", after / best, "<", 1.05
    rf.seed(seed)
    model.extend(rf.get("/"), b=rf.Number)
    yield "error with the input back and nothing learned of it", error(answers()), ">", 0.2
