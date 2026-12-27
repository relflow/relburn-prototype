# %% [markdown]
# ---
# evidence-id: P049
# title: &question Can an input be switched off and on again without training?
# description: Switch an input of a trained model off and on, also through a file and for the length of a block.
# evidence-group: Mutations
# evidence-readout:
# - {label: Both inputs, metric: &both [checks, error with both inputs, value], format: error}
# - {label: b switched off, metric: &off [checks, error with b switched off, value], format: error}
# evidence-review:
#   question: *question
#   modeling: The model learns y = a + b from two numbers between -1 and 1. Then `update` switches b off, and on again,
#     without any training in between. The same is done to a model loaded from a file that was saved with b off, and by
#     `override`, which switches b off for the length of a `with` block, one that ends in an exception.
#   note: Without b, a alone leaves an error of 0.71.
#   comparison:
#     kind: Before and after
#     metric: Error, in standard deviations of y
#     definition: The root of the mean squared error over the standard deviation of y. Zero is exact, and one is no
#       better than answering with the mean.
#     direction: Lower is better with both inputs, and with b off it can only be as good as a alone
#     conditions:
#     - {label: Both inputs, path: *both, format: number}
#     - {label: b switched off, path: *off, format: number}
#     - {label: b switched on again, path: [checks, error with b switched on again, value], format: number}
# ---
#
# ## Example
#
# ```yaml
# a: 0.4
# b: -0.9
# y: -0.5
# ```
#
# ## Comparison
#
# While b is off its values must change nothing, and the error must rise to about what a alone can do. Once b is on
# again every answer must be what it was, bit for bit.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "training"
# types = []
# conditions = ["training-updates"]
# ///

import contextlib
import tempfile

import numpy as np
import polars as pl
import relflow as rf


class Model(rf.Model):
    a = rf.Number
    b = rf.Number
    y = rf.Number(predict=True)


def records(count, rng):
    a, b = rng.uniform(-1, 1, (2, count))
    return pl.DataFrame({"a": a, "b": b, "y": a + b})


def evidence(seed=4901):
    rng = np.random.default_rng(seed)
    train, test, b = records(2048, rng), records(2048, rng), rf.get("/b")
    model = Model(width=32, heads=4)
    model.fit(train, epochs=32, batch_size=128, learning_rate=0.003, seed=seed)

    def said(model, rows=test):
        return model.predict(rows)["y"].struct["value"].to_numpy()

    def error(values):
        return np.sqrt(np.mean((values - test["y"].to_numpy()) ** 2)) / test["y"].std()

    def change(values, before):
        return np.abs(values - before).max()

    on = said(model)
    yield "error with both inputs", error(on), "<", 0.25

    model.update(b, active=False)
    off = said(model)
    yield "error with b switched off", error(off), ">", 0.6
    yield (
        "change from negating b while it is off",
        change(said(model, test.with_columns(b=-pl.col("b"))), off),
        "<",
        1e-9,
    )
    with tempfile.NamedTemporaryFile(suffix=".rf") as file:
        model.save(file.name)
        loaded = rf.load(file.name)

    model.update(b, active=True)
    yield "error with b switched on again", error(said(model)), "<", 0.25
    yield "change from before", change(said(model), on), "<", 1e-9
    loaded.update(b, active=True)
    yield "change from before in a model from a file", change(said(loaded), on), "<", 1e-9

    with contextlib.suppress(LookupError), model.override(b, active=False):
        yield "change from b off in a block", change(said(model), off), "<", 1e-9
        raise LookupError
    yield "change from before once the block has raised", change(said(model), on), "<", 1e-9
