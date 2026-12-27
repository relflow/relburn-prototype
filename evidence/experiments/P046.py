# %% [markdown]
# ---
# evidence-id: P046
# title: &question Do edits that ask nothing new leave a trained model as it was?
# description: Describe a field, add and delete an unused one, read another column and use a file, and compare every
#   prediction.
# evidence-group: Mutations
# evidence-readout:
# - {label: Another column, metric: &column [checks, largest change from reading another column, value], format: error}
# - {label: A file, metric: &file [checks, largest change from saving and loading, value], format: error}
# evidence-review:
#   question: *question
#   modeling: The model learns y, the sum of a number and an offset that a code names. Then its number gets a
#     description, an inactive field comes and goes, the number is read from another column, and the model is saved and
#     loaded, one after the other and without any training.
#   note: Resetting the whole model is the one edit here that has to change what it says.
#   comparison:
#     kind: Before and after
#     metric: Largest change of a prediction
#     definition: The largest distance between a prediction and what the model said before any edit, in standard
#       deviations of y.
#     direction: Zero, except after a reset
#     conditions:
#     - {label: A description, path: [checks, largest change from describing a field, value], format: number}
#     - {label: An inactive field, path: [checks, largest change from adding an inactive field, value], format: number}
#     - {label: Another column, path: *column, format: number}
#     - {label: A file, path: *file, format: number}
#     - {label: A reset, path: [checks, largest change from resetting everything, value], format: number}
# ---
#
# ## Example
#
# ```yaml
# x: -0.31
# code: offset 0.75
# y: 0.44
# ```
#
# ## Comparison
#
# Every edit is held against the predictions of the trained model, for the same new records.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "training"
# types = []
# conditions = ["training-updates"]
# ///

import tempfile

import numpy as np
import polars as pl
import relflow as rf


class Line(rf.Model):
    x = rf.Number
    code = rf.Category
    y = rf.Number(predict=True)


def records(count, rng):
    x, offset = rng.uniform(-1, 1, count), rng.choice([-0.75, -0.25, 0.25, 0.75], count)
    return pl.DataFrame({"x": x, "code": [f"offset {each}" for each in offset], "y": x + offset})


def evidence(seed=4601):
    rng = np.random.default_rng(seed)
    train, test, x = records(4096, rng), records(2048, rng), rf.get("/x")
    model = Line(width=32, heads=4)
    model.fit(train, epochs=16, batch_size=128, learning_rate=0.003, seed=seed)
    before = model.predict(test)["y"].struct["value"]
    yield "variance explained", 1 - ((before - test["y"]) ** 2).mean() / test["y"].var(), ">", 0.94

    def change(model, rows=test):
        return (model.predict(rows)["y"].struct["value"] - before).abs().max() / test["y"].std()

    model.update(x, description="The same number as before")
    yield "largest change from describing a field", change(model), "<", 1e-6
    model.extend(rf.get("/"), spare=rf.Number(active=False))
    yield "largest change from adding an inactive field", change(model), "<", 1e-6
    model.delete(rf.get("/spare"))
    yield "largest change from deleting it again", change(model), "<", 1e-6
    model.update(x, source="renamed")
    renamed = test.rename({"x": "renamed"})
    yield "largest change from reading another column", change(model, renamed), "<", 1e-6
    with tempfile.NamedTemporaryFile(suffix=".rf") as file:
        loaded = rf.load(model.save(file.name))
    yield "largest change from saving and loading", change(loaded, renamed), "<", 1e-6
    rf.seed(seed)
    model.reset(rf.get("/"), descendants=True)
    yield "largest change from resetting everything", change(model, renamed), ">", 0.5
