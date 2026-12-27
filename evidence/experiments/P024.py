# %% [markdown]
# ---
# evidence-id: P024
# title: &question Does it copy by position where position gives the answer away?
# description: Ask for values by ID while the places of the questions already tell which value is meant.
# evidence-group: Relational
# evidence-readout:
# - {label: IDs in place, metric: &intact [checks, error with the IDs in place, value], format: error}
# - {label: IDs exchanged, metric: &swapped [checks, error with the IDs exchanged, value], format: error}
# evidence-review:
#   question: *question
#   modeling: Each record lists two sources, each an ID and its value, and then two questions in the same order, each
#     with the ID of a source and its value hidden. The IDs say which value to give, and so does the place alone.
#   note: This is a warning about tasks, not a praise of the model. One whose questions stand in the order of their
#     answers does not show that IDs are looked up.
#   comparison:
#     kind: Controlled comparison
#     metric: Error, as a share of answering zero
#     definition: The root of the mean squared error at the questions over that of answering zero each time.
#     direction: A model that copies by position does as well with the IDs exchanged, and one that looks them up does
#       not
#     conditions:
#     - {label: Each question has the ID of its place, path: *intact, format: number}
#     - {label: The two questions exchange their IDs, path: *swapped, format: number}
# ---
#
# ## Example
#
# ```yaml
# memory:
# - {id: k-07-a, value: 0.4, asked: false}
# - {id: k-07-b, value: -0.9, asked: false}
# - {id: k-07-a, value: 0.4, asked: true}
# - {id: k-07-b, value: -0.9, asked: true}
# ```
#
# ## Comparison
#
# In a second test the two questions exchange their IDs and keep their places and their answers. By ID every answer is
# now the other one.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "structure"
# types = []
# conditions = ["changed-associations"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Entry(rf.Branch):
    id = rf.Hash
    value = rf.Number(task=rf.reconstruct(query="asked"))
    asked = rf.Boolean


class Memory(rf.Model):
    memory = Entry(length=4, layers=2)


def memories(count, rng, name, exchanged=False):
    values = rng.uniform(-1, 1, (count, 2))
    rows = []
    for row, (one, other) in enumerate(values):
        a, b = f"{name}-{row}-a", f"{name}-{row}-b"
        sources = [{"id": a, "value": one, "asked": False}, {"id": b, "value": other, "asked": False}]
        asked = [{"id": b if exchanged else a, "value": one, "asked": True}]
        rows.append([*sources, *asked, {"id": a if exchanged else b, "value": other, "asked": True}])
    return pl.DataFrame({"memory": rows})


def evidence(seed=17):
    rng = np.random.default_rng(seed)
    model = Memory(width=64, heads=4, layers=2)
    model.fit(memories(2048, rng, "train"), epochs=50, batch_size=128, learning_rate=0.003, seed=seed)

    def error(test):
        answers = model.predict(test)["memory"].explode().struct["value"].struct["value"].to_numpy()
        items = test["memory"].explode().struct
        asked, value = items["asked"].to_numpy(), items["value"].to_numpy()
        return np.sqrt(np.mean((answers[asked] - value[asked]) ** 2) / np.mean(value[asked] ** 2))

    yield "error with the IDs in place", error(memories(1024, rng, "test")), "<", 0.25
    yield "error with the IDs exchanged", error(memories(1024, rng, "test", exchanged=True)), "<", 0.25
