# %% [markdown]
# ---
# evidence-id: P038
# title: &question Can it tell a zero from a missing reading, and from one that is no number?
# description: Name the state of a single reading, which is zero, missing or NaN, from the reading alone.
# evidence-group: State
# evidence-readout:
# - label: The readings as they are
#   metric: &intact [checks, accuracy on the readings as they are, value]
#   format: percent
# - label: Missing ones filled with zero
#   metric: &filled [checks, accuracy with every reading a zero, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record holds one reading, and the answer names what it is, zero, absent or invalid. The first is 0.0,
#     the second a null, and the third a NaN, which is there but is no number. The reading is all that the model sees.
#   note: A reading that is there is always zero, so its size tells nothing.
#   comparison:
#     kind: Controlled comparison
#     metric: Accuracy
#     definition: The share of new records whose state is named right. With NaN turned into null two states look alike,
#       and with every reading a zero all three do, so no model can do better than two thirds and one third.
#     direction: Higher is better for the readings as they are
#     domain: [0, 1]
#     conditions:
#     - {label: The readings as they are, path: *intact, format: percent}
#     - {label: NaN turned into null, path: [checks, accuracy with NaN turned into null, value], format: percent}
#     - {label: Every reading a zero, path: *filled, format: percent}
# ---
#
# ## Example
#
# ```yaml
# reading: null
# state: absent
# ```
#
# ## Comparison
#
# One model trains on the readings as they are, and must also do well where one state is seven times as common as
# another. Two more train on the same records with two states made alike, or all three, so that nothing else can give
# them away.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Number"]
# conditions = ["missing-inputs", "value-states"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Reading(rf.Model):
    reading = rf.Number
    state = rf.Enum("zero", "absent", "invalid", predict=True)


def readings(count, rng, values=(0.0, None, float("nan")), shares=(1 / 3, 1 / 3, 1 / 3)):
    which = rng.choice(3, count, p=shares)
    states = [("zero", "absent", "invalid")[state] for state in which]
    return pl.DataFrame({"reading": pl.Series([values[state] for state in which], dtype=pl.Float64), "state": states})


def evidence(seed=11):
    rng = np.random.default_rng(seed)

    def trained(**values):
        model = Reading(width=64, heads=2)
        model.fit(readings(3072, rng, **values), epochs=8, learning_rate=0.003, seed=seed)
        return model

    def accuracy(model, test):
        return (model.predict(test)["state"].struct["value"].cast(pl.String) == test["state"]).mean()

    model = trained()
    yield "accuracy on the readings as they are", accuracy(model, readings(3072, rng)), ">", 0.98
    uneven = readings(3072, rng, shares=(0.1, 0.2, 0.7))
    yield "accuracy where one state is seven times as common", accuracy(model, uneven), ">", 0.98
    for name, values, limit in (
        ("with NaN turned into null", (0.0, None, None), 0.72),
        ("with every reading a zero", (0.0, 0.0, 0.0), 0.38),
    ):
        yield f"accuracy {name}", accuracy(trained(values=values), readings(3072, rng, values)), "<", limit
