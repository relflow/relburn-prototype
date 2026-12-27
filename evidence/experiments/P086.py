# %% [markdown]
# ---
# evidence-id: P086
# title: &question What does it forget when old examples stop coming?
# description: Learn three groups one after the other, with none, some or all of the records of earlier ones.
# evidence-group: Vocabulary
# evidence-readout:
# - {label: No old records, metric: &none [checks, error on the first group with no old records, value], format: error}
# - label: Every old record
#   metric: &every [checks, error on the first group with every old record, value]
#   format: error
# evidence-review:
#   question: *question
#   modeling: Each record holds a group and a number, and the answer follows another line for each of three groups. A
#     model learns the groups in turn, for as many steps each. With the later ones it sees no records of the earlier
#     groups, 32 of each, or all of them.
#   note: The group is an input, so nothing keeps a model from learning all three. What it loses is lost by the
#     training.
#   comparison:
#     kind: Controlled comparison
#     metric: Error on the first group at the end
#     definition: The root of the mean squared error over the standard deviation of the answers in that group.
#     direction: Lower is better
#     conditions:
#     - {label: No old records, path: *none, format: number}
#     - label: 32 records of each earlier group
#       path: [checks, error on the first group with 32 old records, value]
#       format: number
#     - {label: Every old record, path: *every, format: number}
# ---
#
# ## Example
#
# ```yaml
# group: b
# x: 0.4
# answer: 0.2
# ```
#
# ## Comparison
#
# The three models get the same steps on each group's turn, and each must have learned the last group at the end. They
# differ in how much of the earlier groups they go on seeing.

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

LINES = {"a": (2.0, -1.0), "b": (-2.0, 1.0), "c": (1.5, 0.0)}


class Grouped(rf.Model):
    group = rf.Enum("a", "b", "c")
    x = rf.Number
    answer = rf.Number(predict=True)


def records(count, rng, group):
    x, (slope, start) = rng.uniform(-1, 1, count), LINES[group]
    return pl.DataFrame({"group": group, "x": x, "answer": slope * x + start}, schema_overrides={"group": pl.String})


def evidence(seed=8601):
    rng = np.random.default_rng(seed)
    train = {group: records(2048, rng, group) for group in LINES}
    test = {group: records(1024, rng, group) for group in LINES}

    def error(model, group):
        said, truth = model.predict(test[group])["answer"].struct["value"].to_numpy(), test[group]["answer"].to_numpy()
        return np.sqrt(np.mean((said - truth) ** 2)) / truth.std()

    last = []
    for name, kept, sign, limit in (("no", 0, ">", 0.3), ("32", 32, "<", 0.3), ("every", 2048, "<", 0.15)):
        model = Grouped(width=16, heads=4)
        for at, group in enumerate(LINES):
            earlier = [train[other].head(kept) for other in list(LINES)[:at]]
            rows = pl.concat([train[group], *earlier]).sample(fraction=1, shuffle=True, seed=seed)
            model.fit(rows, epochs=1000, steps=400, learning_rate=0.002, seed=seed)
        last.append(error(model, "c"))
        yield (
            f"error on the first group with {name} old records".replace("every old records", "every old record"),
            error(model, "a"),
            sign,
            limit,
        )
    yield "largest error on the last group", max(last), "<", 0.15
