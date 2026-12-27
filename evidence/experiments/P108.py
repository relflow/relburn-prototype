# %% [markdown]
# ---
# evidence-id: P108
# title: &question Does a Group find out who belongs together?
# description: Sort 60 members into groups by what their records say, and compare with the groups that made them.
# evidence-group: Representation
# evidence-readout:
# - {label: By a label, metric: &label [checks, members grouped with their own kind by a label, value], format: percent}
# - label: By a number
#   metric: &number [checks, members grouped with their own kind by a number, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record holds one of 60 members, and either a label or a number that depends on the member's hidden
#     group, of which there are four. The model reads the member through a Group of eight and predicts the label or the
#     number. In another run each member's name is dealt out anew from record to record, so that it says nothing.
#   note: A known miss for numbers, where a few members end up in a wrong group, and neither longer training nor other
#     batches get them out. With only as many groups as there are, a whole hidden group can get lost even by a label.
#   comparison:
#     kind: Controlled comparison
#     metric: Members grouped with their own kind
#     definition: The share of members that belong to the most common hidden group of the learned group they are in. One
#       in four is the least there can be, and small groups get above it by luck.
#     direction: Higher is better where members have a group
#     domain: [0, 1]
#     conditions:
#     - {label: By a label, path: *label, format: percent}
#     - {label: By a number, path: *number, format: percent}
#     - label: "By a label, names dealt out anew"
#       path: [checks, members grouped alike where there is nothing to find, value]
#       format: percent
# ---
#
# ## Example
#
# ```yaml
# member: m-17
# label: blue
# number: -5.8
# ```
#
# ## Comparison
#
# The groups are read with `rf.Group.assignments` and held against the hidden ones, which the model never sees. It has
# eight to use, twice as many as there are, and has to find out from the answers alone who belongs together.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Group"]
# conditions = ["changed-associations", "objectives"]
# ///

import numpy as np
import polars as pl
import relflow as rf

LABELS, LEVELS = np.array(["amber", "blue", "coral", "green"]), np.array([-6, -2, 2, 6])


def evidence(seed=10801):
    rng = np.random.default_rng(seed)
    hidden = rng.permutation(np.arange(60) % 4)
    member = rng.integers(60, size=4096)
    names = np.array([f"m-{which}" for which in range(60)])
    number = LEVELS[hidden[member]] + rng.normal(0, 0.5, len(member))
    records = pl.DataFrame({"member": names[member], "label": LABELS[hidden[member]], "number": number})

    def alike(rows=records, **target):
        model = rf.Model(width=32, heads=2, member=rf.Group(8), **target)
        model.fit(rows, epochs=300, batch_size=256, learning_rate=0.003, seed=seed)
        found = rf.Group.assignments(model, "/member")
        learned = pl.DataFrame({"group": [found[name]["group"] for name in names], "hidden": hidden})
        return learned.group_by("group", "hidden").len().group_by("group").agg(pl.col("len").max())["len"].sum() / 60

    label = {"label": rf.Category(predict=True)}
    yield "members grouped with their own kind by a label", alike(**label), ">", 0.95
    yield "members grouped with their own kind by a number", alike(number=rf.Number(predict=True)), ">", 0.95
    dealt = records.with_columns(pl.col("member").shuffle(seed))
    yield "members grouped alike where there is nothing to find", alike(dealt, **label), "<", 0.6
