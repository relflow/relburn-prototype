# %% [markdown]
# ---
# evidence-id: P026
# title: &question Can it average only the group that is asked for?
# description: Average the values of one of three groups in a list, then deal the group labels out anew.
# evidence-group: Relational
# evidence-readout:
# - {label: New lists, metric: &new [checks, variance explained on new lists, value], format: percent}
# - label: Labels dealt out anew
#   metric: &dealt [checks, variance explained once labels are dealt out anew, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record is a list of six items, two from each of the groups A, B and C, with one group asked for, and
#     the model predicts the average of that group's values. Each list comes three times, once for each group, so the
#     items alone cannot give the answer.
#   note: Every group has two items in every list.
#   comparison:
#     kind: Controlled comparison
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the answers. One is exact, zero is no better than
#       answering with their mean, and below zero is worse than that.
#     direction: Higher is better for new lists, and lower once the labels are dealt out anew
#     domain: [0, 1]
#     conditions:
#     - {label: New lists, path: *new, format: percent}
#     - {label: The same lists with their group labels dealt out anew, path: *dealt, format: percent}
# ---
#
# ## Example
#
# ```yaml
# asked: B
# items:
# - {group: C, value: 1.1}
# - {group: B, value: -0.6}
# - {group: A, value: 0.3}
# - {group: B, value: -0.4}
# - {group: A, value: 0.2}
# - {group: C, value: 1.2}
# answer: -0.5
# ```
#
# ## Comparison
#
# Dealing the labels out anew among the items of each list keeps every label and every value, and breaks which belongs
# to which. The model must then be wrong.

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


class Item(rf.Branch):
    group = rf.Category
    value = rf.Number


class Request(rf.Model):
    asked = rf.Category
    items = Item(length=6, layers=2)
    answer = rf.Number(predict=True)


def requests(lists, rng, dealt=False):
    """Three requests for every list, one for each group. If `dealt`, items show another item's label."""
    rows = []
    for _ in range(lists):
        groups = rng.permutation(list("AABBCC"))
        center = dict(zip("ABC", rng.uniform(-1.5, 1.5, 3), strict=True))
        values = np.array([center[group] for group in groups]) + rng.uniform(-0.15, 0.15, 6)
        labels = rng.permutation(groups) if dealt else groups
        items = [{"group": str(label), "value": value} for label, value in zip(labels, values, strict=True)]
        rows += [{"asked": group, "items": items, "answer": values[groups == group].mean()} for group in "ABC"]
    return pl.DataFrame(rows)


def evidence(seed=16):
    rng = np.random.default_rng(seed)
    model = Request(width=64, heads=4, layers=2)
    model.fit(requests(512, rng), epochs=67, batch_size=128, learning_rate=0.001, seed=seed)

    def explained(rows):
        said = model.predict(rows)["answer"].struct["value"].to_numpy()
        return 1 - np.mean((said - rows["answer"].to_numpy()) ** 2) / rows["answer"].var()

    yield "variance explained on new lists", explained(requests(256, rng)), ">", 0.7
    yield "variance explained once labels are dealt out anew", explained(requests(256, rng, dealt=True)), "<", 0.4
