# %% [markdown]
# ---
# evidence-id: P056
# title: &question Can a high accuracy hide answers it cannot name?
# description: Ask for labels of which half were never seen in training, and see what each measure of accuracy says.
# evidence-group: Vocabulary
# evidence-readout:
# - label: Accuracy on labels it knows
#   metric: &known [checks, accuracy on the labels it knows, value]
#   format: percent
# - {label: Accuracy on all of them, metric: &all [checks, accuracy on all labels, value], format: percent}
# evidence-review:
#   question: *question
#   modeling: Each record holds a number that names one of eight labels, and the model predicts the label. In the
#     records asked about, half the labels have been renamed to ones that no training record had, while the numbers are
#     as before.
#   note: A label can only be predicted once it has been seen. `validate` measures both accuracies, and the share of
#     answers that the model could name as `coverage.content`.
#   comparison:
#     kind: Recorded conditions
#     metric: Accuracy
#     definition: The share of records whose label is named right, among those with a label from training or among all.
#     direction: Higher is better, but no more than the share of labels it knows can be right in all
#     domain: [0, 1]
#     conditions:
#     - {label: Labels it knows, path: *known, format: percent}
#     - {label: All labels, path: *all, format: percent}
#     - label: "The share it could name, as measured"
#       path: [checks, coverage that validate measures, value]
#       format: percent
# ---
#
# ## Example
#
# ```yaml
# x: 3.0
# label: new-3
# ```
#
# ## Comparison
#
# The model is right on every label it knows, and just as sure of itself on the others, where it must be wrong. Whoever
# looks at the first accuracy alone, or at the confidence, does not see it.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Category"]
# conditions = ["unseen-values"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Named(rf.Model):
    x = rf.Number
    label = rf.Category(predict=True)


def records(count, rng, renamed=False):
    label, new = rng.integers(8, size=count), np.arange(count) % 2 == 1
    names = [f"{'new' if renamed and other else 'label'}-{which}" for which, other in zip(label, new, strict=True)]
    return pl.DataFrame({"x": label.astype(float), "label": names})


def evidence(seed=5601):
    rng = np.random.default_rng(seed)
    model = Named(width=32, heads=4)
    model.fit(records(8192, rng), epochs=6, learning_rate=0.002, seed=seed)

    test = records(2048, rng, renamed=True)
    known = test["label"].str.starts_with("label")
    said = model.predict(test)["label"].struct
    right = said["value"] == test["label"]
    yield "accuracy on the labels it knows", right.filter(known).mean(), ">", 0.95
    yield "accuracy on all labels", right.mean(), "<", 0.51
    yield "how sure it is of labels it does not know", said["probability"].filter(~known).mean(), ">", 0.8

    measured = model.validate(test)
    yield "coverage that validate measures", measured[".label/validate.coverage.content"], "<", 0.51
    apart = abs(measured[".label/validate.accuracy.all"] - right.mean())
    yield "distance of validate's accuracy.all from this one", apart, "<", 1e-6
