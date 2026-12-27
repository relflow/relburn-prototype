# %% [markdown]
# ---
# evidence-id: P051
# title: &question Can it fill in either of two fields from the other, beside a target of its own?
# description: Reconstruct whichever of two related fields is hidden, while the same model learns a separate target.
# evidence-group: Masking
# evidence-readout:
# - {label: Recovering y from x, metric: &y [checks, variance of y explained from x, value], format: percent}
# - {label: Recovering x from y, metric: &x [checks, variance of x explained from y, value], format: percent}
# - {label: The separate target, metric: &target [checks, variance of the target explained, value], format: percent}
# evidence-review:
#   question: *question
#   modeling: Each record holds x, y = 2x + 0.3, and an unrelated number, three times which is a target that is always
#     hidden. While training, a random third of the values of x and of y is hidden in every batch, and the model learns
#     to fill them in. When predicting, a flag asks for one of the two.
#   note: The two fields follow from each other exactly, so all of their variance can be explained.
#   comparison:
#     kind: Controlled comparison
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the hidden values. Zero is no better than their
#       mean.
#     direction: Higher is better, but for the last
#     domain: [0, 1]
#     conditions:
#     - {label: y from x, path: *y, format: percent}
#     - {label: x from y, path: *x, format: percent}
#     - {label: The target beside them, path: *target, format: percent}
#     - {label: y with x hidden too, path: [checks, variance of y explained with both hidden, value], format: percent}
# ---
#
# ## Example
#
# ```yaml
# x: 0.4
# y: 1.1
# other: -0.2
# target: -0.6
# hide_x: false
# hide_y: true
# ```
#
# ## Comparison
#
# One field must be recovered from the other in both directions, and not when both are hidden. Whatever stands in a
# hidden cell must change nothing, so wild values are put there.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "training"
# types = ["Number"]
# conditions = ["missing-inputs", "hidden-values", "objectives"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Pair(rf.Model):
    x = rf.Number(task=(rf.reconstruct(rate=0.35), rf.reconstruct(query="hide_x")))
    y = rf.Number(task=(rf.reconstruct(rate=0.35), rf.reconstruct(query="hide_y")))
    other = rf.Number
    target = rf.Number(predict=True)


def records(count, rng):
    x, other = rng.uniform(-1, 1, (2, count))
    return pl.DataFrame(
        {"x": x, "y": 2 * x + 0.3, "other": other, "target": 3 * other, "hide_x": False, "hide_y": False}
    )


def evidence(seed=5101):
    rng = np.random.default_rng(seed)
    test = records(2048, rng)
    model = Pair(width=64, heads=2)
    model.fit(records(4096, rng), epochs=8, learning_rate=0.002, seed=seed)

    def said(field, **changes):
        return model.predict(test.with_columns(**changes))[field].struct["value"].to_numpy()

    def explained(field, **changes):
        return 1 - np.mean((said(field, **changes) - test[field].to_numpy()) ** 2) / test[field].var()

    yield "variance of y explained from x", explained("y", hide_y=True), ">", 0.94
    yield "variance of x explained from y", explained("x", hide_x=True), ">", 0.94
    yield "variance of the target explained", explained("target"), ">", 0.94
    yield "variance of y explained with both hidden", explained("y", hide_x=True, hide_y=True), "<", 0.2
    change = np.abs(said("y", hide_y=True, y=999.0, target=-999.0) - said("y", hide_y=True)).max()
    yield "largest change from wild values in hidden cells", change, "<", 1e-5
