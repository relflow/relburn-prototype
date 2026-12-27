# %% [markdown]
# ---
# evidence-id: P135
# title: &question Does a causal branch see nothing that comes later?
# description: Ask every row of a list for what stands in the next row, which a causal branch must not be able to tell.
# evidence-group: Time series
# evidence-readout:
# - label: Reading both ways
#   metric: &both [checks, variance of the next row explained reading both ways, value]
#   format: percent
# - label: Causal
#   metric: &causal [checks, variance of the next row explained by a causal convolution, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record is 32 rows of noise. For one set of models the answer at each row is what stands in the row
#     after it, and for another what stands in the row before. A branch that reads both ways can tell the first, and a
#     causal one only the second.
#   note: The answers carry a little noise of their own, so that not all of their variance can be explained.
#   comparison:
#     kind: Controlled comparison
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the answers. Zero is no better than their mean.
#     direction: Higher is better where the answer may be seen, and about zero where it comes later
#     domain: [0, 1]
#     conditions:
#     - {label: "The next row, reading both ways", path: *both, format: percent}
#     - {label: "The next row, causal convolution", path: *causal, format: percent}
#     - label: "The next row, causal attention"
#       path: [checks, variance of the next row explained by causal attention, value]
#       format: percent
#     - label: "The row before, causal convolution"
#       path: [checks, variance of the row before explained by a causal convolution, value]
#       format: percent
# ---
#
# ## Example
#
# ```yaml
# rows: [{x: 0.3, y: -1.2}, {x: -1.1, y: 0.8}, {x: 0.9, y: 0.4}]
# ```
#
# Here each answer is about the value of the row after it.
#
# ## Comparison
#
# All branches have the same rows to read. A causal one that did better than guessing at the next row would have looked
# ahead, and its forecasts would be worth nothing.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Number"]
# conditions = ["hidden-values", "limited-information"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Rows(rf.Branch):
    x = rf.Number
    y = rf.Number(predict=True)


def records(count, rng, later):
    x = rng.normal(size=(count, 34))
    y = x[:, 2 if later else 0 :][:, :32] + rng.normal(0, 0.1, (count, 32))
    return pl.DataFrame(
        {"rows": [[{"x": a, "y": b} for a, b in zip(*row, strict=True)] for row in zip(x[:, 1:33], y, strict=True)]}
    )


def evidence(seed=13501):
    rng = np.random.default_rng(seed)
    data = {later: (records(1024, rng, later), records(512, rng, later)) for later in (True, False)}

    def explained(later, **design):
        train, test = data[later]
        model = rf.Model(width=32, heads=2, rows=Rows.series(length=32, **design))
        model.fit(train, epochs=10, batch_size=32, learning_rate=0.002, seed=seed)
        # The rows whose answer stands in the record.
        scored = slice(0, 31) if later else slice(1, 32)
        said = model.predict(test)["rows"].explode().struct["y"].struct["value"].to_numpy().reshape(-1, 32)[:, scored]
        y = test["rows"].explode().struct["y"].to_numpy().reshape(-1, 32)[:, scored]
        return 1 - np.mean((said - y) ** 2) / y.var()

    yield "variance of the next row explained reading both ways", explained(True, causal=False), ">", 0.88
    yield "variance of the next row explained by a causal convolution", explained(True), "<", 0.1
    attention = {"mixer": "transformer", "layers": 1}
    yield "variance of the next row explained by causal attention", explained(True, **attention), "<", 0.1
    yield "variance of the row before explained by a causal convolution", explained(False), ">", 0.88
