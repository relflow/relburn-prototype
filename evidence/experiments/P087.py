# %% [markdown]
# ---
# evidence-id: P087
# title: &question Does it see small differences between enormous numbers?
# description: Learn from numbers that differ by less than one around a trillion, against the same around zero.
# evidence-group: Representation
# evidence-readout:
# - {label: Around a trillion, metric: &trillion [checks, variance explained around a trillion, value], format: percent}
# - {label: Around zero, metric: &zero [checks, variance explained around zero, value], format: percent}
# evidence-review:
#   question: *question
#   modeling: Each record holds a number within one of some center, and the answer lies three times as far from that
#     center. For one model the center is zero, and for another a trillion. A third reads the numbers around a trillion
#     after they went through 32 bits, which leaves them all the same.
#   note: A float64 tells numbers around a trillion apart to about a ten thousandth.
#   comparison:
#     kind: Controlled comparison
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the answers. Zero is no better than their mean.
#     direction: Higher is better, and zero is best where the numbers are all the same
#     domain: [0, 1]
#     conditions:
#     - {label: Around zero, path: *zero, format: percent}
#     - {label: Around a trillion, path: *trillion, format: percent}
#     - {label: Around a trillion in 32 bits, path: [checks, variance explained in 32 bits, value], format: percent}
# ---
#
# ## Example
#
# ```yaml
# x: 1000000000000.25
# answer: 1000000000000.75
# ```
#
# ## Comparison
#
# The three models see the same draws. What the one with 32 bits cannot see shows that it is the small differences the
# others learn from.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Number"]
# conditions = ["representations", "numeric-extremes"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Scaled(rf.Model):
    x = rf.Number
    answer = rf.Number(predict=True)


def evidence(seed=8701):
    rng = np.random.default_rng(seed)
    train, test = rng.uniform(-1, 1, 8192), rng.uniform(-1, 1, 2048)

    def explained(center, read=np.float64):
        def records(x):
            return pl.DataFrame({"x": read(center + x).astype(np.float64), "answer": center + 3 * x})

        model = Scaled(width=64, heads=2)
        model.fit(records(train), epochs=10, learning_rate=0.002, seed=seed)
        said = model.predict(records(test))["answer"].struct["value"].to_numpy()
        return 1 - np.mean((said - (center + 3 * test)) ** 2) / np.var(3 * test)

    yield "variance explained around zero", explained(0.0), ">", 0.94
    yield "variance explained around a trillion", explained(1e12), ">", 0.94
    yield "variance explained in 32 bits", explained(1e12, np.float32), "<", 0.2
