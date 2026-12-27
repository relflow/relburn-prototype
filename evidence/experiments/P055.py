# %% [markdown]
# ---
# evidence-id: P055
# title: &question Does it tell a code it has never seen from a code that is missing?
# description: Answer for a new code as if there were nothing to learn from it, and for a missing one with its own
#   effect.
# evidence-group: Vocabulary
# evidence-readout:
# - {label: Codes it knows, metric: &known [checks, error with a code it knows, value], format: error}
# - {label: New codes, metric: &new [checks, error with a new code against 2x, value], format: error}
# evidence-review:
#   question: *question
#   modeling: Each record holds a number x and a code, and the answer is 2x plus the code's effect, which is -1.5 for
#     left, 1.5 for right, none for straight, and -3 where there is no code. While training, three codes in ten read as
#     unknown, so that the model learns to go by x alone. A code it has never seen must then give about 2x.
#   note: A Number aims at the median of what it has seen, so the effects of the known codes have to have one. Without
#     straight every answer between left and right would do.
#   comparison:
#     kind: Recorded conditions
#     metric: Error, in standard deviations of 2x
#     definition: The root of the mean squared distance from the best answer over the standard deviation of 2x. Zero is
#       exact.
#     direction: Lower is better
#     conditions:
#     - {label: A code it knows, path: *known, format: number}
#     - {label: No code, path: [checks, error without a code, value], format: number}
#     - {label: A new code, path: *new, format: number}
# ---
#
# ## Example
#
# ```yaml
# x: 0.6
# code: right
# answer: 2.7
# ```
#
# ## Comparison
#
# New records have codes the model knows, or none. Then every record gets the code "up", and after that "down", which
# the model has never seen. The two must read alike, and unlike no code at all.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Category"]
# conditions = ["unseen-values", "missing-inputs", "value-states"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Coded(rf.Model):
    x = rf.Number
    code = rf.Category(unknown=0.3)
    answer = rf.Number(predict=True)


def records(count, rng):
    x, which = rng.uniform(-1, 1, count), rng.choice(4, count, p=[0.25, 0.3, 0.25, 0.2])
    code = [("left", "straight", "right", None)[at] for at in which]
    return pl.DataFrame({"x": x, "code": code, "answer": 2 * x + np.array([-1.5, 0, 1.5, -3])[which]})


def evidence(seed=5501):
    rng = np.random.default_rng(seed)
    train, test = records(4096, rng), records(2048, rng)
    model = Coded(width=64, heads=2)
    model.fit(train, epochs=10, learning_rate=0.002, seed=seed)

    def said(**changes):
        rows = test.with_columns(**{name: pl.lit(value, pl.String) for name, value in changes.items()})
        return model.predict(rows)["answer"].struct["value"].to_numpy()

    by_x, answer, none = 2 * test["x"].to_numpy(), test["answer"].to_numpy(), test["code"].is_null().to_numpy()

    def error(values, best):
        return np.sqrt(np.mean((values - best) ** 2)) / by_x.std()

    plain, up, down = said(), said(code="up"), said(code="down")
    yield "error with a code it knows", error(plain[~none], answer[~none]), "<", 0.25
    yield "error without a code", error(plain[none], answer[none]), "<", 0.25
    yield "error with a new code against 2x", error(up, by_x), "<", 0.25
    yield "change from spelling a new code otherwise", np.abs(up - down).max(), "<", 1e-5
    yield "distance of a new code from no code", np.abs(up - said(code=None)).mean(), ">", 2.0
