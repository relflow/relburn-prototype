# %% [markdown]
# ---
# evidence-id: P079
# title: &question Can a Number serve sums and products, near zero and far from it?
# description: Learn sums and products of numbers of every size, against the best that their noise allows.
# evidence-group: Representation
# evidence-readout:
# - {label: "Products, heavy tails", metric: &heavy [checks, error on products with heavy tails, value], format: error}
# - {label: Sums, metric: &sums [checks, error on sums, value], format: error}
# evidence-review:
#   question: *question
#   modeling: Three tasks stress numbers in different ways. One multiplies the left number by the root of the right one,
#     both of which spread over orders of magnitude, with noise that multiplies too. One adds two numbers between -50
#     and 50, with noise of two. The last is the same sum, shifted by a thousand.
#   note: The three models are declared alike, and nothing tells them what they are to learn.
#   comparison:
#     kind: Baseline reference
#     metric: "Error, as a multiple of the best possible"
#     definition: The mean absolute error over that of the median that drew each answer, which is the best anyone can
#       do.
#     direction: Lower is better, and one is the least there can be
#     conditions:
#     - {label: "Products, heavy tails", path: *heavy, format: number}
#     - {label: Sums around zero, path: *sums, format: number}
#     - {label: Sums around a thousand, path: [checks, error on sums far from zero, value], format: number}
# ---
#
# ## Example
#
# ```yaml
# left: 12.4
# right: -31.0
# answer: -17.9
# ```
#
# ## Comparison
#
# Each task is held against its own best error. With the inputs of other records the error must be no better than always
# guessing the median, so that nothing else gives the answers away.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Number"]
# conditions = ["changed-associations", "noise", "representations", "numeric-extremes"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Two(rf.Model):
    left = rf.Number
    right = rf.Number
    answer = rf.Number(predict=True)


def products(count, rng):
    left, right = np.exp(3 + 1.2 * rng.normal(size=count)), np.exp(2.5 * rng.normal(size=count))
    best = left * np.sqrt(right)
    return pl.DataFrame(
        {"left": left, "right": right, "answer": best * np.exp(0.3 * rng.normal(size=count)), "best": best}
    )


def sums(count, rng, shift=0.0):
    left, right = rng.uniform(-50, 50, (2, count))
    best = shift + left + right
    return pl.DataFrame({"left": left, "right": right, "answer": best + 2 * rng.normal(size=count), "best": best})


def evidence(seed=7901):
    rng = np.random.default_rng(seed)
    others = []
    for name, made in (
        ("products with heavy tails", products),
        ("sums", sums),
        ("sums far from zero", lambda count, rng: sums(count, rng, shift=1000.0)),
    ):
        train, test = made(16384, rng), made(4096, rng)
        model = Two(width=64, heads=2)
        model.fit(train.drop("best"), epochs=10, batch_size=128, learning_rate=0.002, seed=seed)

        def off(rows, model=model, test=test):
            said = model.predict(rows.drop("best"))["answer"].struct["value"]
            return (said - test["answer"]).abs().mean()

        yield f"error on {name}", off(test) / (test["best"] - test["answer"]).abs().mean(), "<", 1.5
        order = rng.permutation(len(test))
        guess = (test["answer"] - train["answer"].median()).abs().mean()
        others.append(off(test[order]) / guess)
    yield "least error with the inputs of other records (as a share of guessing)", min(others), ">", 0.9
