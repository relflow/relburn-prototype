# %% [markdown]
# ---
# evidence-id: P063
# title: &question Does each member of a Set get a chance of its own?
# description: Predict sets whose members come by chances that depend on the record and not on one another.
# evidence-group: Vocabulary
# evidence-readout:
# - {label: Red, metric: &red [checks, error of the chance of red, value], format: error}
# - {label: Blue, metric: &blue [checks, error of the chance of blue, value], format: error}
# evidence-review:
#   question: *question
#   modeling: Each record holds a kind, plain or fancy, and a set of colors. Red is in nine plain sets in ten and in
#     three fancy ones, and blue in two in ten of either, each drawn on its own. The model predicts the set, with a
#     chance for each member.
#   note: A member starts out as next to impossible, so a Set needs more steps than other targets before its chances are
#     right, here about 1,600.
#   comparison:
#     kind: Baseline reference
#     metric: Error of the chances
#     definition: The root of the mean squared distance between the predicted chance of a member and the true one.
#     direction: Lower is better
#     conditions:
#     - {label: Red, path: *red, format: number}
#     - {label: Blue, path: *blue, format: number}
#     - label: "Red, one chance for both kinds"
#       path: [checks, error of one chance of red for both kinds, value]
#       format: number
# ---
#
# ## Example
#
# ```yaml
# kind: plain
# colors: [red]
# ```
#
# ## Comparison
#
# The chances are held against those that drew the sets. Giving red one chance whatever the kind, which is what counting
# it comes to, is off by 0.3.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Set"]
# conditions = ["noise"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Colored(rf.Model):
    kind = rf.Enum("plain", "fancy")
    colors = rf.Set(predict=True)


def evidence(seed=7631):
    rng = np.random.default_rng(seed)

    def records(count):
        """Records, and the true chance of red in each."""
        fancy = rng.integers(2, size=count) == 1
        chance = np.where(fancy, 0.3, 0.9)
        red, blue = rng.random(count) < chance, rng.random(count) < 0.2
        colors = [
            ["red"] * one + ["blue"] * other for one, other in zip(red.astype(int), blue.astype(int), strict=True)
        ]
        return pl.DataFrame({"kind": np.where(fancy, "fancy", "plain"), "colors": colors}), chance

    model = Colored(width=16, heads=2)
    model.fit(records(16384)[0], epochs=13, batch_size=128, learning_rate=0.002, seed=seed)

    test, chance = records(1024)
    members = model.predict(test)["colors"].struct["members"]

    def said(color):
        own = members.list.eval(pl.element().filter(pl.element().struct["value"] == color).struct["probability"])
        return own.list.first().to_numpy()

    yield "error of the chance of red", np.sqrt(np.mean((said("red") - chance) ** 2)), "<", 0.06
    yield "error of the chance of blue", np.sqrt(np.mean((said("blue") - 0.2) ** 2)), "<", 0.06
    yield "error of one chance of red for both kinds", np.std(chance), ">", 0.25
