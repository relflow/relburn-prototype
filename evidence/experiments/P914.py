# %% [markdown]
# ---
# evidence-id: P914
# title: &question Can a hurdle tell where a number piles up?
# description: Predict the share of an order that is returned, which is often none or all of it, with a hurdle and
#   without.
# evidence-group: Hurdle
# evidence-readout:
# - {label: With a hurdle, metric: &hurdle [checks, none or all said where that is best, value], format: percent}
# - {label: Without one, metric: &plain [checks, none or all said without a hurdle, value], format: percent}
# evidence-review:
#   question: *question
#   modeling: The share of an order that is returned is none of it, all of it, or anything in between. Two readings set
#     how likely each is. The best single answer is the median of all three, which is none or all of it for many orders.
#     One model declares `hurdle=(0, 1)`, which names the two values that shares pile up at, and one does not.
#   note: The rule that draws the shares is known, so the best answer and the true chances are too.
#   comparison:
#     kind: Controlled comparison
#     metric: Orders for which none or all was said
#     definition: Among orders whose best answer is none or all of it, the share for which the model says exactly that.
#     direction: Higher is better
#     domain: [0, 1]
#     conditions:
#     - {label: With a hurdle, path: *hurdle, format: percent}
#     - {label: Without a hurdle, path: *plain, format: percent}
# ---
#
# ## Example
#
# ```yaml
# kept: 0.4
# whole: -1.2
# returned: 0.0
# ```
#
# ## Comparison
#
# A plain number comes near none or all but never says it. With a hurdle the model also says how likely a share in
# between is, which is held against the rule. Its answers must stay close to the best there can be.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Number"]
# conditions = ["noise", "objectives", "value-states"]
# ///

import numpy as np
import polars as pl
import relflow as rf


def orders(count, rng):
    """Orders, the best answer for each, and the chance that its share is neither none nor all."""
    kept, whole = rng.normal(size=(2, count))
    none = 1 / (1 + np.exp(-1.6 * kept))
    every = (1 - none) * 0.8 / (1 + np.exp(-1.6 * whole - 1))
    between, draw = 1 - none - every, rng.random(count)
    returned = np.where(draw < none, 0, np.where(draw < none + every, 1, rng.random(count)))
    best = np.clip((0.5 - none) / between, 0, 1)
    return pl.DataFrame({"kept": kept, "whole": whole, "returned": returned}), best, between


def evidence(seed=91401):
    rng = np.random.default_rng(seed)
    train, (test, best, between) = orders(16384, rng)[0], orders(8192, rng)
    truth, piled = test["returned"].to_numpy(), np.isin(best, (0, 1))

    def answers(**settings):
        returned = rf.Number(predict=True, **settings)
        model = rf.Model(width=64, heads=2, kept=rf.Number, whole=rf.Number, returned=returned)
        model.fit(train, epochs=10, learning_rate=0.002, seed=seed)
        return model.predict(test)["returned"].struct.unnest()

    def error(said):
        return np.abs(said - truth).mean()

    hurdle, plain = answers(hurdle=(0, 1)), answers()
    yield "none or all said where that is best", (hurdle["value"].to_numpy() == best)[piled].mean(), ">", 0.85
    yield "none or all said without a hurdle", (plain["value"].to_numpy() == best)[piled].mean(), "<", 0.01
    off = np.abs(hurdle["cleared"].to_numpy() - between).mean()
    yield "error of the chance of a share in between", off, "<", 0.06
    yield "error over the least there can be", error(hurdle["value"].to_numpy()) / error(best), "<", 1.04
    yield "error without a hurdle over the least", error(plain["value"].to_numpy()) / error(best), "<", 1.04
