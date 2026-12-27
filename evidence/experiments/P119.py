# %% [markdown]
# ---
# evidence-id: P119
# title: &question How close does an ordered target come where neighboring levels overlap?
# description: Predict one of five levels from a noisy signal, against the best that the noise allows.
# evidence-group: Representation
# evidence-readout:
# - {label: As an Ordinal, metric: &ordinal [checks, levels an Ordinal is off, value], format: number}
# - {label: The best there is, metric: &best [checks, levels the best answer is off, value], format: number}
# evidence-review:
#   question: *question
#   modeling: Each record holds a signal, and its level is the signal with noise, cut at four thresholds. Neighboring
#     levels overlap, so nobody can always be right. Whoever knows the thresholds does best with the level of the signal
#     alone.
#   note: An Enum names the likeliest level and an Ordinal the one in the middle, which with noise like this is the
#     same.
#   comparison:
#     kind: Baseline reference
#     metric: Levels off
#     definition: The mean distance between the predicted level and the true one, counting neighbors as one apart.
#     direction: Lower is better
#     conditions:
#     - {label: The best there is, path: *best, format: number}
#     - {label: An Ordinal, path: *ordinal, format: number}
#     - {label: An Enum, path: [checks, levels an Enum is off, value], format: number}
#     - {label: Always the middle level, path: [checks, levels the middle one is off, value], format: number}
# ---
#
# ## Example
#
# ```yaml
# signal: 0.31
# level: medium
# ```
#
# ## Comparison
#
# Both targets are held against the best answer, which knows how the levels were made, and against always naming the
# level in the middle.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Ordinal", "Enum"]
# conditions = ["noise", "objectives", "representations", "unseen-inputs"]
# ///

import numpy as np
import polars as pl
import relflow as rf

LEVELS, CUTS = ("very low", "low", "medium", "high", "very high"), np.array([-2.8, -1.0, 0.25, 2.0])


def records(count, rng):
    signal = rng.uniform(-4, 4, count)
    level = np.searchsorted(CUTS, signal + rng.normal(0, 0.75, count))
    return pl.DataFrame({"signal": signal, "level": [LEVELS[which] for which in level]})


def evidence(seed=11901):
    rng = np.random.default_rng(seed)
    train, test = records(8192, rng), records(4096, rng)
    place = {name: at for at, name in enumerate(LEVELS)}
    truth = test["level"].replace_strict(place).to_numpy()

    def off(level):
        model = rf.Model(width=64, heads=2, signal=rf.Number, level=level)
        model.fit(train, epochs=10, learning_rate=0.002, seed=seed)
        said = model.predict(test)["level"].struct["value"].cast(pl.String)
        return np.mean(np.abs(said.replace_strict(place).to_numpy() - truth))

    best = np.mean(np.abs(np.searchsorted(CUTS, test["signal"].to_numpy()) - truth))
    yield "levels the best answer is off", best, "<", 0.31
    yield "levels an Ordinal is off", off(rf.Ordinal(values=LEVELS, predict=True)), "<", 0.33
    yield "levels an Enum is off", off(rf.Enum(*LEVELS, predict=True)), "<", 0.33
    yield "levels the middle one is off", np.mean(np.abs(2 - truth)), ">", 1.0
