# %% [markdown]
# ---
# evidence-id: P074
# title: &question Does it weigh noisy readings as they deserve, whichever are there?
# description: Estimate a signal from three sensors of known noise, any of which may be missing, against the best
#   estimate.
# evidence-group: Representation
# evidence-readout:
# - {label: All three sensors, metric: &all [checks, squared error with every sensor, value], format: error}
# - label: Furthest from the best estimate
#   metric: [checks, largest squared distance from the best estimate, value]
#   format: error
# evidence-review:
#   question: *question
#   modeling: Each record holds up to three readings of one hidden signal, with more noise from one sensor to the next,
#     beside a number that has nothing to do with it. Each of the three is missing half the time, and one combination of
#     them never comes in training. All spreads are normal, so for each combination the best estimate is known, a
#     weighted mean.
#   note: The signal has a variance of one, so an error of one is what the mean of all signals leaves.
#   comparison:
#     kind: Baseline reference
#     metric: Mean squared error
#     definition: The mean squared distance between the prediction and the signal. The best estimate has an error of its
#       own, since the readings are noisy.
#     direction: Lower is better
#     conditions:
#     - {label: The best sensor alone, path: [checks, squared error with the best sensor alone, value], format: number}
#     - {label: Every sensor, path: *all, format: number}
#     - label: "Every sensor, best estimate"
#       path: [checks, squared error of the best estimate, value]
#       format: number
# ---
#
# ## Example
#
# ```yaml
# first: 0.9
# second: null
# third: 1.6
# unrelated: -0.4
# signal: 0.8
# ```
#
# ## Comparison
#
# The same records are asked about with each of the eight combinations of sensors, and each time held against the best
# estimate for just those. Without any reading the answer has to be the mean, whatever the unrelated reading says.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = []
# conditions = ["new-combinations", "missing-inputs", "noise"]
# ///

import itertools

import numpy as np
import polars as pl
import relflow as rf

SENSORS, NOISE = ("first", "second", "third"), np.array([0.8, 1.0, 1.2])
WITHHELD = (True, False, True)  # the sensors that are there in the combination that never comes in training


class Fusion(rf.Model):
    first = rf.Number
    second = rf.Number
    third = rf.Number
    unrelated = rf.Number
    signal = rf.Number(predict=True)


def table(readings, there, unrelated, signal):
    seen = {name: np.where(there[:, at], readings[:, at], np.nan) for at, name in enumerate(SENSORS)}
    return pl.DataFrame({**seen, "unrelated": unrelated, "signal": signal}).with_columns(
        pl.col(*SENSORS).fill_nan(None)
    )


def evidence(seed=7401):
    rng = np.random.default_rng(seed)

    def drawn(count):
        signal = rng.normal(size=count)
        return signal[:, None] + rng.normal(size=(count, 3)) * NOISE, rng.normal(size=count), signal

    readings, unrelated, signal = drawn(16384)
    there = rng.random((len(signal), 3)) < 0.5
    kept = (there != WITHHELD).any(axis=1)
    model = Fusion(width=64, heads=2)
    model.fit(table(readings, there, unrelated, signal).filter(kept), epochs=6, learning_rate=0.002, seed=seed)

    readings, unrelated, signal = drawn(4096)
    apart, error, best_error = {}, {}, {}
    for combination in itertools.product((True, False), repeat=3):
        rows = table(readings, np.tile(combination, (len(signal), 1)), unrelated, signal)
        said = model.predict(rows)["signal"].struct["value"].to_numpy()
        weight = np.array(combination) / NOISE**2
        best = readings @ weight / (1 + weight.sum())
        apart[combination], error[combination] = np.mean((said - best) ** 2), np.mean((said - signal) ** 2)
        best_error[combination] = np.mean((best - signal) ** 2)
    complete = (True, True, True)
    yield "squared error with every sensor", error[complete], "<", 0.4
    yield "squared error of the best estimate", best_error[complete], "<", 0.4
    yield "squared error with the best sensor alone", error[True, False, False], ">", 0.36
    yield "squared distance from the best where never seen together", apart[WITHHELD], "<", 0.05
    yield "largest squared distance from the best estimate", max(apart.values()), "<", 0.05
