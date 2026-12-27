# %% [markdown]
# ---
# evidence-id: P089
# title: &question Does confidence stay right when useful readings disappear?
# description: Say how likely a yes is from a group and a reading that is often missing, and more often after training.
# evidence-group: Calibration
# evidence-readout:
# - {label: As in training, metric: &usual [checks, error with readings missing as in training, value], format: error}
# - label: Four times as many missing
#   metric: &missing [checks, error with four times as many missing, value]
#   format: error
# evidence-review:
#   question: *question
#   modeling: Each record holds a common or a rare group and a reading of three levels, missing in a fifth of the
#     records, and the model predicts the chance of a yes. The two together set the true chance, from 0.01 to 0.9. Where
#     the reading is missing the best answer is the average over the levels it could have had.
#   note: How often a reading is missing, or a group rare, says nothing about the answer itself.
#   comparison:
#     kind: Recorded conditions
#     metric: Error of the chances
#     definition: The root of the mean squared distance between the predicted chance of a yes and the best one.
#     direction: Lower is better
#     conditions:
#     - {label: Readings missing as in training, path: *usual, format: number}
#     - {label: Four times as many missing, path: *missing, format: number}
#     - label: The rare group four times as common too
#       path: [checks, error with the rare group common too, value]
#       format: number
#     - label: Always saying the average chance
#       path: [checks, error of always saying the average chance, value]
#       format: number
# ---
#
# ## Example
#
# ```yaml
# group: rare
# reading: null
# target: true
# ```
#
# ## Comparison
#
# The same model answers for records as in training, for records with four in five readings missing, and for records in
# which the rare group is common too. What is best to say of a record is the same in all three.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Boolean"]
# conditions = ["missing-inputs", "noise", "limited-information"]
# ///

import numpy as np
import polars as pl
import relflow as rf

CHANCES = np.array([[0.01, 0.08, 0.35], [0.03, 0.40, 0.90]])  # of a yes, by group and by level


class Outcome(rf.Model):
    group = rf.Enum("common", "rare")
    reading = rf.Number
    target = rf.Boolean(predict=True)


def records(count, rng, missing=0.2, rare=0.1):
    """Records, and the best chance to give each."""
    group, level, hidden = (
        (rng.random(count) < rare).astype(int),
        rng.integers(3, size=count),
        rng.random(count) < missing,
    )
    chance = CHANCES[group, level]
    rows = pl.DataFrame(
        {
            "group": [("common", "rare")[which] for which in group],
            "reading": [None if gone else float(each - 1) for each, gone in zip(level, hidden, strict=True)],
            "target": rng.random(count) < chance,
        }
    )
    return rows, np.where(hidden, CHANCES.mean(axis=1)[group], chance)


def evidence(seed=8901):
    rng = np.random.default_rng(seed)
    train, best = records(8192, rng)
    model = Outcome(width=64, heads=2)
    model.fit(train, epochs=8, learning_rate=0.002, seed=seed)

    def error(**shares):
        rows, best = records(4096, rng, **shares)
        chance = model.predict(rows)["target"].struct["probability"].to_numpy()
        return np.sqrt(np.mean((chance - best) ** 2))

    yield "error with readings missing as in training", error(), "<", 0.05
    yield "error with four times as many missing", error(missing=0.8), "<", 0.05
    yield "error with the rare group common too", error(missing=0.8, rare=0.4), "<", 0.05
    yield "error of always saying the average chance", best.std(), ">", 0.15
