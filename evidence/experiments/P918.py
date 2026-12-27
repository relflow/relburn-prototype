# %% [markdown]
# ---
# evidence-id: P918
# title: &question Are the chances it gives the true ones?
# description: Hold what a model says is likely against the chances that made the records, for rare answers and common
#   ones.
# evidence-group: Calibration
# evidence-readout:
# - {label: A rare answer, metric: &rare [checks, largest error of the chance of a rare answer, value], format: error}
# - label: A common answer
#   metric: &common [checks, largest error of the chance of a common answer, value]
#   format: error
# - label: That there is a value
#   metric: &there [checks, largest error of the chance that there is a value, value]
#   format: error
# evidence-review:
#   question: *question
#   modeling: Each record is a parcel with one of four carriers. The carrier alone sets how likely the parcel is to be
#     damaged, which is rare, to arrive in time, which is common, and to earn a tip at all. The model predicts all
#     three, and writes a chance for each, that of a tip as `present`.
#   note: Training counts a rare answer for more, so that it is learned at all. What the model says must not show it, or
#     it would call a rare answer likelier than it is, and name it where it is not the likelier one.
#   comparison:
#     kind: Baseline reference
#     metric: Largest error of the chance
#     definition: The largest distance between the chance the model gives and the one that made the records, over the
#       carriers.
#     direction: Lower is better
#     domain: [0, 1]
#     conditions:
#     - {label: A rare answer, path: *rare, format: number}
#     - {label: A common answer, path: *common, format: number}
#     - {label: That there is a value, path: *there, format: number}
#     - label: Always saying the average chance
#       path: [checks, least error of always saying the average chance, value]
#       format: number
# ---
#
# ## Example
#
# ```yaml
# carrier: birch
# damaged: false
# in_time: true
# tip: null
# ```
#
# ## Comparison
#
# A carrier is all there is to know about a parcel, so its three chances are the best answer to each question. The least
# of them is also compared as a multiple, since an error of a few points can hide that a chance of one in fifty was
# doubled.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Boolean", "Number"]
# conditions = ["noise", "value-states", "objectives"]
# ///

import numpy as np
import polars as pl
import relflow as rf

CARRIERS = ("ash", "birch", "cedar", "dogwood")
DAMAGED, IN_TIME, TIP = np.array([[0.02, 0.05, 0.12, 0.35], [0.98, 0.94, 0.85, 0.6], [0.04, 0.15, 0.4, 0.8]])


class Parcel(rf.Model):
    carrier = rf.Enum(*CARRIERS)
    damaged = rf.Boolean(predict=True)
    in_time = rf.Boolean(predict=True)
    tip = rf.Number(predict=True)


def evidence(seed=91801):
    rng = np.random.default_rng(seed)
    carrier = rng.integers(4, size=65536)
    damaged, in_time, tipped = (rng.random(len(carrier)) < chances[carrier] for chances in (DAMAGED, IN_TIME, TIP))
    train = pl.DataFrame({"carrier": np.array(CARRIERS)[carrier], "damaged": damaged, "in_time": in_time})
    train = train.with_columns(
        tip=pl.Series(rng.normal(3, 1, len(carrier))).zip_with(pl.Series(tipped), pl.Series([None]))
    )
    model = Parcel(width=32, heads=2)
    model.fit(train, epochs=4, learning_rate=0.002, seed=seed)

    said = model.predict(pl.DataFrame({"carrier": CARRIERS}))
    rare, common = (said[name].struct["probability"].to_numpy() for name in ("damaged", "in_time"))
    yield "largest error of the chance of a rare answer", np.abs(rare - DAMAGED).max(), "<", 0.03
    yield "largest error of the chance of a common answer", np.abs(common - IN_TIME).max(), "<", 0.03
    there = said["tip"].struct["present"].to_numpy()
    yield "largest error of the chance that there is a value", np.abs(there - TIP).max(), "<", 0.03
    average = min(np.abs(chances - chances.mean()).max() for chances in (DAMAGED, IN_TIME, TIP))
    yield "least error of always saying the average chance", average, ">", 0.2
    yield "chance of the rarest answer as a multiple of the true one", rare[0] / DAMAGED[0], "<", 1.5
    answers = np.stack([said[name].struct["value"].to_numpy() for name in ("damaged", "in_time")])
    yield "answers that are not the likelier one", np.sum(answers != (np.stack([DAMAGED, IN_TIME]) > 0.5)), "<", 1
