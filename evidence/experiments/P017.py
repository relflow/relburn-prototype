# %% [markdown]
# ---
# evidence-id: P017
# title: &question Can it learn a signal without inventing one?
# description: Learn a field that gives the answer away, and stay undecided where no field says anything.
# evidence-group: Calibration
# evidence-readout:
# - label: Error where no field tells
#   metric: &known [checks, error of the chances where no field tells, value]
#   format: error
# - {label: Ranking where a field tells, metric: [checks, ranking where a field tells, value], format: auc}
# evidence-review:
#   question: *question
#   modeling: Each record holds a number, a segment, a few tags, one of 1,024 identities and a flag, and the model
#     predicts a yes that half the records have. For one model the flag is the answer. For the other nothing is, so the
#     right answer to every record is a chance of a half. Each identity comes about eight times, enough to mistake its
#     luck for a habit.
#   note: On new records without a signal every ranking is near a half, whatever a model made up. So what counts there
#     is how sure it is.
#   comparison:
#     kind: Controlled comparison
#     metric: Error of the chances
#     definition: The root of the mean squared distance between the predicted chance of a yes and the true one. A model
#       that is always sure is off by a half.
#     direction: Lower is better
#     domain: [0, 0.5]
#     conditions:
#     - {label: No field tells, path: *known, format: number}
#     - label: No field tells and the identity is new
#       path: [checks, error of the chances for new identities, value]
#       format: number
# ---
#
# ## Example
#
# ```yaml
# x: -0.31
# segment: b
# tags: [red, hot]
# identity: id-417
# flag: false
# target: true
# ```
#
# ## Comparison
#
# With the flag as the answer, new records must be ranked almost without a mistake. Without it the model must be
# undecided about all of them, whoever they are.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Boolean"]
# conditions = ["noise", "limited-information", "unseen-identities"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Record(rf.Model):
    x = rf.Number
    segment = rf.Category
    tags = rf.Set
    identity = rf.Category
    flag = rf.Boolean
    target = rf.Boolean(predict=True)


def records(count, rng, tells, identities="id"):
    target, other = rng.integers(2, size=(2, count)) == 1
    tags = ["red", "blue", "round", "square", "hot", "cold"]
    return pl.DataFrame(
        {
            "x": rng.normal(size=count),
            "segment": rng.choice(list("abcd"), count),
            "tags": [rng.choice(tags, rng.integers(4), replace=False).tolist() for _ in range(count)],
            "identity": [f"{identities}-{which}" for which in rng.integers(1024, size=count)],
            "flag": target if tells else other,
            "target": target,
        }
    )


def evidence(seed=7):
    rng = np.random.default_rng(seed)

    def trained(tells):
        model = Record(width=64, heads=2)
        model.fit(records(8192, rng, tells), epochs=4, batch_size=128, learning_rate=0.002, seed=seed)
        return lambda rows: model.predict(rows)["target"].struct["probability"].to_numpy()

    test = records(2048, rng, tells=True)
    chance, yes = trained(tells=True)(test), test["target"].to_numpy()
    ranking = np.mean(chance[yes][:, None] > chance[~yes]) + np.mean(chance[yes][:, None] == chance[~yes]) / 2
    yield "ranking where a field tells", ranking, ">", 0.98

    chance = trained(tells=False)
    for name, identities in (("where no field tells", "id"), ("for new identities", "new")):
        off = chance(records(2048, rng, False, identities)) - 0.5
        yield f"error of the chances {name}", np.sqrt(np.mean(off**2)), "<", 0.1
