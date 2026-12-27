# %% [markdown]
# ---
# evidence-id: P060
# title: &question Can it learn a 90% probability without a useful input?
# description: Say how likely an answer is that nine records in ten have, whatever else they hold.
# evidence-group: Calibration
# evidence-readout:
# - {label: As a Category, metric: &label [checks, error of the chance as a Category, value], format: error}
# - {label: As a Boolean, metric: &flag [checks, error of the chance as a Boolean, value], format: error}
# evidence-review:
#   question: *question
#   modeling: Each record holds one of 4,096 identities, and the answer is yes nine times in ten, whoever it is. The
#     right thing to say of every record is a chance of 0.9. The model predicts the answer twice, as a Category and as a
#     Boolean.
#   note: Each identity comes about eight times in training, enough to mistake its luck for a habit.
#   comparison:
#     kind: Controlled comparison
#     metric: Error of the chance
#     definition: The root of the mean squared distance between the predicted chance of a yes and 0.9.
#     direction: Lower is better
#     conditions:
#     - {label: As a Category, path: *label, format: number}
#     - label: "As a Category, new identities"
#       path: [checks, error of the chance for new identities, value]
#       format: number
#     - {label: As a Boolean, path: *flag, format: number}
# ---
#
# ## Example
#
# ```yaml
# identity: id-2203
# label: yes
# flag: true
# ```
#
# ## Comparison
#
# Accuracy cannot tell a model that says 0.9 from one that always says yes, so the chances themselves are compared with
# 0.9, for identities seen in training and for new ones.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Category", "Boolean"]
# conditions = ["unseen-identities", "limited-information"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Prior(rf.Model):
    identity = rf.Category
    label = rf.Category(predict=True)
    flag = rf.Boolean(predict=True)


def records(count, rng, identities="id"):
    yes = rng.random(count) < 0.9
    identity = [f"{identities}-{which}" for which in rng.integers(4096, size=count)]
    return pl.DataFrame({"identity": identity, "label": np.where(yes, "yes", "no"), "flag": yes})


def evidence(seed=7601):
    rng = np.random.default_rng(seed)
    model = Prior(width=64, heads=2)
    model.fit(records(32768, rng), epochs=2, batch_size=128, learning_rate=0.002, seed=seed)

    def chances(rows):
        """How likely a yes is, as the Category and as the Boolean say it."""
        said = model.predict(rows)
        label = said["label"].struct
        sure = label["probability"].to_numpy()
        return np.where(label["value"] == "yes", sure, 1 - sure), said["flag"].struct["probability"].to_numpy()

    def error(chance):
        return np.sqrt(np.mean((chance - 0.9) ** 2))

    label, flag = chances(records(8192, rng))
    yield "error of the chance as a Category", error(label), "<", 0.03
    yield "error of the chance for new identities", error(chances(records(8192, rng, "new"))[0]), "<", 0.03
    yield "error of the chance as a Boolean", error(flag), "<", 0.03
