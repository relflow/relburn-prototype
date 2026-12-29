# %% [markdown]
# ---
# evidence-id: P921
# title: &question Does a profile tell a small move of a mean from chance, and leave the z out for a small batch?
# description: Shift amounts by three hundredths of a standard deviation, draw them again as they were, and read small
#   batches of skewed ones, and compare each profile with that of amounts drawn before it.
# evidence-group: Profile
# evidence-readout:
# - label: Amounts shifted by 0.03 standard deviations
#   metric: &shift [checks, mean_z of amounts shifted by 0.03 standard deviations, value]
#   format: number
# - label: Nothing moved
#   metric: &fresh [checks, largest mean_z by size of ten fresh samples, value]
#   format: number
# - label: Small batches with a z
#   metric: &small [checks, small batches of ten with a mean_z or a log_mean_z, value]
#   format: number
# evidence-review:
#   question: *question
#   modeling: An order has an amount, and whether it is late, which no amount tells. Normal amounts shift by 0.03
#     standard deviations, or do not move in ten pairs of fresh samples, with 200,000 orders on each side. Ten batches
#     of 20 lognormal amounts that did not move are each compared with 200,000 orders. The shift barely moves the drift
#     score, so only the z of the mean tells it from chance.
#   note: Nothing is trained. A fixed line of 0.1 on the score misses the shift, and a line of 5 on mean_z finds it. A z
#     of a few skewed values often passes that line by chance, so a side of fewer than 30 values has none. At 30 it
#     still can, though seldom, where values are as skewed as these.
#   comparison:
#     kind: Recorded conditions
#     metric: Standard errors the mean moved
#     definition: Welch's z of the mean of the amounts, from one profile to another. Of samples as large as these that
#       did not move, it passes 5 by size less than once in a million.
#     direction: Higher is better where the mean moved, and nearer 0 where it did not
#     domain: [0, 12]
#     conditions:
#     - {label: "Shifted by 0.03 standard deviations", path: *shift, format: number}
#     - {label: "Nothing moved, the largest of ten", path: *fresh, format: number}
# ---
#
# ## Example
#
# ```yaml
# amount: 101.3
# late: false
# ```
#
# ## Comparison
#
# Every sample is compared with a profile of orders drawn apart from it. The shift must pass a z of 5 while its score
# stays under the fixed line of 0.1, and each of ten fresh samples stays under 5 by size. The small batches have
# neither z, while each still has a `log_sd_ratio`, which shows that their amounts were compared.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Number"]
# conditions = ["transformations", "fresh-records", "limited-information"]
# ///

import numpy as np
import polars as pl
import relflow as rf

MANY, FEW = 200_000, 20


class Order(rf.Model):
    amount = rf.Number
    late = rf.Boolean(predict=True)


def profile(rng, amounts):
    """The profile of orders of these amounts, and whether they are late, which no amount tells."""
    return Order().profile(pl.DataFrame({"amount": amounts, "late": rng.random(len(amounts)) < 0.5}))


def drift(current, reference):
    """The score of the amounts of `current` against those of `reference`, and its measures by name."""
    found = current.drift(reference).filter(field="/amount", part="values").row(0, named=True)
    return found["score"], {each["name"]: each["value"] for each in found["measures"]}


def evidence(seed=92101):
    rng = np.random.default_rng(seed)

    def normal(mean=100.0):
        return profile(rng, rng.normal(mean, 15, MANY))

    score, moved = drift(normal(100 + 0.03 * 15), normal())
    yield "mean_z of amounts shifted by 0.03 standard deviations", moved["mean_z"], ">", 5
    yield "score of that shift which a fixed 0.1 line on the score misses", score, "<", 0.1
    fresh = [drift(normal(), normal())[1]["mean_z"] for _ in range(10)]
    yield "largest mean_z by size of ten fresh samples", max(abs(z) for z in fresh), "<", 5
    usual = profile(rng, rng.lognormal(size=MANY))
    small = [drift(profile(rng, rng.lognormal(size=FEW)), usual)[1] for _ in range(10)]
    with_z = sum("mean_z" in each or "log_mean_z" in each for each in small)
    yield "small batches of ten with a mean_z or a log_mean_z", with_z, "<", 1
    yield "small batches of ten with a log_sd_ratio", sum("log_sd_ratio" in each for each in small), ">", 9
