# %% [markdown]
# ---
# evidence-id: P910
# title: &question Does a profile see places move or spread out?
# description: Move deliveries around a city to the east, or spread them wider, and compare each profile with the usual
#   one.
# evidence-group: Profile
# evidence-readout:
# - {label: 10 km to the east, metric: &east [checks, score of places 10 km to the east, value], format: number}
# - {label: Twice as wide, metric: &wide [checks, score of places spread twice as wide, value], format: number}
# evidence-review:
#   question: *question
#   modeling: Each delivery has a place within about 20 km of the middle of Paris. In 10,000 deliveries the places lie
#     10 km further to the east, or are spread twice as wide. Their profile is compared with that of 10,000 usual ones.
#   note: Nothing is trained. A score of 0.1 is the line for a move that matters.
#   comparison:
#     kind: Recorded conditions
#     metric: Drift score
#     definition: How far the places moved from one profile to another, from 0 for nothing to 1 for nothing in common,
#       less what sampling alone gives.
#     direction: Higher is better for a move, and lower where nothing moved
#     conditions:
#     - {label: 10 km to the east, path: *east, format: number}
#     - {label: Spread twice as wide, path: *wide, format: number}
#     - {label: Nothing moved, path: [checks, score when nothing moved, value], format: number}
# ---
#
# ## Example
#
# ```yaml
# place: [48.91, 2.29]
# late: false
# ```
#
# ## Comparison
#
# Every score is against the same profile of usual deliveries. Each move must score over 0.1, and a fresh sample of
# usual deliveries under half of that.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Coordinates"]
# conditions = ["transformations", "fresh-records"]
# ///

import numpy as np
import polars as pl
import relflow as rf

PARIS, KILOMETER = np.array([48.86, 2.35]), np.array([1 / 111.3, 1 / 73.2])  # in degrees of latitude and longitude


class Delivery(rf.Model):
    place = rf.Coordinates
    late = rf.Boolean(predict=True)


def deliveries(rng, east=0.0, spread=10.0, count=10_000):
    place = PARIS + KILOMETER * (rng.normal(0, spread, (count, 2)) + [0, east])
    return pl.DataFrame({"place": place, "late": rng.random(count) < 0.5})


def evidence(seed=91001):
    rng = np.random.default_rng(seed)
    usual = Delivery().profile(deliveries(rng))

    def score(**moved):
        found = Delivery().profile(deliveries(rng, **moved)).drift(usual)
        return found.filter(field="/place", part="values")["score"].item()

    yield "score of places 10 km to the east", score(east=10), ">", 0.1
    yield "score of places spread twice as wide", score(spread=20), ">", 0.1
    yield "score when nothing moved", score(), "<", 0.05
