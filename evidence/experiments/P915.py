# %% [markdown]
# ---
# evidence-id: P915
# title: &question Does what one field learns of a label help another?
# description: Learn what a trip costs between cities that are rare in one field and common in the other.
# evidence-group: Labels
# evidence-readout:
# - label: "Rare cities, one name for both fields"
#   metric: &one [checks, error on rare cities with one name for both fields, value]
#   format: percent
# - label: "The same, but names mean two things"
#   metric: &two [checks, error on rare cities where a name means two things, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: A trip from one city to another costs the height of the first less that of the second. A fifth of the
#     cities are left only once in training, though trips reach them as often as any other. Fields share what they learn
#     of a label, so the model can know the height of a rare city from the trips that reach it. It is held against a
#     model for which every city goes by another name in each field, so that nothing can be shared.
#   note: On the other cities the two differ by a few percent either way, depending on the seed. Where a name means one
#     thing in one field and something else in the other, sharing harms the labels that are rare. Such fields should be
#     given names of their own.
#   comparison:
#     kind: Controlled comparison
#     metric: Error against that with a name for each field
#     definition: The root of the mean squared error on new trips with one name for both fields, over the same with a
#       name for each. Below one, sharing helps, and above one it harms.
#     direction: Lower is better, and one is where sharing makes no difference
#     conditions:
#     - {label: Rare cities, path: *one, format: percent}
#     - label: Other cities
#       path: [checks, error on other cities with one name for both fields, value]
#       format: percent
#     - {label: "Rare cities, names mean two things", path: *two, format: percent}
#     - label: "Other cities, names mean two things"
#       path: [checks, error on other cities where a name means two things, value]
#       format: percent
# ---
#
# ## Example
#
# ```yaml
# home: 17
# away: 142
# cost: -0.8
# ```
#
# ## Comparison
#
# The heights that the second field stands for are those of the same cities, or in another run are drawn anew, so that
# equal names mean different things. There the help must be gone.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Category"]
# conditions = ["transfer", "unseen-values", "changed-associations", "noise"]
# ///

import numpy as np
import polars as pl
import relflow as rf

CITIES, RARE = 200, 40


class Trip(rf.Model):
    home = rf.Category
    away = rf.Category
    cost = rf.Number(predict=True)


def evidence(seed=91501):
    rng = np.random.default_rng(seed)
    home = rng.permutation(np.concatenate([np.arange(RARE), rng.integers(RARE, CITIES, 8192 - RARE)]))
    away, noise = rng.integers(CITIES, size=8192), rng.normal(0, 0.1, 8192)
    left, reached = rng.integers(CITIES, size=(2, 8192))
    heights, others = rng.normal(size=(2, CITIES))

    def errors(second, apart):
        """The errors on trips from rare cities and from others, given the heights that the second field stands for."""
        rows = pl.DataFrame({"home": home, "away": away + apart, "cost": heights[home] - second[away] + noise})
        model = Trip(width=64, heads=2)
        model.fit(rows, epochs=20, learning_rate=0.002, seed=seed)
        said = model.predict(pl.DataFrame({"home": left, "away": reached + apart}))["cost"].struct["value"].to_numpy()
        off = (said - heights[left] + second[reached]) ** 2
        return np.sqrt([off[left < RARE].mean(), off[left >= RARE].mean()])

    rare, usual = errors(heights, apart=0) / errors(heights, apart=CITIES)
    yield "error on rare cities with one name for both fields", rare, "<", 0.75
    yield "error on other cities with one name for both fields", usual, "<", 1.1
    rare, usual = errors(others, apart=0) / errors(others, apart=CITIES)
    yield "error on rare cities where a name means two things", rare, ">", 1.0
    yield "error on other cities where a name means two things", usual, "<", 1.3
