# %% [markdown]
# ---
# evidence-id: P916
# title: &question Can it tell that two fields hold the same label?
# description: Say whether two cities are one and the same, most of which are rare, with one name for each or two.
# evidence-group: Labels
# evidence-readout:
# - {label: One name for a city, metric: &one [checks, ranking of pairs with a rare city, value], format: auc}
# - {label: A name for each field, metric: &apart [checks, the same with a name for each field, value], format: auc}
# evidence-review:
#   question: *question
#   modeling: Each record holds two cities out of 600, the same one twice in half the records, and the model says
#     whether they are the same. A tenth of the answers in training are drawn at random. Fields share what they learn of
#     a label, so equal names look equal. In a second run every city goes by another name in each field.
#   note: A city is rare if it comes up at most three times in training as the first of a pair.
#   comparison:
#     kind: Controlled comparison
#     metric: Ranking of equal pairs above others
#     definition: How often a pair of the same city is given a higher chance than a pair of two, ties counting half. One
#       half is chance.
#     direction: Higher is better
#     domain: [0, 1]
#     conditions:
#     - {label: One name for a city, path: *one, format: auc}
#     - {label: A name for each field, path: *apart, format: auc}
#     - {label: "One name, common cities", path: [checks, ranking of pairs with a common city, value], format: auc}
# ---
#
# ## Example
#
# ```yaml
# home: 412
# place: 412
# same: true
# ```
#
# ## Comparison
#
# With a name for each field, the model has to learn every pair of names by itself, and has too few examples of the rare
# ones.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Category", "Boolean"]
# conditions = ["transfer", "new-combinations", "noise"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Pair(rf.Model):
    home = rf.Category
    place = rf.Category
    same = rf.Boolean(predict=True)


def evidence(seed=91601):
    rng = np.random.default_rng(seed)
    cities = 600
    share = 1 / (np.arange(cities) + 5)

    def pairs(count):
        home, other = rng.choice(cities, (2, count), p=share / share.sum())
        return home, np.where(rng.random(count) < 0.5, home, other)

    (home, place), (asked, other) = pairs(8192), pairs(8192)
    said = np.where(rng.random(8192) < 0.1, rng.random(8192) < 0.5, home == place)
    rare = np.bincount(home, minlength=cities)[asked] <= 3

    def rankings(apart):
        model = Pair(width=64, heads=2)
        train = pl.DataFrame({"home": home, "place": place + apart, "same": said})
        model.fit(train, epochs=15, learning_rate=0.002, seed=seed)
        chance = model.predict(pl.DataFrame({"home": asked, "place": other + apart}))["same"].struct["probability"]
        for where in (rare, ~rare):
            yes, no = (chance.to_numpy()[where & (same == (asked == other))] for same in (True, False))
            yield np.mean(yes[:, None] > no) + np.mean(yes[:, None] == no) / 2

    (one, common), (apart, _) = rankings(0), rankings(cities)
    yield "ranking of pairs with a rare city", one, ">", 0.93
    yield "the same with a name for each field", apart, "<", 0.9
    yield "ranking gained by one name for a city", one - apart, ">", 0.08
    yield "ranking of pairs with a common city", common, ">", 0.97
