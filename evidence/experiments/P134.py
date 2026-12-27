# %% [markdown]
# ---
# evidence-id: P134
# title: &question Do unlabeled series help where only few have labels?
# description: Learn the period of noisy series from 24 labels, with and without filling in 2,048 unlabeled series
#   first.
# evidence-group: Time series
# evidence-readout:
# - {label: Pretrained by filling in, metric: &filled [checks, accuracy after filling in rows, value], format: percent}
# - {label: From scratch, metric: &scratch [checks, accuracy from scratch, value], format: percent}
# evidence-review:
#   question: *question
#   modeling: Each series is a cycle of 10, 12 or 14 rows under noise as large as itself, and the model says which. Only
#     24 series have labels. One encoder first learns from 2,048 series without any, by filling in rows that are hidden
#     from it. Then its task is dropped, the label is added, and it trains on the 24. Another trains on the 24 alone.
#   note: The other task for this, `rf.contrast`, tells windows of a series apart. On series that differ only in a
#     period it helps little, and it is measured without a limit that says it should.
#   comparison:
#     kind: Controlled comparison
#     metric: Accuracy
#     definition: The share of new series whose period is named right. Guessing gets a third.
#     direction: Higher is better
#     domain: [0, 1]
#     conditions:
#     - {label: Pretrained by filling in rows, path: *filled, format: percent}
#     - label: Pretrained by telling windows apart
#       path: [checks, accuracy after telling windows apart, value]
#       format: percent
#     - {label: "From scratch, as many steps in all", path: *scratch, format: percent}
# ---
#
# ## Example
#
# ```yaml
# series: [{y: 0.3}, {y: 1.9}, {y: -0.4}, {y: 1.1}, {y: 0.2}]
# period: twelve
# ```
#
# ## Comparison
#
# The encoder that starts from scratch trains on the labeled series for as many steps as the others take in both phases,
# so that more training is not what makes the difference.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "training"
# types = ["Number", "Category"]
# conditions = ["transfer", "objectives", "limited-information"]
# ///

import numpy as np
import polars as pl
import relflow as rf

PERIODS = {"ten": 10, "twelve": 12, "fourteen": 14}


class Series(rf.Branch):
    y = rf.Number


def series(count, rng):
    t, names = np.arange(48), rng.permutation(np.resize(list(PERIODS), count))
    waves = [np.sin(2 * np.pi * t / PERIODS[name] + rng.uniform(0, 2 * np.pi)) + rng.normal(size=48) for name in names]
    return pl.DataFrame({"series": [[{"y": y} for y in wave] for wave in waves], "period": names})


def evidence(seed=13401):
    rng = np.random.default_rng(seed)
    unlabeled, labeled, test = series(2048, rng).select("series"), series(24, rng), series(600, rng)

    def accuracy(task=None):
        branch = Series(length=48, mixer="convolution", layers=4, task=task)
        model = rf.Model(width=32, heads=2, series=branch)
        settings = {"batch_size": 32, "learning_rate": 0.002, "seed": seed, "epochs": 1000}
        if task is not None:
            model.fit(unlabeled, steps=600, **settings)
            model.update(rf.get("/series"), task=None)
        rf.seed(seed)
        model.extend(rf.get("/"), period=rf.Category(predict=True))
        model.fit(labeled, steps=800 if task is None else 200, **settings)
        return (model.predict(test)["period"].struct["value"] == test["period"]).mean()

    filled, scratch = accuracy(rf.reconstruct(rate=0.3, span=4)), accuracy()
    yield "accuracy after filling in rows", filled, ">", 0.6
    yield "accuracy from scratch", scratch, "<", 0.7
    yield "accuracy gained by filling in rows first", filled - scratch, ">", 0.1
    yield "accuracy after telling windows apart", accuracy(rf.contrast(width=32, overlap=0.5, mask=0.3)), ">", 0.25
