# %% [markdown]
# ---
# evidence-id: P137
# title: &question Does a convolution of the default depth see the start of a long history?
# description: Forecast a level that only the first rows of a history of 336 show, with the default depth and with a
#   small one.
# evidence-group: Time series
# evidence-readout:
# - {label: Default depth, metric: &default [checks, error at the default depth, value], format: error}
# - {label: Four layers, metric: &shallow [checks, error with four layers, value], format: error}
# evidence-review:
#   question: *question
#   modeling: Each series opens at a level of 1.5 or -1.5 for 48 rows, goes on as noise for 288, and returns to that
#     level in the six rows to forecast. A convolution of the depth that relflow chooses for this length reaches
#     back to the opening, and one of four layers does not.
#   note: The depth follows from the length of the branch and its horizon, here 342 rows.
#   comparison:
#     kind: Controlled comparison
#     metric: Error, as a share of forecasting the mean
#     definition: The mean absolute error of the six rows over that of always giving their mean. One is no better than
#       that.
#     direction: Lower is better
#     conditions:
#     - {label: The default depth, path: *default, format: number}
#     - {label: Four layers, path: *shallow, format: number}
# ---
#
# ## Example
#
# ```yaml
# series: [{y: 1.4}, {y: 1.6}, {y: 1.5}, {y: -0.3}, {y: 0.8}, {y: null}]
# ```
#
# ## Comparison
#
# The two models differ in their number of layers alone. What tells the level lies far behind more rows of noise than
# four layers can see.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "structure"
# types = ["Number"]
# conditions = ["limited-information", "noise"]
# ///

import numpy as np
import polars as pl
import relflow as rf

LENGTH, HORIZON, OPENING = 336, 6, 48


class Series(rf.Branch):
    y = rf.Number


def series(count, rng):
    level, y = rng.choice([-1.5, 1.5], (count, 1)), rng.normal(size=(count, LENGTH + HORIZON))
    y[:, :OPENING] = level + rng.normal(0, 0.2, (count, OPENING))
    y[:, LENGTH:] = level + rng.normal(0, 0.2, (count, HORIZON))
    return y


def records(y, future=False):
    return pl.DataFrame(
        {"series": [[{"y": None if future and t >= LENGTH else value} for t, value in enumerate(row)] for row in y]}
    )


def evidence(seed=13701):
    rng = np.random.default_rng(seed)
    train, test = series(1024, rng), series(256, rng)
    ahead = test[:, LENGTH:]

    def error(**depth):
        task = rf.forecast(horizon=HORIZON, targets="y")
        model = rf.Model(width=32, heads=2, series=Series.series(length=LENGTH, task=task, **depth))
        model.fit(records(train), epochs=10, batch_size=32, learning_rate=0.002, seed=seed)
        said = model.predict(records(test, future=True))["series"].explode().struct["y"].struct["value"].to_numpy()
        return np.abs(said.reshape(len(test), -1)[:, LENGTH:] - ahead).mean() / np.abs(ahead - ahead.mean()).mean()

    yield "error at the default depth", error(), "<", 0.5
    yield "error with four layers", error(layers=4), ">", 0.8
