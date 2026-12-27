# %% [markdown]
# ---
# evidence-id: P133
# title: &question Can it forecast the next rows of a seasonal series?
# description: Forecast six rows of series with a level, a trend and a cycle, through four designs of a branch.
# evidence-group: Time series
# evidence-readout:
# - {label: Convolution, metric: &convolution [checks, error of the convolution, value], format: error}
# - {label: No mixer, metric: &unmixed [checks, error without a mixer, value], format: error}
# evidence-review:
#   question: *question
#   modeling: Each series adds a level, a trend, a cycle of twelve rows and noise. A model reads 48 rows of it and
#     forecasts the next six. Three designs mix the rows, with `Branch.series` and its convolution, with attention in
#     its place, and with an ordinary branch and an Index. The fourth is `Branch.series` without a mixer, in which no
#     row sees another.
#   note: One layer of attention does worse than repeating the last season, and still far better than no mixer. Every
#     series has the same length and the same period.
#   comparison:
#     kind: Controlled comparison
#     metric: Error, as a share of the last season's
#     definition: The mean absolute error of the six rows over that of repeating what was there twelve rows earlier.
#     direction: Lower is better
#     conditions:
#     - {label: Branch.series with its convolution, path: *convolution, format: number}
#     - {label: Branch.series with attention, path: [checks, error of attention, value], format: number}
#     - {label: An ordinary branch with an Index, path: [checks, error of an Index, value], format: number}
#     - {label: Branch.series without a mixer, path: *unmixed, format: number}
# ---
#
# ## Example
#
# ```yaml
# series: [{t: 0, y: 0.41}, {t: 1, y: 0.95}, {t: 2, y: 1.38}, {t: 3, y: 1.52}]
# ```
#
# ## Comparison
#
# All four designs train on the same series and forecast the same new ones. Repeating the last season is a fair guess
# that needs no training, and its error is that of the noise and the trend.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "training"
# types = ["Number", "Index"]
# conditions = ["limited-information", "objectives"]
# ///

import numpy as np
import polars as pl
import relflow as rf

LENGTH, HORIZON, SEASON = 48, 6, 12


class Series(rf.Branch):
    y = rf.Number


class Indexed(rf.Branch):
    t = rf.Index
    y = rf.Number


def series(count, rng):
    t = np.arange(LENGTH + HORIZON)
    level, slope, height = (
        rng.normal(size=(count, 1)),
        rng.uniform(-0.03, 0.03, (count, 1)),
        rng.uniform(0.5, 1.5, (count, 1)),
    )
    cycle = height * np.sin(2 * np.pi * t / SEASON + rng.uniform(0, 2 * np.pi, (count, 1)))
    return level + slope * t + cycle + rng.normal(0, 0.1, (count, len(t)))


def records(values, known=None):
    """A record for each series, whose rows from `known` on have no value yet."""
    return pl.DataFrame(
        {
            "series": [
                [{"t": t, "y": y if known is None or t < known else None} for t, y in enumerate(row)] for row in values
            ]
        }
    )


def evidence(seed=13301):
    rng = np.random.default_rng(seed)
    train, test = series(2048, rng), series(512, rng)
    ahead = test[:, LENGTH:]
    seasonal = np.abs(test[:, LENGTH - SEASON : LENGTH - SEASON + HORIZON] - ahead).mean()

    def error(branch):
        model = rf.Model(width=32, heads=2, series=branch)
        model.fit(records(train), epochs=12, batch_size=32, learning_rate=0.002, seed=seed)
        said = model.predict(records(test, known=LENGTH))["series"].explode().struct["y"].struct["value"].to_numpy()
        return np.abs(said.reshape(ahead.shape[0], -1)[:, LENGTH:] - ahead).mean() / seasonal

    task = rf.forecast(horizon=HORIZON, targets="y")
    yield "error of the convolution", error(Series.series(length=LENGTH, task=task, layers=4)), "<", 1.0
    attention = Series.series(length=LENGTH, task=task, mixer="transformer", layers=1)
    yield "error of attention", error(attention), "<", 3.0
    yield "error of an Index", error(Indexed(length=LENGTH, task=task)), "<", 1.2
    yield "error without a mixer", error(Series.series(length=LENGTH, task=task, layers=0)), ">", 2.0
