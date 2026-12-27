# %% [markdown]
# ---
# evidence-id: P136
# title: &question Can a forecast use what is known in advance?
# description: Forecast series that rise with every promotion, with and without the promotions that are planned.
# evidence-group: Time series
# evidence-readout:
# - {label: Promotions known, metric: &known [checks, error with the promotions known, value], format: error}
# - {label: Promotions hidden, metric: &hidden [checks, error with the promotions hidden, value], format: error}
# evidence-review:
#   question: *question
#   modeling: Each series is a level and a cycle of twelve rows, 1.5 higher in rows with a promotion, which come at
#     random. Two models read 48 rows and forecast the next six. To one the promotions to come are `known`, and to the
#     other they are not.
#   note: Nothing in the past tells when a promotion comes.
#   comparison:
#     kind: Controlled comparison
#     metric: Error, as a share of the last season's
#     definition: The mean absolute error of the six rows over that of repeating what was there twelve rows earlier.
#     direction: Lower is better
#     conditions:
#     - {label: Promotions known, path: *known, format: number}
#     - {label: Promotions hidden, path: *hidden, format: number}
# ---
#
# ## Example
#
# ```yaml
# series:
# - {y: 0.4, promotion: false}
# - {y: 2.3, promotion: true}
# - {y: null, promotion: true}
# ```
#
# ## Comparison
#
# Both models train on the same series and differ only in what they may see of the rows to come. The one that sees
# nothing of the promotions can at best hedge between a row with one and a row without.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "training"
# types = ["Number", "Boolean"]
# conditions = ["hidden-values", "objectives"]
# ///

import numpy as np
import polars as pl
import relflow as rf

LENGTH, HORIZON, SEASON = 48, 6, 12


class Series(rf.Branch):
    y = rf.Number
    promotion = rf.Boolean


def series(count, rng):
    t, promotion = np.arange(LENGTH + HORIZON), rng.random((count, LENGTH + HORIZON)) < 0.25
    cycle = np.sin(2 * np.pi * t / SEASON + rng.uniform(0, 2 * np.pi, (count, 1)))
    y = rng.normal(size=(count, 1)) + rng.uniform(0.5, 1.5, (count, 1)) * cycle + 1.5 * promotion
    return y + rng.normal(0, 0.1, y.shape), promotion


def records(y, promotion, future=False, known=False):
    """A record for each series. As the `future`, its last rows lack y, and the promotion unless that is `known`."""
    rows = []
    for values, flags in zip(y, promotion, strict=True):
        ahead = [future and t >= LENGTH for t in range(len(values))]
        rows.append(
            [
                {"y": None if later else value, "promotion": None if later and not known else bool(flag)}
                for value, flag, later in zip(values, flags, ahead, strict=True)
            ]
        )
    return pl.DataFrame({"series": rows})


def evidence(seed=13601):
    rng = np.random.default_rng(seed)
    train, (y, promotion) = records(*series(2048, rng)), series(512, rng)
    seasonal = np.abs(y[:, LENGTH - SEASON : LENGTH - SEASON + HORIZON] - y[:, LENGTH:]).mean()

    def error(known):
        task = rf.forecast(horizon=HORIZON, targets="y", known=("promotion",) if known else ())
        model = rf.Model(width=32, heads=2, series=Series.series(length=LENGTH, task=task))
        model.fit(train, epochs=12, batch_size=32, learning_rate=0.002, seed=seed)
        said = model.predict(records(y, promotion, future=True, known=known))["series"].explode()
        said = said.struct["y"].struct["value"].to_numpy().reshape(len(y), -1)
        return np.abs(said[:, LENGTH:] - y[:, LENGTH:]).mean() / seasonal

    known, hidden = error(known=True), error(known=False)
    yield "error with the promotions known", known, "<", 0.5
    yield "error with the promotions hidden", hidden, ">", 0.6
