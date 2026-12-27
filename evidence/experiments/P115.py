# %% [markdown]
# ---
# evidence-id: P115
# title: &question Can it predict a time that has not passed yet?
# description: Predict Durations whose moments are unknown, from a start to an end, since a fixed day, and since the
#   event before.
# evidence-group: Temporal
# evidence-readout:
# - label: From start to end
#   metric: &pair [checks, variance explained from a start to an end, value]
#   format: percent
# - label: Since the event before
#   metric: &gap [checks, variance explained since the event before, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record holds a signal, and the model predicts the hours that follow from it, twice. Once they are a
#     Duration from a start to an end, and once one since a fixed day. Each record also has two to five events, each
#     with a hint, and the model predicts how long each came after the one before it. A third model has the first hours
#     as a plain Number.
#   note: The hints carry noise, so the times between events cannot be told exactly.
#   comparison:
#     kind: Controlled comparison
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the hours. One is exact, and zero is no better
#       than answering with their mean.
#     direction: Higher is better
#     domain: [0, 1]
#     conditions:
#     - {label: From a start to an end, path: *pair, format: percent}
#     - {label: Since a fixed day, path: [checks, variance explained since a fixed day, value], format: percent}
#     - {label: The same as a Number, path: [checks, variance explained as a Number, value], format: percent}
#     - {label: Since the event before, path: *gap, format: percent}
# ---
#
# ## Example
#
# ```yaml
# signal: 0.7
# started: 2026-02-03 08:00
# ended: 2026-02-03 22:00
# events: [{hint: 0.1, at: 2026-02-03 08:00}, {hint: -1.2, at: 2026-02-03 05:40}]
# ```
#
# ## Comparison
#
# None of the moments is given to a model that predicts. Where wrong ones are given all the same they must change
# nothing, and of the first event of a list the model has to say that there is none before it.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Duration", "Number"]
# conditions = ["hidden-values", "varying-collections", "representations"]
# ///

import datetime

import numpy as np
import polars as pl
import relflow as rf

START = datetime.datetime(2026, 1, 1)


class Times(rf.Model):
    signal = rf.Number
    took = rf.Duration(source=("started", "ended"), granularity="hours", predict=True)
    due = rf.Duration(start=START, granularity="hours", predict=True)
    events = rf.Branch(
        length=5,
        hint=rf.Number,
        first=rf.Boolean,
        gap=rf.Duration(source="at", delta=True, granularity="hours", predict=True),
    )


class Number(rf.Model):
    signal = rf.Number
    took = rf.Number(source="hours", predict=True)


def records(count, rng):
    rows = []
    for signal in rng.uniform(-10, 10, count):
        hours, gaps = 1.75 * signal + rng.normal(0, 0.1), rng.uniform(-8, 8, rng.integers(2, 6))
        started = START + datetime.timedelta(days=int(rng.integers(-500, 501)))
        moments = [started + datetime.timedelta(hours=past) for past in np.cumsum(gaps)]
        rows.append(
            {
                "signal": signal,
                "hours": hours,
                "started": started,
                "ended": started + datetime.timedelta(hours=hours),
                "due": START + datetime.timedelta(hours=hours),
                "events": [
                    {"hint": gap / 2 + rng.normal(0, 0.15), "first": at == 0, "at": moment, "gap": gap}
                    for at, (gap, moment) in enumerate(zip(gaps, moments, strict=True))
                ],
            }
        )
    return pl.DataFrame(rows)


def evidence(seed=11501):
    rng = np.random.default_rng(seed)
    train, test = records(4096, rng), records(1024, rng)
    times, number = Times(width=64, heads=2), Number(width=64, heads=2)
    for model in (times, number):
        model.fit(train, epochs=10, learning_rate=0.002, seed=seed)

    def explained(said, truth):
        return 1 - np.mean((said - truth) ** 2) / truth.var()

    known = test.select("signal", events=pl.col("events").list.eval(pl.element().struct.with_fields(at=None)))
    said, hours = times.predict(known), test["hours"].to_numpy()
    took, due = (said[name].struct["value"].to_numpy() for name in ("took", "due"))
    yield "variance explained from a start to an end", explained(took, hours), ">", 0.94
    yield "variance explained since a fixed day", explained(due, hours), ">", 0.94
    plain = number.predict(test.select("signal"))["took"].struct["value"].to_numpy()
    yield "variance explained as a Number", explained(plain, hours), ">", 0.94

    events, gaps = test["events"].explode().struct, said["events"].explode().struct["gap"].struct
    first, present = events["first"].to_numpy(), gaps["present"].to_numpy() > 0.5
    yield (
        "variance explained since the event before",
        explained(gaps["value"].to_numpy()[~first], events["gap"].to_numpy()[~first]),
        ">",
        0.9,
    )
    yield "events whose having one before is told right", np.mean(present == ~first), ">", 0.98

    wrong = pl.lit(START - datetime.timedelta(days=1000))
    at = pl.element().struct.with_fields(at=wrong + pl.duration(days=pl.field("hint").rank()))
    lied = test.select("signal", events=pl.col("events").list.eval(at), started=wrong, ended=wrong, due=wrong)
    change = np.abs(times.predict(lied)["took"].struct["value"].to_numpy() - took).max()
    yield "largest change from wrong moments", change, "<", 1e-5
