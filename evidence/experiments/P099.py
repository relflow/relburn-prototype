# %% [markdown]
# ---
# evidence-id: P099
# title: &question Does a Duration read as well as the same time worked out as a Number?
# description: Learn from times since a fixed day, since another moment, and since the event before, against the same as
#   Numbers.
# evidence-group: Temporal
# evidence-readout:
# - {label: As Durations, metric: &durations [checks, variance explained with Durations, value], format: percent}
# - label: Worked out as Numbers
#   metric: &numbers [checks, variance explained with the same as Numbers, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each customer joined on some day and has two to six events, of which the branch keeps the last three. The
#     model predicts a score for every event that three times decide in equal parts, from a fixed day to joining, from
#     joining to the event, and from the event before it, which the branch may have dropped. One model reads the moments
#     as Durations, and the other reads the three times worked out beforehand.
#   note: The first event of a customer has no event before it, and nothing is added for it.
#   comparison:
#     kind: Controlled comparison
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the scores. A model that misses one of the three
#       times can reach about two thirds.
#     direction: Higher is better, but for the last
#     domain: [0, 1]
#     conditions:
#     - {label: As Durations, path: *durations, format: percent}
#     - {label: Worked out as Numbers, path: *numbers, format: percent}
#     - label: Durations from another customer's joining
#       path: [checks, variance explained with another day of joining, value]
#       format: percent
# ---
#
# ## Example
#
# ```yaml
# joined: 2025-03-01
# events:
# - {at: 2025-03-09, score: -0.4}
# - {at: 2025-03-27, score: 1.3}
# ```
#
# ## Comparison
#
# Both models have the same shape and training. Where a customer gets the day that another one joined, two of the three
# times are wrong. Where every moment moves by the same time, and the time since the fixed day is switched off, nothing
# may change.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Duration", "Number"]
# conditions = ["changed-associations", "transformations", "representations", "varying-collections"]
# ///

import datetime

import numpy as np
import polars as pl
import relflow as rf

START = datetime.datetime(2025, 1, 1)


class Moments(rf.Model):
    tenure = rf.Duration(source="joined", start=START, granularity="days")
    events = rf.Branch(
        length=3,
        overflow="tail",
        age=rf.Duration(source=("../joined", "at"), granularity="days"),
        gap=rf.Duration(source="at", delta=True, granularity="days"),
        score=rf.Number(predict=True),
    )


class Numbers(rf.Model):
    tenure = rf.Number
    events = rf.Branch(length=3, overflow="tail", age=rf.Number, gap=rf.Number, score=rf.Number(predict=True))


def customers(count, rng):
    rows = []
    for _ in range(count):
        tenure, gaps = rng.uniform(-100, 100), rng.uniform(1, 21, rng.integers(2, 7))
        ages = rng.uniform(-60, 60) + np.cumsum(gaps)
        # Each time adds as much to the spread of the scores as the others.
        score = tenure / 58 - ages / 40 + np.where(np.arange(len(gaps)) > 0, (gaps - 11) / 5.8, 0)
        joined = START + datetime.timedelta(days=tenure)
        rows.append(
            {
                "joined": joined,
                "tenure": tenure,
                "events": [
                    {
                        "at": joined + datetime.timedelta(days=age),
                        "age": age,
                        "gap": gap if at else None,
                        "score": total,
                    }
                    for at, (age, gap, total) in enumerate(zip(ages, gaps, score, strict=True))
                ],
            }
        )
    return pl.DataFrame(rows)


def evidence(seed=9901):
    rng = np.random.default_rng(seed)
    train, test = customers(4096, rng), customers(1024, rng)
    score = test["events"].list.tail(3).explode().struct["score"].to_numpy()

    def said(model, rows=test):
        return model.predict(rows)["events"].list.tail(3).explode().struct["score"].struct["value"].to_numpy()

    def explained(values):
        return 1 - np.mean((values - score) ** 2) / score.var()

    durations, numbers = Moments(width=64, heads=2), Numbers(width=64, heads=2)
    for model in (durations, numbers):
        model.fit(train, epochs=10, learning_rate=0.002, seed=seed)
    yield "variance explained with Durations", explained(said(durations)), ">", 0.9
    yield "variance explained with the same as Numbers", explained(said(numbers)), ">", 0.9
    other = said(durations, test.with_columns(pl.col("joined").shuffle(seed)))
    yield "variance explained with another day of joining", explained(other), "<", 0.5

    later, at = pl.duration(days=371), pl.element().struct.with_fields(at=pl.field("at") + pl.duration(days=371))
    moved = test.with_columns(pl.col("joined") + later, pl.col("events").list.eval(at))
    durations.update(rf.get("/tenure"), active=False)
    yield (
        "largest change when every moment moves 371 days",
        np.abs(said(durations, moved) - said(durations)).max(),
        "<",
        1e-4,
    )
