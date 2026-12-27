# %% [markdown]
# ---
# evidence-id: P126
# title: &question Can an Index give attention the time between records?
# description: Tell whether a payment came more than two days after its invoice, among other events at irregular hours.
# evidence-group: Temporal
# evidence-readout:
# - {label: With an Index, metric: &index [checks, accuracy with an Index, value], format: percent}
# - {label: With the order alone, metric: &order [checks, accuracy with the order alone, value], format: percent}
# evidence-review:
#   question: *question
#   modeling: Each record is a history of three to eight events at irregular hours, among them one invoice and one
#     payment, and the model predicts whether the payment came more than 48 hours after the invoice. How many events lie
#     between the two says nothing of it. One branch has an Index over the moments, one reads the hours as a Number, and
#     one only the order.
#   note: The histories span five days.
#   comparison:
#     kind: Controlled comparison
#     metric: Accuracy
#     definition: The share of new histories answered right. Half of them are late, so guessing gets one half.
#     direction: Higher is better, and the order alone cannot tell
#     domain: [0, 1]
#     conditions:
#     - {label: An Index over the moments, path: *index, format: percent}
#     - {label: The hours as a Number, path: [checks, accuracy with the hours as a Number, value], format: percent}
#     - {label: The order alone, path: *order, format: percent}
# ---
#
# ## Example
#
# ```yaml
# events:
# - {kind: other, at: 2026-01-04 03:10}
# - {kind: invoice, at: 2026-01-04 09:30}
# - {kind: payment, at: 2026-01-07 11:00}
# late: true
# ```
#
# ## Comparison
#
# The three models have the same shape and training. With the Index, the order in which the events are given must not
# matter, and neither may moving a whole history by more than a year.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "structure"
# types = ["Index"]
# conditions = ["representations", "transformations", "varying-collections"]
# ///

import datetime

import numpy as np
import polars as pl
import relflow as rf

KIND = {"kind": rf.Enum("invoice", "payment", "other")}


def histories(count, rng):
    rows = []
    for late in rng.integers(2, size=count) == 1:
        gap = rng.uniform(48, 94) if late else rng.uniform(2, 48)
        between, outside, start = rng.integers(4), rng.integers(1, 4), rng.uniform(0, 120 - gap)
        others = [*rng.uniform(start, start + gap, between), *(rng.uniform(start + gap, 145, outside) % 120)]
        others = [
            hour if hour > start + gap or at < between else rng.uniform(0, start) for at, hour in enumerate(others)
        ]
        events = sorted([(start, "invoice"), (start + gap, "payment"), *((hour, "other") for hour in others)])
        base = datetime.datetime(2026, 1, 1) + datetime.timedelta(days=int(rng.integers(-300, 301)))
        rows.append(
            {
                "events": [
                    {"kind": kind, "hour": hour - events[0][0], "at": base + datetime.timedelta(hours=hour)}
                    for hour, kind in events
                ],
                "late": late,
            }
        )
    return pl.DataFrame(rows)


def evidence(seed=12601):
    rng = np.random.default_rng(seed)
    train, test = histories(4096, rng), histories(1024, rng)

    def trained(**fields):
        model = rf.Model(width=64, heads=2, events=rf.Branch(length=8, **KIND, **fields), late=rf.Boolean(predict=True))
        model.fit(train, epochs=20, learning_rate=0.002, seed=seed)
        return model

    def chance(model, rows=test):
        return model.predict(rows)["late"].struct["probability"].to_numpy()

    def accuracy(values):
        return np.mean((values > 0.5) == test["late"].to_numpy())

    timed = trained(at=rf.Index(granularity="hours"))
    plain = chance(timed)
    yield "accuracy with an Index", accuracy(plain), ">", 0.95
    yield "accuracy with the hours as a Number", accuracy(chance(trained(hour=rf.Number))), ">", 0.95
    yield "accuracy with the order alone", accuracy(chance(trained())), "<", 0.65

    backwards = test.with_columns(pl.col("events").list.reverse())
    yield "largest change when events are given backwards", np.abs(chance(timed, backwards) - plain).max(), "<", 1e-4
    later = pl.element().struct.with_fields(at=pl.field("at") + pl.duration(days=400))
    moved = test.with_columns(pl.col("events").list.eval(later))
    yield "largest change when histories move 400 days", np.abs(chance(timed, moved) - plain).max(), "<", 1e-5
