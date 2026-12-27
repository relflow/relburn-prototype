# %% [markdown]
# ---
# evidence-id: P042
# title: &question Does a Period know no more than the parts it is given?
# description: Answer questions about a moment from some parts of it, with and without the part that the answer needs.
# evidence-group: Temporal
# evidence-readout:
# - label: Opening hours from weekday and hour
#   metric: &both [checks, opening hours from the weekday and the hour, value]
#   format: percent
# - label: From the weekday alone
#   metric: &weekday [checks, opening hours from the weekday alone, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record holds a moment, read only as the calendar parts that a model is given. One question is whether
#     a shop is open, from Monday to Friday between nine and five, which takes the weekday and the hour. Another is the
#     weekday, which the day of the year does not tell across years. The last is the month of the sixtieth day of a
#     year, which is February 29 in a leap year and March 1 in others.
#   note: Moments to answer for are from other years than those in training.
#   comparison:
#     kind: Controlled comparison
#     metric: Accuracy
#     definition: The share of new moments answered right. Without the part that is missing, no model can do better than
#       0.75 for the opening hours, about one in seven for the weekday, and one half for the month.
#     direction: Higher is better with every part that the answer needs, and lower without
#     domain: [0, 1]
#     conditions:
#     - {label: Opening hours from the weekday, path: *weekday, format: percent}
#     - {label: Opening hours from the hour, path: [checks, opening hours from the hour alone, value], format: percent}
#     - {label: Opening hours from both, path: *both, format: percent}
#     - label: Weekday from the day of the year
#       path: [checks, the weekday from the day of the year, value]
#       format: percent
#     - {label: Weekday from its own part too, path: [checks, the weekday with its own part, value], format: percent}
#     - label: Month from the day of the year
#       path: [checks, the month from the day of the year, value]
#       format: percent
#     - label: Month with the week of the month
#       path: [checks, the month with the week of the month, value]
#       format: percent
# ---
#
# ## Example
#
# ```yaml
# moment: 2024-03-08 14:00
# answer: open
# ```
#
# ## Comparison
#
# Each question is put to two models or more that read the same moments through different parts. A model that got more
# right than its parts allow would have the moment from somewhere else.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Period"]
# conditions = ["limited-information", "representations"]
# ///

import calendar
import datetime

import numpy as np
import polars as pl
import relflow as rf


def openings(count, years, rng):
    """Moments of which half are in opening hours, and the others miss them by the hour or by the day."""
    kind = rng.choice(3, count, p=[0.5, 0.25, 0.25])
    hour = np.where(kind == 1, rng.choice([*range(9), *range(17, 24)], count), rng.integers(9, 17, count))
    weekday = np.where(kind == 2, rng.integers(5, 7, count), rng.integers(5, size=count))
    monday = datetime.datetime(years[0], 1, 1) + datetime.timedelta(
        days=(7 - datetime.date(years[0], 1, 1).weekday()) % 7
    )
    days = 7 * rng.integers(52 * len(years), size=count) + weekday
    moments = [monday + datetime.timedelta(days=int(d), hours=int(h)) for d, h in zip(days, hour, strict=True)]
    return pl.DataFrame({"moment": moments, "answer": np.where(kind == 0, "open", "closed")})


def weekdays(count, years, rng):
    days = rng.integers(365 * len(years), size=count)
    moments = [datetime.datetime(years[0], 1, 1) + datetime.timedelta(days=int(day)) for day in days]
    return pl.DataFrame({"moment": moments, "answer": [calendar.day_name[moment.weekday()] for moment in moments]})


def sixtieths(count, years, rng):
    moments = [datetime.datetime(year, 1, 1) + datetime.timedelta(days=59) for year in years]
    february, march = ([moment for moment in moments if moment.month == month] for month in (2, 3))
    chosen = [(february, march)[at % 2][rng.integers((len(february), len(march))[at % 2])] for at in range(count)]
    return pl.DataFrame({"moment": chosen, "answer": [calendar.month_name[moment.month] for moment in chosen]})


def evidence(seed=59):
    rng = np.random.default_rng(seed)

    def accuracy(made, *parts):
        model = rf.Model(width=64, heads=4, layers=2, moment=rf.Period(*parts), answer=rf.Category(predict=True))
        model.fit(made(2048, range(1950, 1990), rng), epochs=20, batch_size=128, learning_rate=0.003, seed=seed)
        test = made(1024, range(2000, 2040), rng)
        return (model.predict(test)["answer"].struct["value"] == test["answer"]).mean()

    yield "opening hours from the weekday alone", accuracy(openings, "day_of_week"), "<", 0.82
    yield "opening hours from the hour alone", accuracy(openings, "hour_of_day"), "<", 0.82
    yield "opening hours from the weekday and the hour", accuracy(openings, "day_of_week", "hour_of_day"), ">", 0.95
    yield "the weekday from the day of the year", accuracy(weekdays, "day_of_year"), "<", 0.25
    yield "the weekday with its own part", accuracy(weekdays, "day_of_year", "day_of_week"), ">", 0.95
    yield "the month from the day of the year", accuracy(sixtieths, "day_of_year"), "<", 0.6
    yield "the month with the week of the month", accuracy(sixtieths, "day_of_year", "week_of_month"), ">", 0.95
