# %% [markdown]
# ---
# evidence-id: P044
# title: &question Can it learn the month from the day number?
# description: Name the month of a date from its day of the year, for days that no training record had.
# evidence-group: Temporal
# evidence-readout:
# - {label: New days, metric: &new [checks, accuracy on new days, value], format: percent}
# - label: Dates of other records
#   metric: &other [checks, accuracy with the date of another record, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record holds a date, read only as its day of the year, and the model names the month. It trains on
#     the odd days of each month, and is asked for the even days of other years, so it has to fill in between days that
#     it knows.
#   note: All years are ordinary ones, so a day of the year is always the same date.
#   comparison:
#     kind: Controlled comparison
#     metric: Accuracy
#     definition: The share of dates whose month is named right. Naming one month for all of them gets about one in
#       twelve.
#     direction: Higher is better for a record's own date
#     domain: [0, 1]
#     conditions:
#     - {label: New days, path: *new, format: percent}
#     - {label: The date of another record, path: *other, format: percent}
# ---
#
# ## Example
#
# ```yaml
# date: 2023-04-16
# month: April
# ```
#
# ## Comparison
#
# Giving each record the date of another keeps the dates and the months as they were and breaks the link between them.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Period"]
# conditions = ["unseen-inputs", "changed-associations"]
# ///

import calendar
import datetime

import polars as pl
import relflow as rf


class Moment(rf.Model):
    date = rf.Period("day_of_year")
    month = rf.Category(predict=True)


def days(years, odd):
    first = [datetime.date(year, 1, 1) for year in years]
    dates = [start + datetime.timedelta(days=day) for start in first for day in range(365)]
    dates = [date for date in dates if date.day % 2 == odd]
    return pl.DataFrame({"date": dates, "month": [calendar.month_name[date.month] for date in dates]})


def evidence(seed=41):
    model = Moment(width=64, heads=4, layers=2)
    model.fit(days((2017, 2018, 2019), odd=1), epochs=150, batch_size=64, learning_rate=0.003, seed=seed)

    test = days((2023, 2025), odd=0)
    yield "accuracy on new days", (model.predict(test)["month"].struct["value"] == test["month"]).mean(), ">", 0.9
    other = test.with_columns(pl.col("date").shuffle(seed))
    share = (model.predict(other)["month"].struct["value"] == test["month"]).mean()
    yield "accuracy with the date of another record", share, "<", 0.2
