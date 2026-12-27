# %% [markdown]
# ---
# evidence-id: P084
# title: &question Does a capped list keep the end it is told to keep?
# description: Total the last four events of a longer history through a branch that holds no more than four.
# evidence-group: Temporal
# evidence-readout:
# - label: Keeping the last four
#   metric: &tail [checks, variance explained keeping the last four, value]
#   format: percent
# - label: Keeping the first four
#   metric: &head [checks, variance explained keeping the first four, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record holds a history of eight to twelve amounts, oldest first, and the model predicts the total of
#     the last four. The branch holds four events. One model keeps the last of them, by `overflow="tail"`, and the other
#     the first.
#   note: What a branch drops is gone for the model. The histories asked about last have up to sixteen events.
#   comparison:
#     kind: Controlled comparison
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the totals. One is exact, and zero is no better
#       than answering with their mean.
#     direction: Higher is better for the model that keeps the last events
#     domain: [0, 1]
#     conditions:
#     - {label: Keeping the last four, path: *tail, format: percent}
#     - label: "Keeping the last four, longer histories"
#       path: [checks, variance explained on longer histories, value]
#       format: percent
#     - {label: Keeping the first four, path: *head, format: percent}
# ---
#
# ## Example
#
# ```yaml
# events: [{amount: 0.3}, {amount: -0.8}, {amount: 0.5}, {amount: 0.2}, {amount: 0.9}, {amount: -0.1}, {amount: 0.4}]
# recent: 1.4
# ```
#
# ## Comparison
#
# The first four events say nothing of the last four, so the second model can only guess. For the first model, wild
# amounts in place of the events it drops must change nothing, not even in the last digit.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "structure"
# types = []
# conditions = ["longer-collections", "transformations", "varying-collections"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Event(rf.Branch):
    amount = rf.Number


class Last(rf.Model):
    events = Event(length=4, overflow="tail")
    recent = rf.Number(predict=True)


class First(rf.Model):
    events = Event(length=4, overflow="head")
    recent = rf.Number(predict=True)


def histories(count, rng, shortest=8, longest=12):
    amounts = [rng.uniform(-1, 1, size) for size in rng.integers(shortest, longest + 1, count)]
    events = [[{"amount": each} for each in history] for history in amounts]
    return pl.DataFrame({"events": events, "recent": [history[-4:].sum() for history in amounts]})


def evidence(seed=8401):
    rng = np.random.default_rng(seed)
    train, test, longer = histories(4096, rng), histories(1024, rng), histories(1024, rng, 13, 16)

    def said(model, rows):
        return model.predict(rows)["recent"].struct["value"].to_numpy()

    def explained(model, rows):
        return 1 - np.mean((said(model, rows) - rows["recent"].to_numpy()) ** 2) / rows["recent"].var()

    last, first = Last(width=64, heads=2), First(width=64, heads=2)
    for model in (last, first):
        model.fit(train, epochs=10, learning_rate=0.002, seed=seed)
    yield "variance explained keeping the last four", explained(last, test), ">", 0.88
    yield "variance explained on longer histories", explained(last, longer), ">", 0.88
    yield "variance explained keeping the first four", explained(first, test), "<", 0.2

    wild = [[{"amount": 1000.0}] * (len(events) + 1) + events[-4:].to_list() for events in test["events"]]
    change = np.abs(said(last, test.with_columns(events=pl.Series(wild))) - said(last, test)).max()
    yield "largest change from wild amounts among those dropped", change, "<", 1e-5
