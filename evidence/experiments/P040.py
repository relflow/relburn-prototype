# %% [markdown]
# ---
# evidence-id: P040
# title: &question Does it matter to the model how values are grouped?
# description: Predict the largest session total of visits that hold the same values in different sessions.
# evidence-group: Structure
# evidence-readout:
# - label: Difference recovered
#   metric: &gap [checks, share of the difference between groupings recovered, value]
#   format: percent
# - {label: New visits, metric: &new [checks, variance explained on new visits, value], format: percent}
# evidence-review:
#   question: *question
#   modeling: Each visit holds three sessions of transactions, all of one amount, and the model predicts the total of
#     the largest session. Visits come in pairs that hold the same six transactions, once as two, two and two, and once
#     as one, four and one. Whoever loses the sessions must answer both alike.
#   note: Sessions hold up to four transactions, and visits always three sessions.
#   comparison:
#     kind: Baseline reference
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the answers. One is exact, and zero is no better
#       than answering with their mean.
#     direction: Higher is better
#     domain: [0, 1]
#     conditions:
#     - label: The best answer without sessions
#       path: [checks, variance explained without sessions at best, value]
#       format: percent
#     - {label: Trained model, path: *new, format: percent}
# ---
#
# ## Example
#
# ```yaml
# sessions:
# - {transactions: [{amount: 1.2}]}
# - {transactions: [{amount: 1.2}, {amount: 1.2}, {amount: 1.2}, {amount: 1.2}]}
# - {transactions: [{amount: 1.2}]}
# largest: 4.8
# ```
#
# ## Comparison
#
# The best that a reader without sessions can do is to answer each pair with its mean. The model must beat that, and
# find most of the difference within the pairs.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "structure"
# types = ["Number"]
# conditions = ["varying-collections", "limited-information"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Transaction(rf.Branch):
    amount = rf.Number


class Session(rf.Branch):
    transactions = Transaction(length=4)


class Visit(rf.Model):
    sessions = Session(length=3)
    largest = rf.Number(predict=True)


def pairs(count, rng):
    rows = []
    for amount in rng.uniform(0.4, 1.6, count):
        for sizes in ((2, 2, 2), (1, 4, 1)):
            sessions = [{"transactions": [{"amount": amount}] * size} for size in sizes]
            rows.append({"sessions": sessions, "largest": max(sizes) * amount})
    return pl.DataFrame(rows)


def evidence(seed=2601):
    rng = np.random.default_rng(seed)
    model = Visit(width=24, heads=4)
    model.fit(pairs(512, rng), epochs=20, learning_rate=0.003, seed=seed)

    test = pairs(256, rng)
    largest = test["largest"].to_numpy().reshape(-1, 2)
    said = model.predict(test)["largest"].struct["value"].to_numpy().reshape(-1, 2)
    alike = np.repeat(largest.mean(axis=1), 2).reshape(-1, 2)
    yield "variance explained without sessions at best", 1 - np.mean((alike - largest) ** 2) / largest.var(), "<", 0.7
    yield "variance explained on new visits", 1 - np.mean((said - largest) ** 2) / largest.var(), ">", 0.85
    found = np.mean(said[:, 1] - said[:, 0]) / np.mean(largest[:, 1] - largest[:, 0])
    yield "share of the difference between groupings recovered", found, ">", 0.75
