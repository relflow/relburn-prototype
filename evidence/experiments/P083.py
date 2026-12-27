# %% [markdown]
# ---
# evidence-id: P083
# title: &question Does it keep values together in lists of lists of lists?
# description: Predict the largest session total of accounts with days, sessions and transactions of any number.
# evidence-group: Structure
# evidence-readout:
# - {label: As in training, metric: &familiar [checks, error on accounts as in training, value], format: error}
# - {label: Longer lists, metric: &longer [checks, error on accounts with longer lists, value], format: error}
# evidence-review:
#   question: *question
#   modeling: Each account holds days, each day sessions, and each session the amounts of its transactions, all of
#     ragged lengths, and the model predicts the total of the largest session. Accounts come in pairs with the same
#     amounts and the same lengths at every level, but with the amounts dealt to other sessions. Amounts are larger in
#     some accounts than in others.
#   note: The accounts with longer lists have small amounts, so that their totals are none that training lacks. Where a
#     total is larger than any it has seen, the model answers too low.
#   comparison:
#     kind: Recorded conditions
#     metric: Error, as a share of the best without sessions
#     definition: The root of the mean squared error over that of answering both accounts of a pair with their mean,
#       which is the best that the amounts alone allow. Below one, the model uses which amounts belong together.
#     direction: Lower is better
#     conditions:
#     - {label: Accounts as in training, path: *familiar, format: number}
#     - {label: The same with holes, path: [checks, error on accounts with holes, value], format: number}
#     - {label: Longer lists than in training, path: *longer, format: number}
# ---
#
# ## Example
#
# ```yaml
# days:
# - sessions:
#   - {transactions: [{amount: 0.4}, {amount: 0.9}]}
#   - {transactions: [{amount: 0.2}]}
# - sessions:
#   - {transactions: [{amount: 0.7}, {amount: 0.1}, {amount: 0.3}]}
# largest: 1.3
# ```
#
# ## Comparison
#
# New accounts are drawn as in training. Then missing and empty days, sessions and transactions are put among them,
# which change no total. Last come accounts with more days, sessions and transactions than any in training.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "structure"
# types = []
# conditions = ["longer-collections", "new-combinations", "value-states", "varying-collections"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Transaction(rf.Branch):
    amount = rf.Number


class Session(rf.Branch):
    transactions = Transaction(length=8)


class Day(rf.Branch):
    sessions = Session(length=8)


class Account(rf.Model):
    days = Day(length=8)
    largest = rf.Number(predict=True)


def accounts(count, rng, longer=False):
    """Pairs of accounts with the same amounts and lengths, the second with its amounts dealt to other sessions."""
    rows = []
    for _ in range(count // 2):
        days = rng.integers(2, 4) if longer else rng.integers(1, 3)
        sizes = [rng.integers(1 + longer, 4 + longer, rng.integers(1, 3 + longer)) for _ in range(days)]
        amounts = rng.uniform(0.5, 1 if longer else 2) * rng.random(sum(day.sum() for day in sizes))
        for dealt in (amounts, rng.permutation(amounts)):
            rest = iter(dealt.tolist())
            totals = [[[next(rest) for _ in range(size)] for size in day] for day in sizes]
            sessions = [[{"transactions": [{"amount": one} for one in each]} for each in day] for day in totals]
            largest = max(sum(each) for day in totals for each in day)
            rows.append({"days": [{"sessions": day} for day in sessions], "largest": largest})
    return pl.DataFrame(rows)


def with_holes(rows):
    """The same accounts with missing and empty days, sessions and transactions, and no new amount."""
    changed = []
    for days in rows["days"].to_list():
        holed = [None, {"sessions": []}, {"sessions": None}]
        for day in days:
            sessions = [{"transactions": [None, *session["transactions"], None]} for session in day["sessions"]]
            holed.append({"sessions": [None, {"transactions": []}, {"transactions": None}, *sessions]})
        changed.append(holed)
    return rows.with_columns(days=pl.Series(changed, dtype=rows.schema["days"]))


def evidence(seed=8301):
    rng = np.random.default_rng(seed)
    model = Account(width=64, heads=2)
    model.fit(accounts(4096, rng), epochs=20, learning_rate=0.002, seed=seed)

    def error(rows, truth):
        said, largest = model.predict(rows)["largest"].struct["value"].to_numpy(), truth["largest"].to_numpy()
        alike = np.repeat(largest.reshape(-1, 2).mean(axis=1), 2)
        return np.sqrt(np.mean((said - largest) ** 2) / np.mean((alike - largest) ** 2))

    familiar, longer = accounts(1024, rng), accounts(1024, rng, longer=True)
    yield "error on accounts as in training", error(familiar, familiar), "<", 0.8
    yield "error on accounts with holes", error(with_holes(familiar), familiar), "<", 0.9
    yield "error on accounts with longer lists", error(longer, longer), "<", 0.8
