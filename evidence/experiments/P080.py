# %% [markdown]
# ---
# evidence-id: P080
# title: &question Do customers who shop alike end up close together, without anybody saying who is alike?
# description: Learn from transactions alone, and look whether a new customer's nearest neighbors share its hidden
#   style.
# evidence-group: Representation
# evidence-readout:
# - label: Neighbors of one style
#   metric: &after [checks, share of the ten nearest with the same style, value]
#   format: percent
# - {label: Before training, metric: &before [checks, the same share before training, value], format: percent}
# evidence-review:
#   question: *question
#   modeling: Each customer has four to eight transactions, each with one of 240 merchants, an amount and the days since
#     the last one. All three lean towards one of four hidden styles, which the model never sees. It only learns to fill
#     in transactions that are hidden from it, and writes a vector for each customer.
#   note: Chance is one in four. The histories are pooled by a plain mean, so their order cannot matter.
#   comparison:
#     kind: Controlled comparison
#     metric: Share of the ten nearest customers with the same style
#     definition: For each new customer, how many of the ten training customers with the closest vectors have its style.
#     direction: Higher is better, but for transactions dealt out to other customers
#     domain: [0, 1]
#     conditions:
#     - {label: Before training, path: *before, format: percent}
#     - {label: After training, path: *after, format: percent}
#     - {label: Histories of twelve, path: [checks, the same share for histories of twelve, value], format: percent}
#     - label: Transactions dealt out
#       path: [checks, the same share once transactions are dealt out, value]
#       format: percent
# ---
#
# ## Example
#
# ```yaml
# transactions:
# - {merchant: shop 12, amount: 32.5, days: 4.0}
# - {merchant: shop 40, amount: 71.0, days: 6.5}
# - {merchant: shop 7, amount: 12.0, days: 3.1}
# - {merchant: shop 24, amount: 45.0, days: 0.1}
# ```
#
# ## Comparison
#
# Customers who share a merchant, or whose numbers are alike, are close together before any training. But a style has 60
# merchants, and most pairs of customers of one style share none, so training has to find out which merchants go
# together. It must also hold for histories of twelve, longer than any in training. Dealing the transactions out to
# other customers keeps every transaction and leaves no customer a style, so no more than chance may be left.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = []
# conditions = [
#   "longer-collections", "changed-associations", "varying-collections", "objectives", "representations",
# ]
# ///

import numpy as np
import polars as pl
import relflow as rf

MERCHANTS = [f"shop {number}" for number in range(240)]  # every fourth is of one style
HIDDEN = rf.reconstruct(rate=0.35)


class Transaction(rf.Branch):
    merchant = rf.Category(task=HIDDEN)
    amount = rf.Number(task=HIDDEN)
    days = rf.Number(task=HIDDEN)


class Customer(rf.Model):
    transactions = Transaction(length=16, layers=0, reducer="mean")


def customers(count, rng, shortest=4, longest=8):
    """Customers, and the hidden style of each."""
    style = rng.integers(4, size=count)
    owner = np.repeat(np.arange(count), rng.integers(shortest, longest + 1, count))
    own, many = style[owner], len(owner)
    leaning = np.where(rng.random(many) < 0.3, rng.integers(4, size=many), own)
    rows = pl.DataFrame(
        {
            "owner": owner,
            "merchant": np.array(MERCHANTS)[4 * rng.integers(60, size=many) + leaning],
            "amount": 60 + 20 * np.array([-1, -1, 1, 1])[own] + rng.normal(0, 50, many),
            "days": np.maximum(0.1, 7 + 3 * np.array([-1, 1, -1, 1])[own] + rng.normal(0, 7, many)),
        }
    )
    return rows.group_by("owner", maintain_order=True).agg(transactions=pl.struct("merchant", "amount", "days")), style


def evidence(seed=8001):
    rng = np.random.default_rng(seed)
    (known, styles), (new, style), (longer, own) = (
        customers(4096, rng),
        customers(2048, rng, 8),
        customers(2048, rng, 12, 12),
    )
    model = Customer(width=64, heads=2, embed=True)

    def alike(asked, style):
        here, there = (model.predict(rows)["embedding"].to_numpy() for rows in (asked, known))
        nearest = np.argsort(-here @ there.T, axis=1)[:, :10]
        return np.mean(styles[nearest] == style[:, None])

    model.fit(known, steps=0, seed=seed)
    yield "the same share before training", alike(new, style), "<", 0.75
    model.fit(known, epochs=15, learning_rate=0.002, seed=seed)
    yield "share of the ten nearest with the same style", alike(new, style), ">", 0.85
    yield "the same share for histories of twelve", alike(longer, own), ">", 0.85

    each = new.explode("transactions").with_columns(
        pl.col("transactions").shuffle(seed), at=pl.int_range(pl.len()) // 8
    )
    dealt = each.group_by("at", maintain_order=True).agg("transactions")
    yield "the same share once transactions are dealt out", alike(dealt, style), "<", 0.35
