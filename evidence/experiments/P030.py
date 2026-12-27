# %% [markdown]
# ---
# evidence-id: P030
# title: &question Does each subtotal stay with its own item?
# description: Predict the product of quantity and price for every item of an order, each in its own place.
# evidence-group: Relational
# evidence-readout:
# - {label: New orders, metric: &new [checks, variance explained on new orders, value], format: percent}
# - label: Answers of another item
#   metric: &other [checks, variance explained of the next item's subtotal, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record is an order of zero to five items, each with a quantity and a unit price, and the model
#     predicts the subtotal of every item, which is their product. The target sits in the list, so there is an answer
#     for each item.
#   note: Orders hold at most five items.
#   comparison:
#     kind: Controlled comparison
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the subtotals. One is exact, zero is no better
#       than answering with their mean, and below zero is worse than that.
#     direction: Higher is better for an item's own subtotal, and lower for the next item's
#     domain: [-1, 1]
#     conditions:
#     - {label: Each item's own subtotal, path: *new, format: percent}
#     - {label: The next item's subtotal, path: *other, format: percent}
# ---
#
# ## Example
#
# ```yaml
# items:
# - {quantity: 2.0, price: 0.5, subtotal: 1.0}
# - {quantity: 0.5, price: -1.2, subtotal: -0.6}
# ```
#
# ## Comparison
#
# The same answers are scored twice, against each item's own subtotal and against that of the next item in its order. An
# order without items must get no answers, and any other exactly one for each item.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "structure"
# types = []
# conditions = ["changed-associations", "varying-collections"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Item(rf.Branch):
    quantity = rf.Number
    price = rf.Number
    subtotal = rf.Number(predict=True)


class Order(rf.Model):
    items = Item(length=5, layers=2)


def orders(count, rng):
    rows = []
    for size in rng.integers(6, size=count):
        quantity, price = rng.uniform(0.25, 2, size), rng.uniform(-1.5, 1.5, size)
        rows.append([{"quantity": q, "price": p, "subtotal": q * p} for q, p in zip(quantity, price, strict=True)])
    return pl.DataFrame({"items": rows})


def evidence(seed=31):
    rng = np.random.default_rng(seed)
    train, test = orders(4096, rng), orders(2048, rng)
    model = Order(width=64, heads=2)
    model.fit(train, epochs=25, batch_size=128, learning_rate=0.001, seed=seed)

    answers = model.predict(test)["items"]
    unlike = (answers.list.len() != test["items"].list.len()).sum()
    yield "orders without exactly one answer for each item", unlike, "<", 1

    several = test["items"].list.len() > 1
    said = answers.filter(several).explode().struct["subtotal"].struct["value"].to_numpy()
    own = test["items"].filter(several).explode().struct["subtotal"].to_numpy()
    following = pl.element().struct["subtotal"]
    following = test["items"].filter(several).list.eval(pl.concat([following.slice(1), following.head(1)]))
    yield "variance explained on new orders", 1 - np.mean((said - own) ** 2) / own.var(), ">", 0.94
    other = following.explode().to_numpy()
    yield "variance explained of the next item's subtotal", 1 - np.mean((said - other) ** 2) / own.var(), "<", 0.2
