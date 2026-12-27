# %% [markdown]
# ---
# evidence-id: P022
# title: &question Can it find the winner of a list, and say what the winner carries?
# description: Predict the payload of the item with the highest score, then hand every payload to the next item.
# evidence-group: Relational
# evidence-readout:
# - {label: New contests, metric: &new [checks, variance explained on new contests, value], format: percent}
# - label: Payloads moved
#   metric: &moved [checks, variance explained once every payload moves on, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each contest is a list of three items, each a score and a payload drawn on their own, and the model
#     predicts the payload of the item with the highest score. The list reaches the root through one learned summary, so
#     which payload belongs to which score must survive summarizing.
#   note: Every contest has three items.
#   comparison:
#     kind: Controlled comparison
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the answers. One is exact, zero is no better than
#       answering with their mean, and below zero is worse than that.
#     direction: Higher is better for new contests, and lower once every payload moves on
#     domain: [-1, 1]
#     conditions:
#     - {label: New contests, path: *new, format: percent}
#     - {label: Every payload handed to the next item, path: *moved, format: percent}
# ---
#
# ## Example
#
# ```yaml
# items: [{score: -0.4, payload: 2.0}, {score: 1.7, payload: -3.0}, {score: 0.2, payload: 5.0}]
# answer: -3.0
# ```
#
# ## Comparison
#
# Handing each payload to the next item keeps every score and every payload but not the pairs. A model that joins the
# two answers with the payload that now belongs to the winner, which is the wrong one for the old answer.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "structure"
# types = []
# conditions = ["changed-associations"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Item(rf.Branch):
    score = rf.Number
    payload = rf.Number


class Contest(rf.Model):
    items = Item(length=3, heads=4, layers=2)
    answer = rf.Number(predict=True)


def contests(count, rng):
    score, payload = rng.uniform(-2, 2, 3 * count), rng.normal(size=3 * count)
    rows = pl.DataFrame({"contest": np.repeat(np.arange(count), 3), "score": score, "payload": payload})
    winner = pl.col("payload").get(pl.col("score").arg_max())
    return rows.group_by("contest", maintain_order=True).agg(items=pl.struct("score", "payload"), answer=winner)


def evidence(seed=23):
    rng = np.random.default_rng(seed)
    train, test = contests(4096, rng), contests(2048, rng)
    model = Contest(width=48, heads=4)
    model.fit(train, epochs=25, batch_size=128, learning_rate=0.003, seed=seed)

    def explained(rows):
        said = model.predict(rows)["answer"].struct["value"].to_numpy()
        return 1 - np.mean((said - rows["answer"].to_numpy()) ** 2) / rows["answer"].var()

    yield "variance explained on new contests", explained(test), ">", 0.88
    item = pl.element().struct
    moved = pl.struct(score=item["score"], payload=item["payload"].gather([2, 0, 1]))
    yield (
        "variance explained once every payload moves on",
        explained(test.with_columns(pl.col("items").list.eval(moved))),
        "<",
        0.2,
    )
