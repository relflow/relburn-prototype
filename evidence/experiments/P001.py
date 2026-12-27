# %% [markdown]
# ---
# evidence-id: P001
# title: &question Can it add a list of numbers, also a longer one than any in training?
# description: Predict the total of a bag of amounts, for bags as long as those in training and for longer ones.
# evidence-group: Aggregation
# evidence-readout:
# - {label: New bags, metric: &new [checks, variance explained on new bags, value], format: percent}
# - {label: Longer bags, metric: &longer [checks, variance explained on bags of seven to ten, value], format: percent}
# evidence-review:
#   question: *question
#   modeling: Each record is a bag of one to six amounts between -1 and 1, held as a branch, and the model predicts
#     their total. Lengths and amounts both vary, so knowing a typical length cannot solve it, and negative amounts rule
#     out counting. No field says how many amounts there are.
#   note: The longest bags tried hold ten amounts.
#   comparison:
#     kind: Recorded conditions
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the totals. One is exact, and zero is no better
#       than answering with their mean.
#     direction: Higher is better
#     domain: [0, 1]
#     conditions:
#     - {label: Before training, path: [checks, variance explained before training, value], format: percent}
#     - {label: New bags of one to six, path: *new, format: percent}
#     - {label: Bags of seven to ten, path: *longer, format: percent}
# ---
#
# ## Example
#
# ```yaml
# items: [{amount: 0.5}, {amount: -0.2}, {amount: 0.9}]
# total: 1.2
# ```
#
# ## Comparison
#
# The model trains on bags of one to six. It then answers for new ones, and for bags of seven to ten, which it has never
# seen. Bags read backwards must keep their answers, and bags held twice must double them: a model that guesses a
# plausible total does neither.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "computation"
# types = ["Number"]
# conditions = ["longer-collections", "extrapolation", "transformations", "varying-collections"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Item(rf.Branch):
    amount = rf.Number


class Bag(rf.Model):
    items = Item(length=12, layers=2)
    total = rf.Number(predict=True)


def bags(count, rng, shortest=1, longest=6):
    bag = np.repeat(np.arange(count), rng.integers(shortest, longest + 1, count))
    rows = pl.DataFrame({"bag": bag, "amount": rng.uniform(-1, 1, len(bag))})
    return rows.group_by("bag", maintain_order=True).agg(items=pl.struct("amount"), total=pl.col("amount").sum())


def evidence(seed=3609):
    rng = np.random.default_rng(seed)
    train, test, longer = bags(1536, rng), bags(768, rng), bags(768, rng, 7, 10)
    model = Bag(width=32, heads=4, layers=2)

    def said(rows):
        return model.predict(rows)["total"].struct["value"].to_numpy()

    def explained(rows):
        return 1 - np.mean((said(rows) - rows["total"].to_numpy()) ** 2) / rows["total"].var()

    model.fit(train, steps=0, seed=seed)
    yield "variance explained before training", explained(test), "<", 0.5
    model.fit(train, epochs=46, learning_rate=0.001, seed=seed)
    yield "variance explained on new bags", explained(test), ">", 0.9
    yield "variance explained on bags of seven to ten", explained(longer), ">", 0.9

    backwards, twice = pl.col("items").list.reverse(), pl.concat_list("items", "items")
    moved = np.abs(said(test.with_columns(backwards)) - said(test)).mean() / test["total"].std()
    yield "movement of bags read backwards (standard deviations)", moved, "<", 0.05
    apart = np.abs(said(test.with_columns(twice)) - 2 * said(test)).mean() / test["total"].std()
    yield "distance of bags held twice from double (standard deviations)", apart, "<", 0.2
