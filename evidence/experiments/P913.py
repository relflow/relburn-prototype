# %% [markdown]
# ---
# evidence-id: P913
# title: &question Can a saved profile stand in for profiling?
# description: Fit one model as usual, and one that is handed a profile from a file, and compare what they read and say.
# evidence-group: Profile
# evidence-readout:
# - label: Reads without a profile
#   metric: &plain [checks, reads of the orders without a profile, value]
#   format: number
# - {label: Reads with one, metric: &handed [checks, reads of the orders with a saved profile, value], format: number}
# evidence-review:
#   question: *question
#   modeling: Before it trains, `fit` reads the data once to measure it. One model does so. Another is handed the
#     profile of the same orders, which was saved to a file and loaded again, and has the same seed.
#   note: Training itself takes one read, as it is a single pass here.
#   comparison:
#     kind: Controlled comparison
#     metric: Reads of the orders
#     definition: How often the orders were read from their first row, for profiling and for training.
#     direction: Lower is better
#     conditions:
#     - {label: Without a profile, path: *plain, format: number}
#     - {label: With a saved profile, path: *handed, format: number}
# ---
#
# ## Example
#
# ```yaml
# amount: 9.1
# kind: k3
# items: [{price: 21.5}, {price: 14.0}]
# late: false
# ```
#
# ## Comparison
#
# The two models must give the same answers to the last digit, and the file of a trained model must hold the profile
# that it was trained with.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Number", "Category", "Boolean"]
# conditions = ["representations", "fresh-records"]
# ///

import pathlib
import tempfile

import numpy as np
import polars as pl
import relflow as rf


class Order(rf.Model):
    amount = rf.Number
    kind = rf.Category
    items = rf.Branch(price=rf.Number, length=4)
    late = rf.Boolean(predict=True)


def orders(count, rng):
    items = [[{"price": price} for price in rng.lognormal(3, 0.5, rng.integers(5))] for _ in range(count)]
    kind = [f"k{which}" for which in rng.integers(8, size=count)]
    amount = rng.normal(10, 2, count)
    return pl.DataFrame({"amount": amount, "kind": kind, "items": items, "late": amount > 11})


def evidence(seed=91301):
    rng = np.random.default_rng(seed)
    rows, test = orders(4096, rng), orders(1024, rng)

    def fitted(**given):
        """A model, how often fitting it read the orders, and what it says of new ones."""
        reads = []
        model = Order(width=32, heads=2)
        model.fit(lambda: reads.append(None) or rows, epochs=1, learning_rate=0.002, seed=seed, **given)
        return model, len(reads), model.predict(test)["late"].struct["probability"]

    with tempfile.TemporaryDirectory() as folder:
        file = Order().profile(rows).save(pathlib.Path(folder) / "orders.profile")
        saved = rf.Profile.load(file)
        _, plain, said = fitted()
        model, handed, same = fitted(profile=saved)
        kept = rf.Profile.load(model.save(pathlib.Path(folder) / "model.rf"))
    yield "reads of the orders without a profile", plain, ">", 1.5
    yield "reads of the orders with a saved profile", handed, "<", 1.5
    yield "largest difference between their answers", (said - same).abs().max(), "<", 1e-9
    yield "largest score of the model's profile against the saved one", kept.drift(saved)["score"].max(), "<", 1e-9
