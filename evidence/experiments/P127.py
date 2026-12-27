# %% [markdown]
# ---
# evidence-id: P127
# title: &question Does a withheld record keep its place in the list?
# description: Tell how far apart two visible events are when everything between them is withheld.
# evidence-group: Masking
# evidence-readout:
# - {label: Withheld in place, metric: &placed [checks, accuracy with events withheld in place, value], format: percent}
# - {label: Taken out, metric: &out [checks, accuracy with events taken out, value], format: percent}
# evidence-review:
#   question: *question
#   modeling: Each record is a list of six to ten events, of which all but two are null, by a preprocessor that
#     withholds them. The two that are left are an unmarked one and then a marked one, and the model predicts whether
#     two events lie between them, or none.
#   note: The model learns nothing about the withheld events but where they stood.
#   comparison:
#     kind: Controlled comparison
#     metric: Accuracy
#     definition: The share of new records answered right. Half the records have two events between, so guessing gets a
#       half.
#     direction: Higher is better in place, and no better than a guess once they are taken out
#     domain: [0, 1]
#     conditions:
#     - {label: Withheld in place, path: *placed, format: percent}
#     - {label: Taken out of the list, path: *out, format: percent}
# ---
#
# ## Example
#
# ```yaml
# events:
# - {marker: true, withheld: true}
# - {marker: false, withheld: false}
# - {marker: false, withheld: true}
# - {marker: true, withheld: true}
# - {marker: true, withheld: false}
# apart: true
# ```
#
# ## Comparison
#
# With the withheld events taken out, all records look the same. Turning round what a withheld event holds must change
# nothing, since the model never sees it.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "structure"
# types = ["Boolean"]
# conditions = ["hidden-values", "missing-inputs"]
# ///

import numpy as np
import polars as pl
import relflow as rf

WITHHELD = pl.element().struct["withheld"]


class Spacing(rf.Model):
    events = rf.Branch(length=10, marker=rf.Boolean)
    apart = rf.Boolean(predict=True)

    @rf.preprocess
    def withhold(table: pl.DataFrame) -> pl.DataFrame:
        """A withheld event becomes a null record, which keeps its place."""
        return table.with_columns(pl.col("events").list.eval(pl.when(~WITHHELD).then(pl.element())))


def records(count, rng):
    rows = []
    for apart in rng.integers(2, size=count) == 1:
        length = rng.integers(6, 11)
        first = rng.integers(length - 3)
        second = first + (3 if apart else 1)
        markers = rng.integers(2, size=length) == 1
        markers[[first, second]] = False, True
        events = [{"marker": bool(marker), "withheld": at not in (first, second)} for at, marker in enumerate(markers)]
        rows.append({"events": events, "apart": bool(apart)})
    return pl.DataFrame(rows)


def evidence(seed=12601):
    rng = np.random.default_rng(seed)
    train, test = records(4096, rng), records(1024, rng)
    model = Spacing(width=32, heads=2)
    model.fit(train, epochs=10, batch_size=32, learning_rate=0.002, seed=seed)

    def chance(events=None):
        rows = test if events is None else test.with_columns(events=events)
        return model.predict(rows)["apart"].struct["probability"].to_numpy()

    def accuracy(values):
        return np.mean((values > 0.5) == test["apart"].to_numpy())

    yield "accuracy with events withheld in place", accuracy(chance()), ">", 0.95
    out = chance(pl.col("events").list.eval(pl.element().filter(~WITHHELD)))
    yield "accuracy with events taken out", accuracy(out), "<", 0.6
    turned = pl.element().struct.with_fields(marker=pl.field("marker") ^ pl.field("withheld"))
    change = np.abs(chance(pl.col("events").list.eval(turned)) - chance()).max()
    yield "largest change from turning withheld markers round", change, "<", 1e-6
