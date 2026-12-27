# %% [markdown]
# ---
# evidence-id: P129
# title: &question Can it fill in a run of hidden readings, each in its own row?
# description: Reconstruct two neighboring samples of a series at once from the reference that stands in each row.
# evidence-group: Masking
# evidence-readout:
# - label: References in place
#   metric: &intact [checks, variance explained with the references in place, value]
#   format: percent
# - label: References one row on
#   metric: &moved [checks, variance explained with the references one row on, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record holds a series of five to eight samples, and each sample a reference and two readings that
#     follow from it. While training, runs of two samples lose both readings, by `reconstruct(rate=0.35, span=2)` on the
#     branch, and keep the reference. When predicting, a flag asks for two samples next to each other.
#   note: relflow decodes such a series without reducing it. Here each sample reads the whole series through attention.
#   comparison:
#     kind: Controlled comparison
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of the readings asked for. Zero is no better than
#       their mean, and below zero is worse than that.
#     direction: Higher is better with the references in place
#     domain: [-1, 1]
#     conditions:
#     - {label: Each reference in its own row, path: *intact, format: percent}
#     - {label: Each reference one row on, path: *moved, format: percent}
# ---
#
# ## Example
#
# ```yaml
# series:
# - {reference: 0.4, reading: 0.9, inverse: -0.6, asked: false}
# - {reference: -0.7, reading: -1.3, inverse: 0.5, asked: true}
# - {reference: 0.1, reading: 0.3, inverse: -0.3, asked: true}
# ```
#
# ## Comparison
#
# With every reference moved one row on, the readings must come out wrong, which shows that each is read from its own
# row. What stands in the cells asked for must change nothing.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "training"
# types = ["Number"]
# conditions = ["hidden-values", "changed-associations", "objectives"]
# ///

import numpy as np
import polars as pl
import relflow as rf

READINGS = ("reading", "inverse")


class Sample(rf.Branch):
    reference = rf.Number
    reading = rf.Number
    inverse = rf.Number


class Series(rf.Model):
    series = Sample(
        length=8,
        task=(
            rf.reconstruct(rate=0.35, span=2, ignore="reference"),
            rf.reconstruct(query="asked", ignore="reference"),
        ),
    )


def records(count, rng, asked=False):
    rows = []
    for length in rng.integers(5, 9, count):
        references, first = rng.uniform(-1, 1, length), rng.integers(length - 1)
        rows.append(
            [
                {
                    "reference": x,
                    "reading": 2 * x + 0.1,
                    "inverse": -x - 0.2,
                    "asked": asked and at in (first, first + 1),
                }
                for at, x in enumerate(references)
            ]
        )
    return pl.DataFrame({"series": rows})


def evidence(seed=12401):
    rng = np.random.default_rng(seed)
    train, test = records(2048, rng), records(512, rng, asked=True)
    model = Series(width=32, heads=2)
    model.fit(train, epochs=20, batch_size=32, learning_rate=0.002, seed=seed)

    asked = test["series"].explode().struct["asked"]
    truth = np.stack([test["series"].explode().struct[name].filter(asked).to_numpy() for name in READINGS])

    def said(**changes):
        rows = test.with_columns(pl.col("series").list.eval(pl.element().struct.with_fields(**changes)))
        answers = model.predict(rows)["series"].explode().struct
        return np.stack([answers[name].struct["value"].filter(asked).to_numpy() for name in READINGS])

    def explained(values):
        """That of the reading which is explained the least."""
        return (1 - ((values - truth) ** 2).mean(axis=1) / truth.var(axis=1)).min()

    plain = said()
    yield "variance explained with the references in place", explained(plain), ">", 0.94
    yield (
        "variance explained with the references one row on",
        explained(said(reference=pl.field("reference").shift(1).fill_null(0))),
        "<",
        0.2,
    )
    wild = {name: pl.when(pl.field("asked")).then(999.0).otherwise(pl.field(name)) for name in READINGS}
    yield "largest change from wild values in the cells asked for", np.abs(said(**wild) - plain).max(), "<", 1e-5
