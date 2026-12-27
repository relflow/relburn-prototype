# %% [markdown]
# ---
# evidence-id: P132
# title: &question Can it learn to fill in any field when each batch teaches just two?
# description: Reconstruct six meters that follow one signal, from batches that hide and teach two of them at a time.
# evidence-group: Masking
# evidence-readout:
# - label: Every meter by its own record
#   metric: &own [checks, least variance explained of a meter, value]
#   format: percent
# - label: From another record
#   metric: &other [checks, most variance explained from another record, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Six meters read one signal, each with a gain and an offset of its own, beside a reference reading of it.
#     By `reconstruct(fields=2)` every training batch takes two meters away from the model and asks for them. When
#     predicting, a flag for each meter asks for it.
#   note: Which two are taken is drawn anew for every batch.
#   comparison:
#     kind: Controlled comparison
#     metric: Share of the variance explained
#     definition: One less the mean squared error over the variance of a meter. Zero is no better than its mean.
#     direction: Higher is better for a meter's own record
#     domain: [-1, 1]
#     conditions:
#     - {label: "The worst meter, from its own record", path: *own, format: percent}
#     - {label: "The best meter, from another record", path: *other, format: percent}
# ---
#
# ## Example
#
# ```yaml
# reference: 0.4
# north: 0.8
# south: -0.15
# east: 0.7
# west: -0.25
# upper: 1.6
# lower: 0.95
# ask_north: true
# ```
#
# ## Comparison
#
# Each meter is asked for by itself, with the other five and the reference to go by. Then all that is visible comes from
# another record, and every answer must be wrong.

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

GAINS = {"north": 2.0, "south": -1.0, "east": 0.5, "west": -2.5, "upper": 1.5, "lower": -0.75}


def records(count, rng):
    signal = rng.uniform(-1, 1, count)
    meters = {name: gain * signal + at / 4 for at, (name, gain) in enumerate(GAINS.items())}
    return pl.DataFrame({"reference": signal, **meters, **{f"ask_{name}": False for name in GAINS}})


def evidence(seed=13101):
    rng = np.random.default_rng(seed)
    train, test = records(4096, rng), records(512, rng)
    meters = {name: rf.Number(task=rf.reconstruct(query=f"ask_{name}", ablate=True)) for name in GAINS}
    drawn = rf.reconstruct(fields=2, ignore="reference", ablate=True)
    model = rf.Model(width=32, heads=2, reference=rf.Number, **meters, task=drawn)
    model.fit(train, epochs=20, batch_size=32, learning_rate=0.002, seed=seed)

    def explained(name, rows=test):
        said = model.predict(rows.with_columns(pl.lit(True).alias(f"ask_{name}")))[name].struct["value"].to_numpy()
        return 1 - np.mean((said - test[name].to_numpy()) ** 2) / test[name].var()

    yield "least variance explained of a meter", min(map(explained, GAINS)), ">", 0.9
    other = test.sample(fraction=1, shuffle=True, seed=seed)
    yield "most variance explained from another record", max(explained(name, other) for name in GAINS), "<", 0.2
