# %% [markdown]
# ---
# evidence-id: P058
# title: &question What does a Set make of members it has never seen?
# description: Tell a set with new members from an empty one and from none, and ignore new members beside known ones.
# evidence-group: Vocabulary
# evidence-readout:
# - label: "New members, learned about"
#   metric: &learned [checks, accuracy on sets of new members after hiding some in training, value]
#   format: percent
# - label: "New members, never met before"
#   metric: &never [checks, accuracy on sets of new members after hiding none, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record holds a set of up to three of 32 tags, an empty set, or no set at all, and the model says
#     which of the three it is. One model reads three known tags in ten as unknown while training, by `unknown=0.3`, and
#     so learns what a tag that it does not know means. For the other, every tag in training is known.
#   note: A member that is not known has one meaning for the model, whatever it is called.
#   comparison:
#     kind: Controlled comparison
#     metric: Accuracy on sets that hold only new members
#     definition: The share of sets of never seen tags that the model says to have members. They look like an empty set
#       to a model that has never met an unknown tag.
#     direction: Higher is better
#     domain: [0, 1]
#     conditions:
#     - {label: Three tags in ten read as unknown in training, path: *learned, format: percent}
#     - {label: Every tag known in training, path: *never, format: percent}
# ---
#
# ## Example
#
# ```yaml
# tags: [tag-07, tag-19]
# state: some
# ```
#
# ## Comparison
#
# Both models must do well on tags they know. Then all tags are new. Calling the new ones by other names must change no
# answer.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Set"]
# conditions = ["unseen-values", "missing-inputs", "value-states", "transformations"]
# ///

import numpy as np
import polars as pl
import relflow as rf

STATES = ("none", "empty", "some")


def records(count, rng, name="tag"):
    rows = []
    for state in rng.choice(STATES, count):
        tags = [f"{name}-{tag:02d}" for tag in rng.choice(32, rng.integers(1, 4), replace=False)]
        rows.append({"tags": {"none": None, "empty": [], "some": tags}[state], "state": state})
    return pl.DataFrame(rows, schema={"tags": pl.List(pl.String), "state": pl.String})


def evidence(seed=5801):
    rng = np.random.default_rng(seed)
    train, known, new = records(8192, rng), records(2048, rng), records(2048, rng, "new")
    some = new["state"] == "some"

    def trained(unknown):
        model = rf.Model(width=32, heads=4, tags=rf.Set(unknown=unknown), state=rf.Enum(*STATES, predict=True))
        model.fit(train, epochs=6, learning_rate=0.002, seed=seed)
        return lambda rows: model.predict(rows)["state"].struct

    def accuracy(said, rows):
        return (said(rows)["value"].cast(pl.String) == rows["state"]).mean()

    learned, never = trained(0.3), trained(0.0)
    yield "accuracy on tags it knows", min(accuracy(learned, known), accuracy(never, known)), ">", 0.95
    yield "accuracy on sets of new members after hiding some in training", accuracy(learned, new.filter(some)), ">", 0.9
    yield "accuracy on sets of new members after hiding none", accuracy(never, new.filter(some)), "<", 0.5
    renamed = new.with_columns(pl.col("tags").list.eval(pl.concat_str(pl.lit("other-"), pl.element())))
    change = (learned(renamed)["probability"] - learned(new)["probability"]).abs().max()
    yield "largest change from calling new members otherwise", change, "<", 1e-5
