# %% [markdown]
# ---
# evidence-id: P114
# title: &question Does an ordered input make sense of a rank it has never read?
# description: Read ranks between those of training, as an Ordinal, as a Number and as a Category.
# evidence-group: Representation
# evidence-readout:
# - label: "Ranks in between, as an Ordinal"
#   metric: &ordinal [checks, error of an Ordinal on ranks in between, value]
#   format: error
# - label: "Ranks in between, as a Category"
#   metric: &category [checks, error of a Category on ranks in between, value]
#   format: error
# evidence-review:
#   question: *question
#   modeling: Each record holds a level, one of nine declared labels in order, and the answer rises evenly from one to
#     the next, with a little noise. Training shows every other level. One model reads the level as an Ordinal, one its
#     rank as a Number, and one the label as a Category, to which a new one says nothing.
#   note: The four levels that are held back all lie between two that are seen.
#   comparison:
#     kind: Controlled comparison
#     metric: Error, in standard deviations of the answers
#     definition: The root of the mean squared error on the levels held back over the standard deviation of the answers.
#     direction: Lower is better
#     conditions:
#     - {label: As an Ordinal, path: *ordinal, format: number}
#     - {label: Its rank as a Number, path: [checks, error of a Number on ranks in between, value], format: number}
#     - {label: As a Category, path: *category, format: number}
# ---
#
# ## Example
#
# ```yaml
# level: silver
# rank: 1
# answer: -4.4
# ```
#
# ## Comparison
#
# All three models learn the levels they see. An ordered input should place a new one between its neighbors, as a Number
# does.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Ordinal", "Number", "Category"]
# conditions = ["unseen-values", "representations"]
# ///

import numpy as np
import polars as pl
import relflow as rf

LEVELS = ("bronze", "silver", "gold", "platinum", "diamond", "opal", "sapphire", "ruby", "emerald")


def records(count, rng, ranks):
    rank = rng.choice(ranks, count)
    answer = 1.5 * (rank - 4) + rng.normal(0, 0.1, count)
    return pl.DataFrame({"level": [LEVELS[which] for which in rank], "rank": rank, "answer": answer})


def evidence(seed=11401):
    rng = np.random.default_rng(seed)
    seen, between = [0, 2, 4, 6, 8], [1, 3, 5, 7]
    train = records(8192, rng, seen)

    def errors(**field):
        """The error on the ranks that were seen, and on those in between."""
        model = rf.Model(width=64, heads=2, **field, answer=rf.Number(predict=True))
        model.fit(train, epochs=10, learning_rate=0.002, seed=seed)
        for ranks in (seen, between):
            test = records(1024, rng, ranks)
            said = model.predict(test)["answer"].struct["value"].to_numpy()
            yield np.sqrt(np.mean((said - test["answer"].to_numpy()) ** 2)) / train["answer"].std()

    known, new = {}, {}
    for name, field in (
        ("an Ordinal", {"level": rf.Ordinal(values=LEVELS)}),
        ("a Number", {"rank": rf.Number}),
        ("a Category", {"level": rf.Category}),
    ):
        known[name], new[name] = errors(**field)
    yield "largest error on ranks it has seen", max(known.values()), "<", 0.1
    yield "error of an Ordinal on ranks in between", new["an Ordinal"], "<", 0.25
    yield "error of a Number on ranks in between", new["a Number"], "<", 0.25
    yield "error of a Category on ranks in between", new["a Category"], ">", 0.6
