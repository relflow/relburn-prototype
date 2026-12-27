# %% [markdown]
# ---
# evidence-id: P076
# title: &question Can it spot an ordinary value in the wrong place?
# description: Rank records by how far their answer is from the predicted one, where wrong answers look normal by
#   themselves.
# evidence-group: Anomaly
# evidence-readout:
# - label: By distance from the prediction
#   metric: &context [checks, ranking by distance from the prediction, value]
#   format: auc
# - {label: By the value alone, metric: &alone [checks, ranking by the value alone, value], format: auc}
# evidence-review:
#   question: *question
#   modeling: Each record holds one of four groups, a number, and an answer that follows its group's own line, closely
#     in two quiet groups and loosely in two noisy ones. The model learns to predict the answer. Then every new record
#     is looked at twice, with its own answer and with that of another record, which is an ordinary value in the wrong
#     place.
#   note: How far off counts as odd is set for each group by itself, at the distance that one normal record in twenty
#     passes.
#   comparison:
#     kind: Controlled comparison
#     metric: Ranking of wrong answers above right ones
#     definition: How often a wrong answer is ranked as odder than a right one, ties counting half. One half is chance.
#     direction: Higher is better by the prediction, and chance by the value alone
#     domain: [0, 1]
#     conditions:
#     - {label: By the distance from the prediction, path: *context, format: auc}
#     - {label: By how unusual the value is by itself, path: *alone, format: auc}
# ---
#
# ## Example
#
# ```yaml
# group: birch
# x: 1.2
# answer: -0.5
# ```
#
# ## Comparison
#
# Swapping answers between records keeps every answer as common as it was, so whoever looks at them alone finds nothing.
# Normal records must not raise too many alarms, in the noisy groups no more than in the quiet ones.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = []
# conditions = ["changed-associations", "noise"]
# ///

import numpy as np
import polars as pl
import relflow as rf

GROUPS = ("amber", "birch", "cove", "dune")
SLOPES, STARTS, NOISE = (
    np.array([0.7, -0.8, 1.2, -1.3]),
    np.array([-0.5, 0.5, -0.3, 0.3]),
    np.array([0.1, 0.1, 0.4, 0.4]),
)


class Line(rf.Model):
    group = rf.Enum(*GROUPS)
    x = rf.Number
    answer = rf.Number(predict=True)


def records(count, rng):
    group, x = rng.integers(4, size=count), rng.uniform(-2, 2, count)
    answer = SLOPES[group] * x + STARTS[group] + NOISE[group] * rng.normal(size=count)
    return pl.DataFrame({"group": np.array(GROUPS)[group], "x": x, "answer": answer})


def evidence(seed=7601):
    rng = np.random.default_rng(seed)
    train, held, test = records(8192, rng), records(4096, rng), records(4096, rng)
    model = Line(width=64, heads=2)
    model.fit(train, epochs=10, learning_rate=0.002, seed=seed)

    def off(rows, answers=None):
        """How far answers are from the predicted ones, the records' own if none are given."""
        said = model.predict(rows)["answer"].struct["value"]
        return (said - (rows["answer"] if answers is None else answers)).abs()

    edge = held.with_columns(off=off(held)).group_by("group").agg(pl.col("off").quantile(0.95))
    scale = test.join(edge, on="group", how="left", maintain_order="left")["off"]
    other = test["answer"].shuffle(seed)
    right, wrong = (off(test) / scale).to_numpy(), (off(test, other) / scale).to_numpy()

    def ranking(odd, normal):
        return np.mean(odd[:, None] > normal) + np.mean(odd[:, None] == normal) / 2

    yield "ranking by distance from the prediction", ranking(wrong, right), ">", 0.85
    middle = train["answer"].mean()
    alone = ranking((other - middle).abs().to_numpy(), (test["answer"] - middle).abs().to_numpy())
    yield "ranking by the value alone", alone, "<", 0.51
    flagged = test.with_columns(flagged=right > 1).group_by("group").agg(pl.col("flagged").mean())["flagged"]
    yield "largest share of normal records flagged in a group", flagged.max(), "<", 0.1
