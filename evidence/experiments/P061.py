# %% [markdown]
# ---
# evidence-id: P061
# title: &question How sure should it be about somebody new?
# description: Give chances for people it knows and for new ones, whose habit it can only average over.
# evidence-group: Vocabulary
# evidence-readout:
# - {label: New people, metric: &new [checks, error for new people, value], format: error}
# - {label: Known people, metric: &known [checks, error for known people, value], format: error}
# evidence-review:
#   question: *question
#   modeling: Each record holds a number and one of 2,048 people, and the model predicts a yes, whose chance rises with
#     the number and is much higher for some people than for others. Of somebody new it cannot know which kind they are,
#     so the best chance is the average of the two kinds. A fifth of the people read as unknown while training, by
#     `unknown=0.2`.
#   note: Each person has about sixteen records, and half the people are of either kind.
#   comparison:
#     kind: Recorded conditions
#     metric: Error of the chances
#     definition: The root of the mean squared distance between the predicted chance of a yes and the best one.
#     direction: Lower is better
#     conditions:
#     - {label: People it knows, path: *known, format: number}
#     - {label: New people, path: *new, format: number}
#     - {label: Saying a half to all, path: [checks, error of saying a half, value], format: number}
# ---
#
# ## Example
#
# ```yaml
# x: 1.4
# person: id-0815
# answer: yes
# ```
#
# ## Comparison
#
# For people the model knows, its chances are held against the true ones, and for new people against the average over
# both kinds. Another name for somebody new must change nothing.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Category"]
# conditions = ["unseen-identities", "unseen-values", "noise"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Person(rf.Model):
    x = rf.Number
    person = rf.Category(unknown=0.2)
    answer = rf.Category(predict=True)


def chance(x, habit):
    return 1 / (1 + np.exp(-(2 * x + habit)))


def evidence(seed=7611):
    rng = np.random.default_rng(seed)
    habits = rng.choice([-2.5, 2.5], 2048)

    def records(count, name="id"):
        """Records, and the best chance to give each."""
        x, person = rng.uniform(-3, 3, count), rng.integers(len(habits), size=count)
        true = chance(x, habits[person])
        yes = np.where(rng.random(count) < true, "yes", "no")
        rows = pl.DataFrame({"x": x, "person": [f"{name}-{which}" for which in person], "answer": yes})
        return rows, true if name == "id" else (chance(x, -2.5) + chance(x, 2.5)) / 2

    model = Person(width=32, heads=4)
    model.fit(records(32768)[0], epochs=6, batch_size=128, learning_rate=0.002, seed=seed)

    def said(rows):
        answer = model.predict(rows)["answer"].struct
        sure = answer["probability"].to_numpy()
        return np.where(answer["value"] == "yes", sure, 1 - sure)

    known, new = records(4096), records(4096, "new")
    yield "error for known people", np.sqrt(np.mean((said(known[0]) - known[1]) ** 2)), "<", 0.2
    yield "error for new people", np.sqrt(np.mean((said(new[0]) - new[1]) ** 2)), "<", 0.1
    yield "error of saying a half", np.sqrt(np.mean((0.5 - new[1]) ** 2)), ">", 0.2
    renamed = new[0].with_columns(person=pl.lit("somebody else"))
    yield "largest change from another name for somebody new", np.abs(said(renamed) - said(new[0])).max(), "<", 1e-5
