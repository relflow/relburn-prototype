# %% [markdown]
# ---
# evidence-id: P112
# title: &question Can a Group stand for very many labels with a small part of their parameters?
# description: Predict the plan of 5,000 members through eight learned groups, against a model that is told the true
#   ones.
# evidence-group: Representation
# evidence-readout:
# - {label: Accuracy through a Group, metric: &group [checks, accuracy through a Group, value], format: percent}
# - label: "Its parameters, against a Category's"
#   metric: [checks, parameters of a Group as a share of those of a Category, value]
#   format: percent
# evidence-review:
#   question: *question
#   modeling: Each record holds one of 5,000 members and the plan it chose, which nine times in ten is that of its
#     hidden group, of which there are four. As a Category every member takes a vector as wide as the model. A Group
#     takes one number for each of its eight groups, and has to find out from ten records a member who belongs where.
#     Another model is told the true groups.
#   note: A Group is there to save parameters, and not to do better. A Category learns the same sooner, and no worse.
#     How near a Group comes to the true groups varies with the seed.
#   comparison:
#     kind: Baseline reference
#     metric: Accuracy
#     definition: The share of new records whose plan is named right. One in ten plans is drawn at random, so nobody can
#       always be right.
#     direction: Higher is better, up to that of a model told the true groups
#     domain: [0, 1]
#     conditions:
#     - {label: Told the true groups, path: [checks, accuracy of a model told the true groups, value], format: percent}
#     - {label: Through a Group, path: *group, format: percent}
#     - label: "Through a Group, new members"
#       path: [checks, accuracy on members it has never seen, value]
#       format: percent
# ---
#
# ## Example
#
# ```yaml
# member: 3107
# group: two
# plan: basic
# ```
#
# ## Comparison
#
# The parameters counted are those that the members take, over what the model that is told their groups has. Of a member
# that never came in training nothing is known, so its plan can only be guessed.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Group", "Category"]
# conditions = ["limited-information", "representations", "fresh-records", "noise"]
# ///

import numpy as np
import polars as pl
import relflow as rf

GROUPS, PLANS = np.array(["one", "two", "three", "four"]), np.array(["basic", "family", "student", "premium"])


def evidence(seed=11201):
    rng = np.random.default_rng(seed)
    hidden = rng.permutation(np.arange(5000) % 4)

    def records(member):
        group = hidden[member]
        plan = np.where(rng.random(len(member)) < 0.1, rng.integers(4, size=len(member)), group)
        return pl.DataFrame({"member": member, "group": GROUPS[group], "plan": PLANS[plan]})

    train, test = records(rng.permutation(np.repeat(np.arange(5000), 10))), records(rng.integers(5000, size=10_000))

    def trained(steps=None, **field):
        """A model, and how many parameters it has."""
        model = rf.Model(width=64, heads=2, **field, plan=rf.Category(predict=True))
        model.fit(train, epochs=40, steps=steps, batch_size=512, learning_rate=0.01, seed=seed)
        return model, sum(weight.size for weight in model.weights().values())

    def accuracy(model, rows=test):
        return (model.predict(rows)["plan"].struct["value"] == rows["plan"]).mean()

    (told, usual), (group, few) = trained(steps=200, group=rf.Category), trained(member=rf.Group(8))
    _, many = trained(steps=0, member=rf.Category)
    yield "accuracy through a Group", accuracy(group), ">", 0.75
    yield "accuracy of a model told the true groups", accuracy(told), ">", 0.9
    strangers = test.with_columns(pl.col("member") + 5000)
    yield "accuracy on members it has never seen", accuracy(group, strangers), "<", 0.35
    share = (few - usual) / (many - usual)
    yield "parameters of a Group as a share of those of a Category", share, "<", 0.15
