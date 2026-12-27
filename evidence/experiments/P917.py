# %% [markdown]
# ---
# evidence-id: P917
# title: &question How large can an answer be where most are zero?
# description: Predict votes that are nearly always none, and look at the few posts that get many.
# evidence-group: Hurdle
# evidence-readout:
# - label: "Answers for posts with ten votes or more, against the best"
#   metric: &many [checks, answers over the best where that is ten or more, value]
#   format: percent
# - label: Error against the least there can be
#   metric: &error [checks, error over the least there can be, value]
#   format: error
# evidence-review:
#   question: *question
#   modeling: Nineteen posts in twenty get no votes, most of the others get a few, and very few get up to 80. A post
#     gets about as many as in the quarter before, which the model reads. The votes are an Ordinal with a hurdle at
#     zero.
#   note: Votes are drawn from a Poisson distribution whose mean is known, so the best answer, its median, is too.
#   comparison:
#     kind: Baseline reference
#     metric: "Error, as a multiple of the least possible"
#     definition: The mean absolute error over that of the best answer.
#     direction: Lower is better, and one is the least there can be
#     conditions:
#     - {label: All posts, path: *error, format: number}
#     - label: Posts that should get one to four votes
#       path: [checks, error over the least at one to four votes, value]
#       format: number
#     - label: Always answering none
#       path: [checks, error of always saying none over the least there can be, value]
#       format: number
# ---
#
# ## Example
#
# ```yaml
# last: 12
# votes: 14
# ```
#
# ## Comparison
#
# Always answering none is right for most posts, and useless. So the answers are also held against the best ones where
# those are ten votes or more, which few posts have.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Number", "Ordinal"]
# conditions = ["fresh-records", "representations", "numeric-extremes"]
# ///

import numpy as np
import polars as pl
import relflow as rf


class Post(rf.Model):
    last = rf.Number
    votes = rf.Ordinal(predict=True, hurdle=0)


def posts(count, rng):
    """Posts, and the best answer for each."""
    active = np.ceil(np.exp(rng.exponential(0.6, count))).clip(1, 80)
    last = np.where(rng.random(count) < 0.94, 0, active)
    # The median of a Poisson number, to within a hundredth of a vote before it is rounded.
    best = np.where(last == 0, 0, np.floor(last + 1 / 3 - 0.02 / np.maximum(last, 1)))
    return pl.DataFrame({"last": last, "votes": rng.poisson(last)}), best


def evidence(seed=91701):
    rng = np.random.default_rng(seed)
    (train, _), (test, best) = posts(40_000, rng), posts(200_000, rng)
    model = Post(width=64, heads=2)
    model.fit(train, epochs=8, learning_rate=0.002, seed=seed)
    said, votes = model.predict(test)["votes"].struct["value"].to_numpy(), test["votes"].to_numpy()

    def error(answers, where=...):
        """The error of these answers over that of the best ones."""
        return np.abs(answers - votes)[where].mean() / np.abs(best - votes)[where].mean()

    many = best >= 10
    yield "answers over the best where that is ten or more", said[many].mean() / best[many].mean(), ">", 0.5
    yield "error over the least there can be", error(said), "<", 1.12
    yield "error over the least at one to four votes", error(said, (best >= 1) & (best < 5)), "<", 1.05
    yield "error of always saying none over the least there can be", error(np.zeros_like(best)), ">", 1.5
