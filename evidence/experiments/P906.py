# %% [markdown]
# ---
# evidence-id: P906
# title: &question Does a profile see the words and the length of notes change?
# description: Write half the words of notes about something else, or make notes longer, and compare each profile.
# evidence-group: Profile
# evidence-readout:
# - label: Other words
#   metric: &words [checks, score of notes with half their words about gifts, value]
#   format: number
# - {label: Longer notes, metric: &longer [checks, score of notes twice as long, value], format: number}
# evidence-review:
#   question: *question
#   modeling: An order has a note of about eight words on where to leave the parcel. In 10,000 orders half of the words
#     come from birthday wishes instead, or every note is twice as long, or a tenth of the words are written in signs
#     that the tokenizer does not know. Their profile is compared with that of 10,000 usual orders.
#   note: Nothing is trained. A score of 0.1 is the line for a move that matters.
#   comparison:
#     kind: Recorded conditions
#     metric: Drift score
#     definition: How far a field's values moved from one profile to another, from 0 for nothing to 1 for nothing in
#       common, less what sampling alone gives.
#     direction: Higher is better for a change, and lower where nothing changed
#     conditions:
#     - {label: Half the words about gifts, path: *words, format: number}
#     - {label: Notes twice as long, path: *longer, format: number}
#     - label: A tenth of the words unreadable
#       path: [checks, score of notes with a tenth of their words unreadable, value]
#       format: number
#     - {label: Nothing changed, path: [checks, score when nothing changed, value], format: number}
# ---
#
# ## Example
#
# ```yaml
# note: please ring twice before noon
# late: false
# ```
#
# ## Comparison
#
# Every score is against the same profile of usual orders. Each change must score over 0.1, and a fresh sample of usual
# orders under half of that.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "reliability"
# types = ["Text"]
# conditions = ["transformations", "unseen-inputs", "fresh-records"]
# ///

import numpy as np
import polars as pl
import relflow as rf

ERRANDS = ("please", "leave", "the", "box", "at", "door", "ring", "twice", "before", "noon")
WISHES = ("happy", "birthday", "dear", "friend", "with", "love", "from", "all", "of", "us")


class Order(rf.Model):
    note = rf.Text
    late = rf.Boolean(predict=True)


def orders(rng, gifts=0.0, words=8, unreadable=0.0, count=10_000):
    notes = []
    for length in 1 + rng.poisson(words - 1, count):
        kind = rng.random(length)
        note = np.where(kind < gifts, rng.choice(WISHES, length), rng.choice(ERRANDS, length))
        notes.append(" ".join(np.where(kind > 1 - unreadable, "🦜", note)))
    return pl.DataFrame({"note": notes, "late": rng.random(count) < 0.5})


def evidence(seed=90601):
    rng = np.random.default_rng(seed)
    usual = Order().profile(orders(rng))

    def score(**moved):
        return Order().profile(orders(rng, **moved)).drift(usual).filter(field="/note", part="values")["score"].item()

    yield "score of notes with half their words about gifts", score(gifts=0.5), ">", 0.1
    yield "score of notes twice as long", score(words=16), ">", 0.1
    yield "score of notes with a tenth of their words unreadable", score(unreadable=0.1), ">", 0.1
    yield "score when nothing changed", score(), "<", 0.05
