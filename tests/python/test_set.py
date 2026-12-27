"""A Set: the labels its threshold keeps, and which labels go together."""

import warnings

import numpy as np
import pyarrow as pa
import relflow as rf

warnings.filterwarnings("ignore")


# So that a test takes few steps.
QUICKLY = {"learning_rate": 1e-2, "average": 0.9}


def test_a_set_writes_only_the_labels_its_threshold_keeps():
    churn = np.random.default_rng(0).random(256) < 0.5
    tags = [["late", "angry"] if gone else ["happy"] for gone in churn]
    model = rf.Model(preset="small", tags=rf.Set(threshold=0.5, predict=True), churn=rf.Boolean())
    model.fit(pa.table({"tags": tags, "churn": churn}), steps=300, **QUICKLY)
    rows = model.predict(pa.table({"churn": [True, False]})).to_dicts()
    kept = [sorted(member["value"] for member in row["tags"]["members"]) for row in rows]
    assert kept == [["angry", "late"], ["happy"]]
    assert all(member["probability"] >= 0.5 for row in rows for member in row["tags"]["members"])


def test_a_set_learns_which_labels_go_together():
    rng = np.random.default_rng(1)
    churn = rng.random(400) < 0.5
    tags = [["late", "angry"] if gone else ["happy"] for gone in churn]
    model = rf.Model(preset="small", tags=rf.Set(predict=True), churn=rf.Boolean())
    model.fit(pa.table({"tags": tags, "churn": churn}), steps=300, **QUICKLY)
    rows = model.predict(pa.table({"churn": [True, False]})).to_dicts()
    chance = [{member["value"]: member["probability"] for member in row["tags"]["members"]} for row in rows]
    assert chance[0]["angry"] > 0.8 > chance[1]["angry"]
    assert chance[1]["happy"] > 0.8 > chance[0]["happy"]


def test_a_target_says_how_often_each_label_is_held_before_it_has_trained():
    held = [["red", "blue"] if at % 4 == 0 else ["red"] if at % 4 < 3 else [] for at in range(400)]
    model = rf.Model(width=16, x=rf.Number, tags=rf.Set(predict=True))
    model.fit(pa.table({"x": np.arange(400.0), "tags": held}), steps=0)
    said = model.predict([{"x": 3.0}])["tags"].struct["members"].to_list()[0]
    assert {member["value"]: round(member["probability"], 2) for member in said} == {"red": 0.75, "blue": 0.25}
