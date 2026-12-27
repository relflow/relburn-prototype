"""Labels pinned to a group with ``Group.assign``, and what a Group keeps of a label."""

import warnings

import pyarrow as pa
import pytest
import relflow as rf

warnings.filterwarnings("ignore")


# Labels each test pins: some the fields learned, some new, a text field given an integer, a group in a
# list, and a predicted group. The third new user takes /user past its room of 8.


def test_a_model_needs_data_and_an_active_field_to_pin_labels():
    model = rf.Model(preset="small", user=rf.Group(3), x=rf.Number, churn=rf.Boolean(predict=True))
    with pytest.raises(ValueError, match="no data"):
        rf.Group.assign(model, "/user", "a", 0)
    with pytest.raises(ValueError, match="no data"), rf.Group.override(model, "/user", {"a": 0}):
        pass
    assert not vars(model).get("loops")
    model.encode(pa.table({"user": ["a", "b"], "x": [1.0, 2.0], "churn": [True, False]}), strata="train")
    assert rf.Group.assign(model, "/user", "c", 2) == 2
    model.update(rf.get("/user"), active=False)
    with pytest.raises(ValueError, match="inactive"):
        rf.Group.assign(model, "/user", "d", 0)
    model.update(rf.get("/user"), active=True)
    assert model.profiled.learned("/user")["labels"] == ["a", "b", "c"]


def test_training_goes_on_from_where_a_label_was_pinned():
    rows = pa.table({"user": ["a", "b", "c", "d"] * 64, "churn": [True, False, True, False] * 64})
    model = rf.Model(width=16, heads=2, user=rf.Group(3), churn=rf.Boolean(predict=True))
    model.fit(rows, steps=1)
    others = {label: found for label, found in rf.Group.assignments(model, "/user").items() if label != "b"}
    assert rf.Group.assign(model, "/user", "b", 2) == 1
    pinned = rf.Group.assignments(model, "/user")
    assert pinned["b"]["group"] == 2
    assert pinned["b"]["probabilities"] == pytest.approx((0.21194, 0.21194, 0.57612), abs=1e-5)
    assert {label: found for label, found in pinned.items() if label != "b"} == others
    model.fit(rows, epochs=4, learning_rate=0.02)
    assert rf.Group.assignments(model, "/user")["b"]["probabilities"] != pinned["b"]["probabilities"]


def test_a_label_takes_a_number_for_each_group_and_no_vector():
    users = pa.table({"user": [f"user {at}" for at in range(1000)], "churn": [True, False] * 500})
    sizes = {}
    for name, field in (("category", rf.Category), ("group", rf.Group(8))):
        model = rf.Model(width=64, user=field, churn=rf.Boolean(predict=True))
        model._adopt(model.profile(users))
        sizes[name] = sum(values.size for path, values in model.weights().items() if path == "label" or "user" in path)
    # There is room for 1,024 labels. Both have a vector for each of five states, and a group its groups' vectors and the
    # leanings of an unknown label.
    assert sizes == {"category": 1024 * 64 + 5 * 64, "group": 1024 * 8 + 5 * 64 + 8 * 64 + 8}
