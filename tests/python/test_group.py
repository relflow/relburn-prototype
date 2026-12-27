"""A Group: the groups it is asked for, assignments only of groups, and labels that behave alike learned into one."""

import warnings

import numpy as np
import pyarrow as pa
import pytest
import relflow as rf

warnings.filterwarnings("ignore")


# The labels learned, one more seen only when serving, and how a column holds them.


def test_assignments_name_what_is_not_a_group():
    model = rf.Model(preset="small", user=rf.Group(3), x=rf.Number, churn=rf.Boolean(predict=True))
    with pytest.raises(ValueError, match="no data"):
        rf.Group.assignments(model, "/user")
    rows = pa.table({"user": ["a", "b", "a"], "x": [1.0, 2.0, 3.0], "churn": [True, False, True]})
    model._adopt(model.profile(rows))
    assert model.profiled.learned("/user")["labels"] == ["a", "b"]
    assigned = rf.Group.assignments(model, "/user")
    assert list(assigned) == ["a", "b"] and all(len(each["probabilities"]) == 3 for each in assigned.values())
    for read in (rf.Group.assignments, lambda model, address: rf.Group.assign(model, address, "a", 0)):
        with pytest.raises(KeyError, match="no field at '/nobody'"):
            read(model, "/nobody")
        with pytest.raises(TypeError, match="'/x' is a number field, not a group"):
            read(model, "/x")


def test_a_group_asks_for_two_groups_or_more():
    with pytest.raises(ValueError, match="Group: groups: lower than 2"):
        rf.Group(1)
    with pytest.raises(TypeError, match="once"):
        rf.Group(3, groups=3)
    assert rf.Group(3).options() == rf.Group(groups=3).options()


def test_groups_learn_which_labels_behave_alike():
    rng = np.random.default_rng(2)
    users = rng.integers(0, 40, 800)
    churn = users % 2 == 0
    # With two groups, labels admitted as training reads them can settle on the wrong side from some
    # starts; four leave room to move.
    model = rf.Model(preset="small", user=rf.Group(4), churn=rf.Boolean(predict=True))
    model.fit(pa.table({"user": users, "churn": churn}), epochs=100, steps=400, learning_rate=1e-2, average=0.9)
    chance = model.predict(pa.table({"user": np.arange(40)}))["churn"].struct["probability"].to_numpy()
    assert chance[0::2].mean() > 0.8 and chance[1::2].mean() < 0.2, chance.round(2)
