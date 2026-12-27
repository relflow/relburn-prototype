"""rf.Profile: what one pass measured of a model's fields, kept with the model and compared with other profiles."""

import pickle

import numpy as np
import pyarrow as pa
import pytest
import relflow as rf


class Spot(rf.Model):
    amount = rf.Number
    kind = rf.Category
    late = rf.Boolean(predict=True)


def spots(count, seed=0, shift=0.0):
    random = np.random.default_rng(seed)
    return pa.table(
        {
            "amount": random.normal(10.0 + shift, 2.0, count),
            "kind": random.choice(["a", "b", "c"], count),
            "late": random.random(count) < 0.3,
        }
    )


class Item(rf.Branch):
    price = rf.Number


class Cart(rf.Model):
    items = Item(length=8)
    late = rf.Boolean(predict=True)


def carts(count, longest, seed=0):
    random = np.random.default_rng(seed)
    lengths = random.integers(0, longest + 1, count)
    items = [[{"price": float(price)} for price in random.uniform(1, 9, length)] for length in lengths]
    return pa.table({"items": items, "late": random.random(count) < 0.3})


def test_a_profile_survives_a_file_json_and_pickle(tmp_path):
    profile = Spot().profile(spots(500))
    assert profile.save(tmp_path / "new" / "spots.profile") == tmp_path / "new" / "spots.profile"
    profile.save(tmp_path / "spots.profile")
    assert rf.Profile.load(tmp_path / "spots.profile") == profile
    assert rf.Profile.from_json(profile.json()) == profile
    assert pickle.loads(pickle.dumps(profile)) == profile
    assert profile != Spot().profile(spots(500, seed=1))
    assert profile.rows == 500
    assert profile.samples == [None]
    assert repr(profile) == "Profile(rows=500, fields=3, branches=1)"


def test_a_profile_reads_as_much_as_its_data_says():
    model = Spot()
    assert model.profile(rf.Data(spots(500), sample=100)).rows == 100
    assert model.profile(rf.Data(spots(500), sample=100)).samples == [100]
    halved = model.profile(rf.Data(spots(500), sample=0.5))
    assert halved.samples == [0.5]
    assert 200 < halved.rows < 300


def test_profiling_changes_nothing_and_fit_returns_the_profile_it_binds_to():
    model = Spot(preset="small", width=16)
    model.profile(spots(300))
    assert model.profiled is None
    assert model.history == []
    returned = model.fit(spots(300), epochs=2)
    assert returned == model.profiled
    assert [report["epoch"] for report in model.history] == [0, 1]
    # The labels training read again are counted beside what the profile counted.
    learned = model.profiled.learned("/kind")
    assert learned["counts"] == [3 * count for count in learned["profiled"]]
    # Each fit's reports replace the last one's.
    model.fit(spots(300), epochs=1)
    assert [report["epoch"] for report in model.history] == [0]


def test_fit_given_a_profile_reads_nothing_to_measure_and_trains_as_if_it_had():
    rows, passes = spots(300), []

    def source():
        passes.append(1)
        return rows

    given, measured = Spot(preset="small", width=16), Spot(preset="small", width=16)
    profile = measured.profile(rows)
    given.fit(source, epochs=1, seed=2, profile=profile)
    assert len(passes) == 1
    measured.fit(source, epochs=1, seed=2)
    assert len(passes) == 3
    assert given.profiled == measured.profiled
    weights = measured.weights()
    for name, values in given.weights().items():
        np.testing.assert_array_equal(values, weights[name])


def test_models_and_checkpoints_keep_the_profile_their_model_is_bound_to(tmp_path):
    model = Spot(preset="small", width=16)
    model.fit(spots(200), epochs=1, checkpoint=rf.Checkpoint(path=tmp_path))
    model.save(tmp_path / "spot.rf")
    assert rf.Profile.load(tmp_path / "spot.rf") == model.profiled
    assert rf.Profile.load(tmp_path / "last.rf") == model.profiled
    loaded = rf.load(tmp_path / "spot.rf")
    assert loaded.profiled == model.profiled
    assert loaded.history == []
    # A run that resumes goes on with the profile its checkpoint holds, whatever it is given.
    resumed = Spot(preset="small", width=16)
    other = resumed.profile(spots(200, seed=1))
    resumed.fit(spots(200), epochs=1, checkpoint=rf.Checkpoint(path=tmp_path, resume=True), profile=other)
    assert resumed.profiled == model.profiled


def test_adopting_a_profile_binds_the_model_and_starts_its_weights_over():
    model = Spot(preset="small", width=16)
    profile = model.profile(spots(300))
    model._adopt(profile, seed=4)
    assert model.profiled == profile
    other = Spot(preset="small", width=16)
    other._adopt(profile, seed=4)
    weights = other.weights()
    for name, values in model.weights().items():
        np.testing.assert_array_equal(values, weights[name])


def test_profiles_of_parts_merge_into_the_profile_of_the_whole():
    model, rows = Spot(), spots(400)
    whole = model.profile(rows)
    merged = model.profile(rows.slice(0, 150)).merge(model.profile(rows.slice(150)))
    assert merged.rows == whole.rows
    states = ["field", "type", "valued", "null", "padded", "masked", "other"]
    assert merged.table().select(states).equals(whole.table().select(states))
    assert merged.lists().to_dicts() == whole.lists().to_dicts()
    assert merged.learned("/kind") == whole.learned("/kind")
    assert merged.drift(whole)["score"].max() == 0


def test_drift_scores_each_part_of_each_field_and_list():
    model = Spot()
    reference = model.profile(spots(4000))
    fresh, moved = model.profile(spots(4000, seed=1)), model.profile(spots(4000, seed=1, shift=1.0))
    table = moved.drift(reference)
    assert table.columns == ["field", "type", "part", "score", "measures"]
    found = {(row["field"], row["part"]): row for row in table.to_dicts()}
    assert {("/amount", "states"), ("/amount", "values"), ("/kind", "states"), ("/kind", "values")} <= found.keys()
    # Amounts half a standard deviation higher, and nothing else.
    amounts = found["/amount", "values"]
    assert amounts["score"] > 0.1
    measures = {measure["name"]: measure["value"] for measure in amounts["measures"]}
    assert amounts["score"] == pytest.approx(measures["ks"] - measures["noise"])
    assert measures["mean"] == pytest.approx(0.5, abs=0.1)
    assert max(row["score"] for key, row in found.items() if key != ("/amount", "values")) == 0
    assert fresh.drift(reference)["score"].max() == 0
    assert reference.drift(reference)["score"].max() == 0


def test_drift_scores_how_long_lists_are():
    model = Cart()
    reference = model.profile(carts(2000, longest=3))
    longer = model.profile(carts(2000, longest=6, seed=1)).drift(reference)
    found = {(row["field"], row["part"]): row for row in longer.to_dicts()}
    assert found["/items", "lengths"]["type"] == "list"
    assert found["/items", "lengths"]["score"] > 0.1
    # Prices spread as they did, though there are more of them.
    assert found["/items/price", "values"]["score"] == 0
    assert model.profile(carts(2000, longest=3, seed=1)).drift(reference)["score"].max() == 0


def test_lists_says_how_long_each_branchs_lists_are_before_they_are_cut():
    class Box(rf.Branch):
        weight = rf.Number

    class Crate(rf.Branch):
        boxes = Box()

    names = ["p50", "p90", "p99", "longest"]
    root, items = Cart().profile(carts(4000, longest=40)).lists().to_dicts()
    assert [root[name] for name in names] == [1, 1, 1, 1]
    # As many lists of each length from 0 to 40, though the branch keeps 8 places.
    assert items["length"] == 8
    assert [items[name] for name in names] == pytest.approx([20, 36, 40, 40], abs=1)
    # Boxes are in crates, and no row has one.
    crates = pa.array([[], None], pa.list_(pa.struct({"boxes": pa.list_(pa.struct({"weight": pa.float64()}))})))
    model = rf.Model(crates=Crate(), late=rf.Boolean(predict=True))
    _, crates, boxes = model.profile(pa.table({"crates": crates, "late": [True, False]})).lists().to_dicts()
    assert [crates[name] for name in names] == [0, 0, 0, 0]
    assert [boxes[name] for name in names] == [None, None, None, 0]


def test_what_each_type_learned_can_be_read():
    model = Spot()
    rows = pa.table({"amount": [1.0, 2.0, 3.0, None], "kind": ["b", "a", "b", None], "late": [True, False, True, True]})
    profile = model.profile(rows)
    assert profile.learned("/kind")["labels"] == ["b", "a"]
    assert profile.learned("/kind")["counts"] == [2, 1]
    late = profile.learned("/late")
    assert dict(zip(late["labels"], late["counts"], strict=True)) == {False: 1, True: 3}
    raw = profile.learned("/amount")["raw"]
    assert (raw["count"], raw["mean"]) == (3, 2.0)
    assert raw["std"] == pytest.approx(np.std([1.0, 2.0, 3.0]))
    with pytest.raises(KeyError, match="/nowhere"):
        profile.learned("/nowhere")
