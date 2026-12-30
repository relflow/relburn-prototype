import copy
import json
import logging
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import relflow as rf
import shop


def test_a_model_learns():
    train, valid, test = shop.customers(2500, 1), shop.customers(300, 2), shop.customers(400, 3)
    model = shop.Customer(preset="small", width=48)
    model.fit(train, valid, epochs=12, batch_size=32, learning_rate=3e-3, clip=1.0, average=0.97)
    reports = model.history
    assert [report["epoch"] for report in reports] == list(range(12))
    assert reports[-1]["validation"] < 0.5 * reports[0]["validation"]
    frame, truth = model.predict(test), pl.from_arrow(test)
    assert frame.height == 400
    assert (frame["churn"].struct["value"] == truth["churn"]).mean() > 0.95
    late = frame["orders"].explode().drop_nulls().struct.unnest()["late"].struct["value"]
    assert (late == truth["orders"].explode().drop_nulls().struct["late"]).mean() > 0.98
    # Where a customer goes hangs on which of the orders came last.
    gone = truth["going"].is_not_null()

    def bearing(headings):
        return np.degrees(np.arctan2(*np.array(headings.filter(gone).to_list()).T))

    off = bearing(frame["going"].struct["value"]) - bearing(truth["going"])
    # A guess is 90 degrees off. Most seeds end within 5, and one in six is still on its way, at 40 to 60.
    assert np.median(np.abs((off + 180) % 360 - 180)) < 70
    # Whoever ordered nothing goes nowhere, which is for `present` to say.
    present = frame["going"].struct["present"].to_numpy()
    assert present[gone.to_numpy()].min() > present[~gone.to_numpy()].max()


def same(left, right):
    """Equal up to rounding, nested values included."""
    assert left.schema == right.schema
    for one, other in zip(left.to_dicts(), right.to_dicts(), strict=True):
        assert one == pytest.approx(other, rel=1e-4, abs=1e-4, nan_ok=True) if is_flat(one) else close(one, other)


def is_flat(value):
    return isinstance(value, dict) and not any(isinstance(item, dict | list) for item in value.values())


def close(one, other):
    if isinstance(one, dict):
        assert one.keys() == other.keys()
        return all(close(one[name], other[name]) for name in one)
    if isinstance(one, list):
        assert len(one) == len(other)
        return all(close(*pair) for pair in zip(one, other, strict=True))
    return one == pytest.approx(other, rel=1e-4, abs=1e-4)


def test_a_saved_model_is_the_same_model(model, tmp_path):
    # The folder is made, and the path returned.
    path, rows = tmp_path / "models" / "shop.rf", shop.customers(30, 5)
    assert model.save(path) == path
    loaded = rf.load(path)
    assert type(loaded) is rf.Model
    assert type(shop.Customer.load(path)) is shop.Customer
    assert loaded.targets == model.targets == ["/orders/late", "/churn", "/spend", "/going"]
    assert loaded.version == model.version == rf.__version__
    want = model.predict(rows, retain=["customer_id"])
    same(loaded.predict(rows, retain=["customer_id"]), want)
    assert want.columns == ["customer_id", "orders", "churn", "spend", "going", "leaves"]
    assert loaded.postprocess[0].bound == {"above": 0.4}
    # It goes on training as it was trained, and then names the version that trained it, as if an older one saved it.
    assert loaded.preset.training == model.preset.training
    loaded.version = "0.0.1"
    before = loaded.test(rows)["loss/test"]
    loaded.fit(rows, epochs=4, learning_rate=1e-3)
    assert loaded.test(rows)["loss/test"] < before
    assert loaded.version == rf.__version__
    # A program that has not seen the model's processors finds them by itself.
    pq.write_table(rows, tmp_path / "rows.parquet")
    code = (
        "import sys, relflow as rf; rf.load(sys.argv[1]).predict(sys.argv[2], into=sys.argv[3], retain=['customer_id'])"
    )
    out = tmp_path / "out.parquet"
    command = [sys.executable, "-c", code, str(path), str(tmp_path / "rows.parquet"), str(out)]
    subprocess.run(command, check=True, cwd=Path(__file__).parent)
    same(pl.read_parquet(out), want)


def test_a_saved_model_names_what_it_cannot_import(model, tmp_path):
    local = rf.Model(age=rf.Number, churn=rf.Boolean(predict=True), preprocess=rf.preprocess(lambda table: table))
    local._adopt(local.profile(shop.customers(20).append_column("age", pa.array(range(20)))))
    with pytest.raises(ValueError, match="Move it to a module"):
        local.save(tmp_path / "local.rf")
    with pytest.raises(ValueError, match="not a relflow model"):
        (tmp_path / "other.rf").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
        rf.load(tmp_path / "other.rf")


def test_saving_warns_of_a_processor_that_only_the_script_can_import(tmp_path):
    (tmp_path / "train.py").write_text(
        "import relflow as rf\n"
        "@rf.postprocess\n"
        "def flat(table):\n"
        "    return table\n"
        "model = rf.Model(x=rf.Number, y=rf.Boolean(predict=True), width=16, postprocess=flat)\n"
        "model.fit([{'x': 1.0, 'y': True}, {'x': 2.0, 'y': False}], steps=1)\n"
        "model.save('model.rf')\n"
        "model.save('model.rf')\n"
    )
    ran = subprocess.run([sys.executable, "train.py"], cwd=tmp_path, check=True, capture_output=True, text=True)
    assert ran.stderr.count("names its postprocess 'flat' as one of the script or notebook that runs now") == 1
    with pytest.raises(ImportError, match="needs the postprocess '__main__:flat'"):
        rf.load(tmp_path / "model.rf")


def test_a_model_pickles_and_a_copy_goes_its_own_way(model):
    rows = shop.customers(30, 8)
    want = model.predict(rows)
    for twin in (pickle.loads(pickle.dumps(model)), copy.deepcopy(model)):
        assert type(twin) is shop.Customer and twin.postprocess[0].bound == {"above": 0.4}
        assert (twin.history, twin.version) == (model.history, model.version)
        same(twin.predict(rows), want)
        twin.fit(rows, steps=3, learning_rate=1e-2)
        assert not twin.predict(rows).equals(want)
    same(model.predict(rows), want)
    # One that has seen no data yet is as it was declared.
    fresh = pickle.loads(pickle.dumps(shop.Customer(width=32)))
    assert fresh.targets == model.targets and fresh.profiled is None
    fresh.fit(rows, steps=1)


def test_small_tables_and_streams_agree(model):
    rows = shop.customers(50, 6)
    want = model.predict(rows)
    same(model.predict(rows, batch_size=7), want)
    same(model.predict(lambda: rows.to_reader(max_chunksize=9)), want)
    same(model.predict(rows.to_pylist()), want)
    same(model.predict(rows.to_batches()[0]), want)
    assert model.predict(rows.slice(0, 0)).height == 0


def test_predictions_go_where_they_are_sent(model, tmp_path):
    rows = shop.customers(60, 7)
    pq.write_table(rows, tmp_path / "in.parquet", row_group_size=13)
    path = tmp_path / "out.parquet"
    assert model.predict(tmp_path / "in.parquet", into=path, retain={"who": "customer_id"}, batch_size=16) is None
    found = pl.read_parquet(path)
    assert found["who"].to_list() == list(range(60))
    same(found, model.predict(rows, retain={"who": "customer_id"}))


def test_kept_columns_are_checked(model):
    rows = shop.customers(3)
    with pytest.raises(ValueError, match="retain names 'churn'"):
        model.predict(rows, retain=["churn"])
    kept = model.predict(rows, retain={"left": "churn"})
    assert kept["left"].to_list() == rows["churn"].to_pylist()
    for size in (2, 100):
        with pytest.raises(Exception, match="nobody"):
            model.predict(rows, retain=["nobody"], batch_size=size)


def test_bad_rows_are_named_or_marked(model):
    rows = shop.customers(5, 8)
    at = rows.schema.get_field_index("latitude")
    rows = rows.set_column(at, "latitude", pa.array([50.0, 50.0, 91.0, None, 50.0]))
    with pytest.raises(ValueError, match=r"row 2: .*home.*latitude 91, beyond ±90 degrees.*errors='column'"):
        model.predict(rows)
    with pytest.raises(ValueError, match="row 2"):
        model.predict(rows, batch_size=2)
    marked = model.predict(rows, errors="column")
    assert [said is not None for said in marked["error"].to_list()] == [False, False, True, False, False]
    with pytest.raises(Exception, match="beyond ±90 degrees"):
        model.test(rows)


def test_training_stops_when_told():
    rows = shop.customers(100)
    model = shop.Customer(width=32)
    seen = []
    model.fit(rows, epochs=5, on_epoch=lambda report: seen.append(report) or len(seen) < 2)
    reports = model.history
    assert len(reports) == len(seen) == 2

    def fail(report):
        raise KeyError("mine")

    with pytest.raises(KeyError, match="mine"):
        model.fit(rows, epochs=2, on_epoch=fail)
    # Nothing moves at a rate of 0, so the second epoch's validation is no better than the first's.
    model.fit(rows, rows.slice(0, 20), epochs=40, checkpoint=rf.Checkpoint(patience=1), learning_rate=0.0)
    reports = model.history
    assert len(reports) == 2 and reports[0]["validation"] == reports[1]["validation"]
    with pytest.raises(ValueError, match="epochs"):
        model.fit(rows, epochs=0)


@pytest.mark.parametrize("crew", [{}, {"readers": 3, "workers": 3}], ids=["defaults", "three readers and workers"])
def test_training_repeats_with_its_seed(crew):
    # Several parts, so that several readers interleave them.
    rows = shop.customers(600, 1)
    parts = pa.Table.from_batches(rows.to_batches(max_chunksize=100))
    test = shop.customers(200, 2)

    def run(seed):
        model = shop.Customer(preset="small", width=32)
        data = rf.Data(parts, readers=crew.get("readers"))
        model.fit(data, epochs=2, steps=24, shuffle=200, learning_rate=1e-3, seed=seed, workers=crew.get("workers"))
        return model.weights(), model.predict(test)

    (weights, told), (again, retold) = run(4), run(4)
    assert weights.keys() == again.keys()
    # Bit for bit, not just close.
    assert all(np.array_equal(weights[name], again[name]) for name in weights)
    assert told.equals(retold)
    other, _ = run(5)
    assert not all(np.array_equal(weights[name], other[name]) for name in weights)


def test_statistics_say_what_was_seen():
    model = rf.Model(age=rf.Number, plan=rf.Category, churn=rf.Boolean(predict=True))
    rows = pa.table(
        {"age": [1.0, None, 3.0, float("nan")], "plan": ["a", "b", "a", None], "churn": [True, False, True, None]}
    )
    profile = model.profile(rows)
    model._adopt(profile)
    table = profile.table()
    assert table["field"].to_list() == ["/age", "/plan", "/churn"]
    assert table["null"].to_list() == [1, 1, 1]
    assert table["other"][0] == 1
    # Measuring learns the labels, in the order the rows first hold them, and counts them.
    learned = {"labels": ["a", "b"], "counts": [2, 1], "capacity": 2, "profiled": [2, 1]}
    assert json.loads(table["learned"][1]) == learned
    # Encoding them for training reads them again, as a training step does.
    model.encode(rows, strata="train")
    learned = json.loads(model.profiled.table()["learned"][1])
    # The fingerprint keeps what the profile counted.
    assert learned == {"labels": ["a", "b"], "counts": [4, 2], "capacity": 2, "profiled": [2, 1]}


def test_every_field_matters(model):
    rows = shop.customers(20, 4)

    def spend(table):
        return model.predict(table)["spend"].struct["value"].to_numpy()

    for name, other in (("latitude", 41.0), ("note", "rude rude"), ("plan", None)):
        at = rows.schema.get_field_index(name)
        changed = rows.set_column(at, name, pa.array([other] * 20, rows.schema.field(name).type))
        assert np.abs(spend(changed) - spend(rows)).max() > 0, name


def test_weights_can_be_read_and_put_back(model):
    weights = model.weights()
    assert all(value.dtype == np.float32 for value in weights.values())
    other = shop.Customer(width=32)
    # Weights fit a model that has learned the same, labels included.
    other._adopt(model.profiled)
    other.restore(weights)
    rows = shop.customers(10, 9)
    one, two = (each.predict(rows)["spend"].struct["value"].to_numpy() for each in (model, other))
    np.testing.assert_allclose(one, two, rtol=1e-5)
    with pytest.raises(ValueError, match="nothing"):
        other.restore({"nothing": np.zeros(3)}, partial=True)


def test_declarations_are_checked():
    with pytest.raises(TypeError, match="'age' in Model is not a field"):
        rf.Model(age=int)
    with pytest.raises(KeyError, match="no preset 'tiny'"):
        rf.Model(preset="tiny", age=rf.Number)
    with pytest.raises(ValueError, match="age"):
        rf.Model(age=rf.Number, churn=rf.Boolean(predict=True)).fit(pa.table({"churn": [True]}))
    with pytest.raises(Exception, match="train|profile"):
        rf.Model(age=rf.Number, churn=rf.Boolean(predict=True)).predict(pa.table({"age": [1.0]}))


def test_a_field_that_takes_no_nulls_refuses_them():
    model = rf.Model(age=rf.Number(nullable=False), churn=rf.Boolean(predict=True))
    refusal = "request '/age' has nullable=False but input contains a null value"
    # Training names the row within its shuffled batch, as it does for every bad value.
    with pytest.raises(ValueError, match=rf"{refusal} \(row \d\)"):
        model.fit(pa.table({"age": [1.0, None, 3.0, 4.0], "churn": [True, False, True, False]}), steps=1)
    model.fit(pa.table({"age": [1.0, 2.0, 3.0, 4.0], "churn": [True, False, True, False]}), steps=1)
    rows = pa.table({"age": [2.0, None]})
    with pytest.raises(ValueError, match=f"row 1: {refusal}"):
        model.predict(rows)
    # Predicting, a null fails its own row alone.
    assert [said is not None for said in model.predict(rows, errors="column")["error"].to_list()] == [False, True]


def test_a_target_that_takes_no_nulls_refuses_them_in_training_only():
    model = rf.Model(age=rf.Number, churn=rf.Boolean(predict=True, nullable=False))
    rows = pa.table({"age": [1.0, 2.0, 3.0, 4.0], "churn": [True, None, True, False]})
    with pytest.raises(ValueError, match=r"request '/churn' has nullable=False but input contains a null value"):
        model.fit(rows, steps=1)
    model.fit(rows.set_column(1, "churn", pa.array([True, False, True, False])), steps=1)
    # Predictions need no target, as relflow's need none.
    assert model.predict(pa.table({"age": [2.0, 3.0]})).height == 2


def test_a_model_warns_of_lists_with_no_length_once(caplog, monkeypatch):
    class Visit(rf.Branch):
        page = rf.Category

    monkeypatch.setattr("relflow.model.WARNED", set())
    with caplog.at_level(logging.WARNING, logger="relflow"):
        rf.Model(visits=Visit(), age=rf.Number)
    [record] = caplog.records
    assert record.getMessage().startswith("Unbounded branches '/visits' allow untrusted records")
    assert (record.component, record.branches) == ("model", ("/visits",))
    # There is nothing to warn of with a length, nor again of the same list, but there is of another.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="relflow"):
        rf.Model(visits=Visit(length=8), age=rf.Number)
        rf.Model(visits=Visit(), plan=rf.Category)
        rf.Model(calls=Visit(), age=rf.Number)
    assert [record.branches for record in caplog.records] == [("/calls",)]


def test_a_recipe_of_ones_own():
    model = shop.Customer(preset="small", width=32)
    quick = rf.presets.Training(epochs=1, batch_size=16, learning_rate=1e-3)
    model.fit(shop.customers(64), preset=quick)
    reports = model.history
    assert [report["steps"] for report in reports] == [4]
    rf.presets.register("quick", rf.Preset(width=16, training=quick))
    model.fit(shop.customers(64), preset="quick", epochs=2, batch_size=32)
    reports = model.history
    assert [report["steps"] for report in reports] == [2, 4]
    assert model.preset == rf.presets.find("small")


def test_a_preset_of_ones_own():
    small = rf.presets.find("small")
    shape = rf.presets.Shape(heads=2, expand=2, layers=0, reducer="mean")
    rf.presets.register(
        "tiny", rf.Preset(width=16, root=shape, branch=shape, decoder=rf.presets.Decoder(heads=2, expand=2))
    )
    rows = shop.customers(60)

    def weigh(preset):
        model = rf.Model(born=rf.Number, orders=shop.Order(length=6), churn=rf.Boolean(predict=True), preset=preset)
        model.fit(rows, steps=2)
        return sum(value.size for value in model.weights().values())

    assert 20 * weigh("tiny") < weigh(small)


def test_none_leaves_a_setting_to_the_preset():
    def declared(**settings):
        orders = shop.Order(length=6, **settings)
        return rf.Model(born=rf.Number, orders=orders, churn=rf.Boolean(predict=True), **settings).native.declaration

    nothing = dict.fromkeys(("layers", "outputs", "heads", "expand", "dropout", "mixer", "reducer"))
    assert declared(**nothing) == declared()
    assert '"layers":0' in declared(layers=0).replace(" ", "")
    assert '"layers":0' not in declared().replace(" ", "")


@pytest.mark.parametrize(
    ("values", "kind"),
    [
        ([0, 1, 2], pa.int32()),
        ([0, 1, 2], pa.uint8()),
        ([2**63, 1, 2], pa.uint64()),
        ([0.5, 1.5, 2.5], pa.float32()),
        ([True, False], pa.bool_()),
        (["a", "b", "c"], pa.string()),
        (["a", "b", "c"], pa.dictionary(pa.int32(), pa.string())),
        ([b"a", b"b", b"c"], pa.binary()),
    ],
    ids=str,
)
def test_a_predicted_label_has_the_type_of_its_column(values, kind, tmp_path):
    rows = [values[at % len(values)] for at in range(120)]
    column = pa.array(rows, kind)
    table = pa.table(
        {
            "x": [float(at % len(values)) for at in range(120)],
            "code": column,
            "tags": pa.array([[row] for row in rows], pa.list_(kind)),
        }
    )
    model = rf.Model(x=rf.Number, code=rf.Category(predict=True, top=2), tags=rf.Set(predict=True), width=16)
    model.fit(table, epochs=30, batch_size=16, learning_rate=1e-2, average=0.9)
    truth = pl.from_arrow(table)
    said = model.predict(table)
    # The truth compares with the prediction as it is.
    wanted = truth["code"].cast(pl.String) if truth["code"].dtype == pl.Categorical else truth["code"]
    guess = said["code"].struct["value"]
    assert guess.dtype == wanted.dtype and (guess == wanted).mean() > 0.95
    assert said["code"].struct["top"].explode().struct["value"].dtype == wanted.dtype
    assert said["tags"].struct["members"].explode().struct["value"].dtype == wanted.dtype
    # So metrics count what is right, whatever the labels are.
    if kind != pa.binary():
        assert model.validate(table)[".code/validate.accuracy.content"] == pytest.approx((guess == wanted).mean())
    # A saved model says the same, and so do profiles merged and labels learned while training.
    assert rf.load(model.save(tmp_path / "typed.rf")).predict(table).equals(said)
    part = rf.Model(code=rf.Category(predict=True), x=rf.Number, width=16)
    whole = part.profile(table.slice(0, 1)).merge(part.profile(table.slice(1, 1)))
    part.fit(table, steps=2, profile=whole)
    assert part.predict(table)["code"].struct["value"].dtype == wanted.dtype


def test_labels_that_share_no_type_are_predicted_as_text():
    model = rf.Model(x=rf.Number, code=rf.Category(predict=True), width=16)
    model.fit(pa.table({"x": [1.0, 2.0], "code": [1, 2]}), steps=1)
    assert model.predict(pa.table({"x": [1.0]}))["code"].struct["value"].dtype == pl.Int64
    # The same field, on a column that turned into floats, and then into text.
    model.fit(pa.table({"x": [1.0, 2.0], "code": [1.5, 2.0]}), steps=1)
    assert model.predict(pa.table({"x": [1.0]}))["code"].struct["value"].dtype == pl.Float64
    model.fit(pa.table({"x": [1.0, 2.0], "code": ["a", "b"]}), steps=1)
    assert model.predict(pa.table({"x": [1.0]}))["code"].struct["value"].dtype == pl.String


def test_an_enum_predicts_one_of_the_labels_declared():
    model = rf.Model(x=rf.Number, tier=rf.Enum(3, 1, 2, predict=True), width=16)
    model.fit(pa.table({"x": [1.0, 2.0], "tier": pa.array([1, 2], pa.int8())}), steps=1)
    said = model.predict(pa.table({"x": [1.0]}))["tier"].struct["value"]
    assert said.dtype == pl.Int64 and said[0] in (1, 2, 3)
