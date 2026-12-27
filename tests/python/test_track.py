"""Tracking: metric names, what fit records, predicting mid-training, and validate and test."""

import datetime as dt
import json
import math

import numpy as np
import pytest
import relflow as rf
from relflow.track import name

OFFSETS = (-0.75, -0.25, 0.25, 0.75)


class Small(rf.Model):
    x = rf.Number
    code = rf.Category(unknown=0.0)
    y = rf.Number(predict=True)
    flag = rf.Boolean(predict=True)


def rows(count, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        x, code = float(rng.uniform(-1, 1)), int(rng.integers(4))
        yield {"x": x, "code": f"code-{code}", "y": x + OFFSETS[code], "flag": x > 0}


def test_names_are_relflows():
    assert name(("/orders/late", "validate", "loss", "state")) == ".orders.late/validate.loss.state"
    assert name(("loss", "train")) == "loss/train"
    assert name(("throughput", "Train")) == "throughput/train"
    assert name(("/y", "test", "accuracy@0.5", "content")) == ".y/test.accuracy@0.5.content"
    with pytest.raises(ValueError, match="a group and at least one key"):
        name(("loss",))


def test_fit_tells_every_step_and_writes_it(tmp_path):
    model = Small(width=16, heads=2)
    told = []
    log = tmp_path / "run.jsonl"
    model.fit(lambda: rows(256, 1), lambda: rows(64, 2), epochs=2, batch_size=32, on_step=told.append, log=log)
    reports = model.history
    assert [step["step"] for step in told] == list(range(1, 17))
    first = told[0]
    assert set(first) == {
        "step",
        "epoch",
        "rows",
        "loss/train",
        ".y/train.loss.state",
        ".y/train.loss.content",
        ".flag/train.loss.state",
        ".flag/train.loss.content",
        "throughput/train",
    }
    assert first["rows"] == 32 and first["throughput/train"] > 0 and math.isfinite(first["loss/train"])
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(lines) == 18 and (lines[8]["epoch"], lines[8]["steps"]) == (0, 8)
    assert lines[8]["loss/train_epoch"] == reports[0]["loss"] and lines[8]["loss/validate"] == reports[0]["validation"]
    assert reports[1]["metrics"] == {key: value for key, value in lines[-1].items() if "/" in key}


def test_an_epoch_reports_what_validate_measures_with_or_without_tracking():
    model, valid = Small(width=16, heads=2), list(rows(64, 2))
    model.fit(lambda: rows(256, 1), valid, epochs=2, batch_size=32)
    found = model.validate(valid, batch_size=32)
    metrics = model.history[-1]["metrics"]
    assert metrics.pop("loss/train_epoch") == model.history[-1]["loss"]
    assert metrics == pytest.approx({key: value for key, value in found.items() if "throughput" not in key}, rel=1e-6)
    assert ".flag/validate.auc.content" in metrics
    # Without validation data there is only the training loss.
    model.fit(lambda: rows(256, 1), epochs=1, batch_size=32)
    assert model.history[-1]["metrics"] == {"loss/train_epoch": model.history[-1]["loss"]}


def test_a_checkpoint_keeps_the_epoch_that_is_best_by_any_metric():
    model, valid = Small(width=16, heads=2), list(rows(64, 2))
    auc = ".flag/validate.auc.content"
    data = {"train": lambda: rows(256, 1), "validate": valid}
    model.fit(**data, epochs=6, batch_size=32, checkpoint=rf.Checkpoint(keep="best", monitor=auc))
    scores = [report["metrics"][auc] for report in model.history]
    assert min(scores) < max(scores) == pytest.approx(model.validate(valid, batch_size=32)[auc])
    # The way it gets better is told by its name, unless `mode` says it.
    worst = Small(width=16, heads=2)
    worst.fit(**data, epochs=6, batch_size=32, checkpoint=rf.Checkpoint(keep="best", monitor=auc, mode="min"))
    assert worst.validate(valid, batch_size=32)[auc] == pytest.approx(min(scores))
    with pytest.raises(ValueError, match=r"no epoch reports '.flag/validate.auc'.*\.flag/validate\.auc\.content"):
        model.fit(**data, epochs=1, checkpoint=rf.Checkpoint(patience=1, monitor=".flag/validate.auc"))
    with pytest.raises(ValueError, match="Pass validate="):
        model.fit(data["train"], epochs=1, checkpoint=rf.Checkpoint(patience=1, monitor=auc))


def test_validate_inside_a_fit_measures_the_weights_of_a_snapshot():
    model, valid, seen = Small(width=16, heads=2), list(rows(64, 2)), {}

    def step(metrics):
        if metrics["step"] in (0, 16):
            seen[metrics["step"]] = model.validate(valid, batch_size=32)

    model.fit(lambda: rows(256, 1), epochs=2, batch_size=32, learning_rate=3e-3, on_step=step, snapshots=(0, 16))
    after = model.validate(valid, batch_size=32)
    unlike = [key for key in after if "throughput" not in key and after[key] != seen[16][key]]
    assert not unlike and seen[0]["loss/validate"] != after["loss/validate"]


def test_snapshots_predict_from_the_weights_so_far():
    model = Small(width=16, heads=2)
    probe = [{"x": row["x"], "code": row["code"]} for row in rows(40, 3)]
    seen = {}

    def step(metrics):
        if metrics["step"] in (0, 4, 16):
            seen[metrics["step"]] = model.predict(probe)["y"].struct["value"].to_numpy()
            model.track(("/y", "probe", "mean"), float(seen[metrics["step"]].mean()))
        if metrics["step"] == 4:
            assert metrics[".y/probe.mean"] == pytest.approx(seen[4].mean())

    model.fit(lambda: rows(256, 1), epochs=2, batch_size=32, learning_rate=3e-3, on_step=step, snapshots=(16, 0, 4))
    assert sorted(seen) == [0, 4, 16]
    assert not np.array_equal(seen[0], seen[4]) and not np.array_equal(seen[4], seen[16])
    # The last step's weights are those training returns.
    after = model.predict(probe)["y"].struct["value"].to_numpy()
    assert np.array_equal(seen[16], after)


class Thresholds(rf.Model):
    x = rf.Number
    code = rf.Category(unknown=0.0)
    y = rf.Number(predict=True)
    flag = rf.Boolean(predict=True, threshold=[0.3, 0.7, 0.3])


def test_a_boolean_is_measured_at_each_of_its_thresholds():
    model = Thresholds(width=16, heads=2)
    model.fit(lambda: rows(256, 1), epochs=1, batch_size=32, learning_rate=3e-3)
    held = list(rows(100, 4))
    found = model.validate(held, batch_size=50)
    measured = sorted(key for key in found if key.startswith(".flag/validate.accuracy@"))
    assert measured == [".flag/validate.accuracy@0.3.content", ".flag/validate.accuracy@0.7.content"]
    predicted = model.predict([{k: v for k, v in row.items() if k not in ("y", "flag")} for row in held])
    chance = predicted["flag"].struct["probability"].to_numpy()
    flags = np.array([row["flag"] for row in held])
    for threshold in (0.3, 0.7):
        said = chance > threshold
        assert found[f".flag/validate.accuracy@{threshold}.content"] == pytest.approx(np.mean(said == flags))
        assert found[f".flag/validate.recall@{threshold}.content"] == pytest.approx(np.mean(said[flags]))


def test_track_outside_training_keeps_the_last_value():
    model = Small(width=16, heads=2)
    assert model.track(("/y", "custom", "score"), 2) == 2.0
    assert model.tracked == {".y/custom.score": 2.0}


def test_validate_and_test_measure_losses_and_predictions():
    model = Small(width=16, heads=2)
    model.fit(lambda: rows(512, 1), epochs=2, batch_size=32, learning_rate=3e-3)
    held = list(rows(200, 4))
    found = model.validate(held, batch_size=50)
    assert found["loss/validate"] == pytest.approx(model.test(held, batch_size=50)["loss/test"], rel=1e-6)
    predicted = model.predict([{k: v for k, v in row.items() if k not in ("y", "flag")} for row in held])
    y = predicted["y"].struct["value"].to_numpy()
    truth = np.array([row["y"] for row in held])
    assert found[".y/validate.mae.content"] == pytest.approx(np.abs(y - truth).mean())
    assert found[".y/validate.rmse.content"] == pytest.approx(np.sqrt(np.square(y - truth).mean()))
    chance = predicted["flag"].struct["probability"].to_numpy()
    flags = np.array([row["flag"] for row in held])
    assert found[".flag/validate.accuracy@0.5.content"] == pytest.approx(np.mean((chance > 0.5) == flags))
    assert 0.0 <= found[".flag/validate.auc.content"] <= 1.0
    assert {".y/validate.loss.state", ".y/validate.loss.content", "throughput/validate"} <= found.keys()
    tested = model.test(held, batch_size=50)
    assert {key.replace("test", "validate"): value for key, value in tested.items() if "throughput" not in key} == {
        key: value for key, value in found.items() if "throughput" not in key
    }
    assert model.tracked[".y/test.rmse.content"] == tested[".y/test.rmse.content"]


class Every(rf.Model):
    """A target of every type whose metrics can be told from what is predicted."""

    x = rf.Number
    rank = rf.Ordinal(predict=True)
    since = rf.Duration(predict=True, source="day", start="2026-01-01", granularity="hours")
    at = rf.Coordinates(predict=True)
    tags = rf.Set(predict=True)
    way = rf.Vector(size=2, predict=True)
    kind = rf.Enum("low", "high", predict=True)
    who = rf.Group(groups=3)


def every(count, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        x = float(rng.uniform(-1, 1))
        yield {
            "x": x,
            "rank": round(10 * x),
            "day": dt.date(2026, 1, 1) + dt.timedelta(days=round(20 + 20 * x)),
            "at": [40 + 10 * x, 5 * x],
            "tags": ["up", "warm"] if x > 0.5 else ["up"] if x > 0 else [],
            "way": [x, -x],
            "kind": None if rng.random() < 0.2 else "high" if x > 0 else "low",
            "who": f"g{rng.integers(5)}",
        }


def test_metrics_are_those_of_what_is_predicted():
    model = Every(width=32, heads=4)
    model.fit(lambda: every(1024, 1), epochs=6, batch_size=32, learning_rate=3e-3)
    held = list(every(200, 2))
    found = {key.replace("/validate", ""): value for key, value in model.validate(held, batch_size=64).items()}
    said = model.predict([{"x": row["x"], "who": row["who"]} for row in held])

    def value(name):
        return np.array(said[name].struct["value"].to_list(), dtype=float)

    truth = {name: np.array([row[name] for row in held], dtype=float) for name in ("rank", "way", "at")}
    hours = np.array([(row["day"] - dt.date(2026, 1, 1)).days * 24.0 for row in held])
    assert found[".since.mae.content"] == pytest.approx(np.abs(value("since") - hours).mean(), rel=1e-5)
    assert found[".way.rmse.content"] == pytest.approx(np.sqrt(np.square(value("way") - truth["way"]).mean()), rel=1e-5)
    # A rank is written rounded, and measured as it came.
    assert abs(found[".rank.mae.content"] - np.abs(value("rank") - truth["rank"]).mean()) < 0.5
    # Metres along the ground, by the haversine of what is written.
    (lat, lon), (north, east) = np.radians(value("at")).T, np.radians(truth["at"]).T
    chord = np.sin((lat - north) / 2) ** 2 + np.cos(lat) * np.cos(north) * np.sin((lon - east) / 2) ** 2
    assert found[".at.mae.content"] == pytest.approx((2 * 6_371_009 * np.arcsin(np.sqrt(chord))).mean(), rel=1e-4)
    named = [{pair["value"] for pair in row["members"] if pair["probability"] >= 0.5} for row in said["tags"]]
    assert found[".tags.accuracy.set"] == pytest.approx(
        np.mean([a == set(b["tags"]) for a, b in zip(named, held, strict=True)])
    )
    assert found[".tags.vocabulary.size"] == 2 and found[".tags.sets.valued"] == 200
    # Whether there is a value at all.
    present, valued = (
        said["kind"].struct["present"].to_numpy() > 0.5,
        np.array([row["kind"] is not None for row in held]),
    )
    assert found[".kind.accuracy.state"] == pytest.approx((present == valued).mean())
    assert found[".kind.targets.known"] == valued.sum() and not any(key.startswith(".who") for key in found)


def test_a_group_tells_at_every_step_how_its_labels_spread():
    told = []
    model = Every(width=16, heads=2)
    model.fit(lambda: every(128, 1), epochs=1, batch_size=32, average=0.0, on_step=told.append)
    assert len(told) == 4
    for metrics in told:
        spread = {
            key.removeprefix(".who/train.vocabulary."): it for key, it in metrics.items() if key.startswith(".who/")
        }
        assert spread.keys() == {"imbalance", "majority_class", "standard_deviation"}
        assert 1 / 3 <= spread["majority_class"] <= 1 and 0 <= spread["imbalance"] <= 1
        assert metrics[".tags/train.vocabulary.size"] == 2
    # The last step's weights are those the model ends with, as nothing was averaged.
    groups = [learned["group"] for learned in rf.Group.assignments(model, "/who").values()]
    shares = np.bincount(groups, minlength=3) / 5
    assert spread["majority_class"] == pytest.approx(shares.max())
    assert spread["imbalance"] == pytest.approx(1 - shares.min() / shares.max())
    assert spread["standard_deviation"] == pytest.approx(shares.std())


def test_category_metrics_count_labels_never_learned():
    class Coded(rf.Model):
        x = rf.Number
        code = rf.Category(predict=True, top=2)

    model = Coded(width=16, heads=2)
    model.fit(lambda: rows(256, 1), epochs=1, batch_size=32)
    held = [{"x": 0.1, "code": "code-1"}, {"x": 0.2, "code": "never"}, {"x": 0.3, "code": None}]
    found = model.validate(held)
    assert found[".code/validate.targets.known"] == 1
    assert found[".code/validate.targets.unavailable"] == 1
    assert found[".code/validate.coverage.content"] == 0.5
    assert found[".code/validate.accuracy.all"] == found[".code/validate.accuracy.content"] / 2
    assert ".code/validate.accuracy.top2" in found
