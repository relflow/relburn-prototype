"""Training controls: stopping early, the best epoch, devices, resuming, callbacks, and what a fit says."""

import io
import json
import logging
import math
import os
import re
import time
from collections import deque

import numpy as np
import pyarrow as pa
import pytest
import relflow as rf
from relflow import training
from relflow.model import header
from rich.console import Console

RATE = 3e-3


def rows(count, seed=0):
    random = np.random.default_rng(seed)
    x = random.normal(size=count)
    group = random.choice(["a", "b", "c"], size=count)
    y = 2 * x + (group == "b") + random.normal(scale=0.3, size=count)
    return pa.table({"x": x, "group": group, "y": y, "up": y > 0.5})


def simple(dropout=0.1):
    fields = {"x": rf.Number, "group": rf.Category, "y": rf.Number(predict=True), "up": rf.Boolean(predict=True)}
    return rf.Model(preset="small", width=16, dropout=dropout, fields=fields)


def weights(model):
    return np.concatenate([value.ravel() for value in model.weights().values()])


def same(one, two):
    """Two models have the same weights, but for the order in which numbers were added up."""
    np.testing.assert_allclose(weights(one), weights(two), rtol=1e-4, atol=1e-5)


def test_a_run_that_keeps_its_best_epoch_ends_with_its_average(tmp_path):
    train, valid = rows(64), rows(48, seed=1)
    settings = {"epochs": 6, "batch_size": 16, "learning_rate": 0.05, "seed": 4}
    model = simple()
    # The loss falls, so the highest is an early epoch's, which the run has to go back to.
    model.fit(train, valid, checkpoint=rf.Checkpoint(keep="best", mode="max"), **settings)
    reports = model.history
    best = int(np.argmax([report["validation"] for report in reports]))
    assert best < 5
    shorter = simple()
    shorter.fit(train, valid, **(settings | {"epochs": best + 1}))
    assert np.abs(weights(model) - weights(shorter)).max() < 1e-5
    # A run that keeps its last weights saves its best ones all the same.
    last, whole = simple(), simple()
    last.fit(train, valid, checkpoint=rf.Checkpoint(path=tmp_path, mode="max"), **settings)
    whole.fit(train, valid, **settings)
    assert np.abs(weights(last) - weights(whole)).max() < 1e-5
    assert np.abs(weights(rf.load(tmp_path / "best.rf")) - weights(model)).max() < 1e-5
    with pytest.raises(ValueError, match="validate="):
        simple().fit(train, checkpoint=rf.Checkpoint(keep="best"), epochs=1)


def test_a_checkpoint_checks_what_it_is_told():
    for wrong, said in (
        ({"keep": "first"}, "Checkpoint: keep: unknown variant `first`, expected `last` or `best`"),
        ({"mode": "down"}, "Checkpoint: mode: unknown variant `down`, expected `min` or `max`"),
        ({"patience": 0}, "Checkpoint: patience: lower than 1"),
        ({"path": "runs", "every": 0}, "Checkpoint: every: lower than 1"),
        ({"min_delta": -0.1}, "Checkpoint: min_delta: lower than 0"),
        ({"every": 10}, "every: needs path="),
        ({"resume": True}, "resume: needs path="),
    ):
        with pytest.raises(ValueError, match=said):
            rf.Checkpoint(**wrong)


def test_several_devices_give_what_one_device_gives_accumulating_their_batches():
    train = rows(200)
    settings = {"epochs": 2, "batch_size": 16, "learning_rate": RATE, "seed": 2}
    for devices in (2, ["cpu", "cpu", "cpu"]):
        count = devices if isinstance(devices, int) else len(devices)
        spread, alone = simple(dropout=0), simple(dropout=0)
        spread.fit(train, devices=devices, **settings)
        shared = spread.history
        alone.fit(train, accumulate=count, **settings)
        single = alone.history
        assert [epoch["steps"] for epoch in shared] == [epoch["steps"] for epoch in single]
        same(spread, alone)


def test_a_resumed_run_carries_on_as_if_it_had_never_stopped(tmp_path):
    train, valid = rows(150), rows(40, seed=1)
    settings = {"epochs": 4, "steps": 30, "batch_size": 16, "seed": 5}
    whole, again = simple(), simple()
    whole.fit(train, valid, checkpoint=rf.Checkpoint(keep="best"), **settings)
    saved = []

    class Saved(rf.Callback):
        def on_checkpoint(self, path):
            saved.append(path.name)

    # The folder holds no run yet, so this one starts afresh.
    runs = rf.Checkpoint(path=tmp_path, every=4, resume=True, keep="best")
    cut = simple()
    cut.fit(train, valid, checkpoint=runs, callbacks=[Saved()], **(settings | {"steps": 17}))
    assert {"last.rf", "best.rf"} <= set(saved) and saved.count("last.rf") >= 4
    # A checkpoint is the model its run would predict with, and holds the state of the run; a saved model does not.
    loaded = rf.load(tmp_path / "last.rf")
    assert loaded.predict(valid).equals(cut.predict(valid))
    cut.save(tmp_path / "saved.rf")
    assert ["run" in header(tmp_path / name)["__metadata__"] for name in ("last.rf", "saved.rf")] == [True, False]
    again.fit(train, valid, checkpoint=runs, **settings)
    same(again, whole)
    with pytest.raises(ValueError, match="same seed"):
        simple().fit(train, valid, checkpoint=runs, **(settings | {"seed": 6}))


def test_a_model_with_any_share_resumes(tmp_path):
    # Shares are kept in single precision, so that a file has other digits for 0.1 than Python does.
    runs = rf.Checkpoint(path=tmp_path, resume=True)
    for epochs in (1, 2):
        model = rf.Model(x=rf.Number, up=rf.Boolean(predict=True), width=16, dropout=0.1)
        model.fit(rows(40), epochs=epochs, checkpoint=runs)
    assert [report["epoch"] for report in model.history] == [1]


def test_a_changed_model_resumes_into_a_model_changed_alike(tmp_path):
    # The checkpoint of a run after a change resumes into a model changed alike, and is refused by any other.
    train = rows(150)

    def changed():
        model = simple()
        model.fit(train, epochs=1, steps=4, batch_size=16, seed=5)
        model.update(rf.get("/group"), active=False)
        return model

    settings = {"epochs": 3, "steps": 20, "batch_size": 16, "seed": 5}
    whole, cut, again = changed(), changed(), changed()
    whole.fit(train, **settings)
    runs = rf.Checkpoint(path=tmp_path, every=3, resume=True)
    cut.fit(train, checkpoint=runs, **(settings | {"steps": 11}))
    again.fit(train, checkpoint=runs, **settings)
    same(again, whole)
    # What the change kept aside comes back with the checkpoint.
    assert list(json.loads(again.native.kept())["leaves"]) == ["/group"]
    assert again.native.kept() == whole.native.kept()
    assert set(again.weights()) == set(whole.weights())
    with pytest.raises(ValueError, match="declared otherwise"):
        simple().fit(train, checkpoint=runs, **settings)


def test_snapshots_and_checkpoints_work_in_one_fit(tmp_path):
    # Snapshots are steps at which the model predicts; checkpoints are files to resume from.
    train, probe = rows(96), rows(8, seed=2)
    tracked, heard, saved = [], [], []

    def on_step(metrics):
        if metrics["step"] in (0, 3):
            model.track(("/y", "probe", "mean"), float(np.mean(probe.column("y"))))
        tracked.append(metrics)

    class Listen(rf.Callback):
        def on_step(self, update):
            heard.append(update)

        def on_checkpoint(self, path):
            saved.append(path.name)

    model = simple()
    model.fit(
        train,
        epochs=1,
        batch_size=16,
        devices=2,
        on_step=on_step,
        snapshots=(0, 3),
        callbacks=[Listen()],
        checkpoint=rf.Checkpoint(path=tmp_path, every=2),
    )
    reports = model.history
    # 96 rows are 6 batches, 3 steps of 2 devices.
    assert [metrics["step"] for metrics in tracked] == [0, 1, 2, 3]
    assert [update["step"] for update in heard] == [1, 2, 3]
    assert [update["rows"] for update in heard] == [32, 32, 32] == [metrics["rows"] for metrics in tracked[1:]]
    assert all(abs(update["loss"] - metrics["loss/train"]) < 1e-9 for update, metrics in zip(heard, tracked[1:]))
    # A step over two batches tells each target's losses, as the mean of its batches'.
    assert all(math.isfinite(metrics[".y/train.loss.state"]) for metrics in tracked[1:])
    assert ".y/probe.mean" in tracked[0] and ".y/probe.mean" in tracked[3]
    assert saved == ["last.rf", "last.rf"] and "metrics" in reports[0]


def test_each_split_reads_its_sample_and_its_size():
    train, valid = rows(500), rows(100, seed=1)
    settings = {"epochs": 1, "batch_size": 16}

    def rows_read(data) -> int:
        model = simple()
        model.fit(data, **settings)
        return model.history[0]["rows"]

    sampled = rows_read(rf.Data(train, sample=0.3))
    assert abs(sampled - 150) < 6 * math.sqrt(500 * 0.3 * 0.7)
    assert rows_read(rf.Data(train, sample=100)) == 100
    # An epoch's last batch is read, however short.
    assert rows_read(train) == 500
    model = simple()
    model.fit(train, rf.Data(valid, sample=40), **settings)
    [report] = model.history
    assert report["rows"] == 500
    assert report["validation"] == pytest.approx(model.test(valid.slice(0, 40))["loss/test"], rel=1e-5)


def test_callbacks_hear_a_run_and_stop_it():
    heard = []

    class Listen(rf.Callback):
        def on_start(self, settings):
            heard.append(("start", settings["batch_size"]))

        def on_step(self, update):
            heard.append(("step", update["step"]))
            return update["step"] < 3

        def on_epoch(self, report):
            heard.append(("epoch", report["epoch"]))

        def on_end(self, reports):
            heard.append(("end", len(reports)))

    simple().fit(rows(100), epochs=2, batch_size=16, callbacks=[Listen()])
    assert heard == [("start", 16), ("step", 1), ("step", 2), ("step", 3), ("epoch", 0), ("end", 1)]


def test_a_fit_logs_every_epoch_and_the_loggers_level_turns_it_off(caplog, capsys):
    train, valid = rows(64), rows(16, seed=1)
    model = simple()
    with caplog.at_level(logging.INFO, logger="relflow"):
        model.fit(train, valid, epochs=2, batch_size=16)
    said = [record for record in caplog.records if record.component == "fit"]
    assert [record.report for record in said] == model.history
    first = model.history[0]
    assert (
        said[0]
        .getMessage()
        .startswith(f"epoch 1 of 2: loss {first['loss']:.4g}, validation {first['validation']:.4g}, 64 rows in ")
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="relflow"):
        model.fit(train, valid, epochs=2, batch_size=16)
    assert not caplog.records
    # Away from a terminal, nothing is written but the log.
    assert capsys.readouterr() == ("", "")


def test_the_line_of_a_fit_says_how_far_it_is():
    from relflow import show

    line = show.Progress(3, None, "cpu")
    assert show.plain(line) == "epoch 1 of 3   step 0   starting   cpu"
    for step in range(1, 3):
        line.step({"epoch": 0, "step": step, "rows": 64})
    line.epoch({"epoch": 0, "steps": 2, "loss": 0.75, "validation": 0.5})
    assert line.now == (1, 2, 2, 128, 2)
    line.now = (1, 1500, 1500, 96_000, 1000)
    now = time.monotonic()
    line.marks = deque([(now - 60, 0, 0)])
    line.report = {"loss": 0.5, "validation": 0.25}
    said = show.plain(line)
    assert said.startswith("epoch 2 of 3   step 1,500 of 3,000   1,")
    assert said.endswith(" rows a second   loss 0.5   validation 0.25   1 min 0 s left   cpu")
    # A card's first run compiles for minutes, which its speed soon forgets.
    line.marks = deque([(now - 600, 0, 0), (now - 30, 1, 64), (now - 10, 1400, 89_600)])
    assert " 30 s left " in show.plain(line)
    # A narrow terminal gets one line too, without the speed and the device.
    console = Console(file=io.StringIO(), width=80)
    console.print(line)
    said = "epoch 2 of 3   step 1,500 of 3,000   loss 0.5   validation 0.25   30 s left"
    assert console.file.getvalue() == f"{said}\n"


def test_a_fit_says_how_many_rows_it_found_to_train_at_once(caplog):
    with caplog.at_level(logging.INFO, logger="relflow"):
        training.probed(128, 4, [(512, 0.93), (256, None), (128, 0.62)])
        training.probed(64, 1, [(64, 0.41)])
    halved, whole = caplog.records
    assert halved.getMessage() == (
        "fit trains 128 rows at once, adding up 4 batches a step. Of the card's memory, two steps on the heaviest "
        "of its first batches took 93% at 512 rows, ran out at 256 rows, took 62% at 128 rows."
    )
    assert (halved.component, halved.rows, halved.accumulate) == ("fit", 128, 4)
    assert halved.tried == ((512, 0.93), (256, None), (128, 0.62))
    assert whole.getMessage() == (
        "fit trains its batch of 64 rows at once. Of the card's memory, two steps on the heaviest of its first "
        "batches took 41% at 64 rows."
    )
    # The CPU trains its batch as given, and looks for nothing.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="relflow"):
        simple().fit(rows(64), epochs=1, batch_size=16, learning_rate=RATE)
    assert not [record for record in caplog.records if hasattr(record, "tried")]


def test_an_optimizer_says_what_fit_says_and_cannot_be_said_twice():
    train = rows(64)
    settings = {"epochs": 1, "batch_size": 16, "seed": 3}
    given, direct = simple(), simple()
    given.fit(train, optimizer=rf.adamw(2e-3, weight_decay=0.1, betas=(0.8, 0.9), decay_bias=True), **settings)
    direct.fit(train, learning_rate=2e-3, weight_decay=0.1, betas=(0.8, 0.9), decay_bias=True, **settings)
    assert np.abs(weights(given) - weights(direct)).max() < 1e-6
    with pytest.raises(ValueError, match="got optimizer= and learning_rate="):
        simple().fit(train, optimizer=rf.adamw(1e-3), learning_rate=1e-3, **settings)


def test_fit_checks_its_settings_before_it_changes_the_model():
    train = rows(64)
    model = simple()
    model.fit(train, epochs=1, batch_size=16)
    before = weights(model)
    for wrong, said in (
        ({"average": 1.5}, "fit: average: must be below 1"),
        ({"learning_rate": -1e-4}, "fit: learning_rate: lower than 0"),
        ({"weight_decay": -1}, "fit: weight_decay: lower than 0"),
        ({"clip": math.inf}, "fit: clip must be a finite number, got inf"),
        ({"betas": (2, 2)}, "fit: betas[0]: must be below 1, got 2"),
        ({"eps": 0}, "fit: eps: must be above 0"),
        ({"accumulate": 0}, "fit: accumulate: lower than 1"),
        ({"steps": -1}, "fit: steps: invalid value: integer `-1`"),
        ({"seed": -1}, "fit: seed: invalid value: integer `-1`"),
    ):
        with pytest.raises(ValueError, match=re.escape(said)):
            model.fit(train, profile=model.profiled, **wrong)
    for wrong, said in (
        ({"epochs": "3"}, 'fit: epochs: invalid type: string "3"'),
        ({"jacobian": 1}, "fit: jacobian: invalid type: integer `1`, expected a boolean"),
        ({"on_step": 3}, "fit: on_step must be a function, got 3"),
        ({"checkpoint": "runs"}, "fit: checkpoint must be an rf.Checkpoint, got 'runs'"),
    ):
        with pytest.raises(TypeError, match=re.escape(said)):
            model.fit(train, profile=model.profiled, **wrong)
    assert np.array_equal(weights(model), before)
    with pytest.raises(ValueError, match="there is no 'cuda:7'|this build cannot run on 'cuda:7'"):
        model.fit(train, device="cuda:7")


def test_a_card_compiles_with_the_wheels_own_math_functions_unless_told_otherwise(monkeypatch, tmp_path):
    """A released wheel holds CUDA's math functions, which CubeCL looks for in the toolkit that CUDA_PATH names."""
    monkeypatch.setattr(training.native, "device", lambda name: "cuda:0" if name == "auto" else name)
    monkeypatch.setattr(training, "BUNDLED", tmp_path)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    assert training.settle("cpu") == "cpu"
    assert "CUDA_PATH" not in os.environ, "nothing changes for a model on the CPU"
    assert training.settle("auto") == "cuda:0"
    assert os.environ["CUDA_PATH"] == str(tmp_path)

    monkeypatch.setenv("CUDA_PATH", "/opt/cuda-13")
    assert training.devices("cpu", ["cuda:0", "cuda:1"]) == ["cuda:0", "cuda:1"]
    assert os.environ["CUDA_PATH"] == "/opt/cuda-13", "a toolkit the user names stands"

    monkeypatch.delenv("CUDA_PATH")
    monkeypatch.setattr(training, "BUNDLED", tmp_path / "none")
    training.settle("auto")
    assert "CUDA_PATH" not in os.environ, "a build without a copy of its own leaves CubeCL to look"
