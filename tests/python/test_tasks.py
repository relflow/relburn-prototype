"""Tasks, hidden inputs and dropped fields: relflow's masking, compared with relflow where it is fixed and by
distribution where it is drawn."""

import warnings
from collections import Counter

import numpy as np
import polars as pl
import pyarrow as pa
import pytest
import relflow as rf

warnings.filterwarnings("ignore")


def rows(count, seed=0):
    """Numbers, labels and flags at the root, and a list whose records mark what to hold out."""
    rng = np.random.default_rng(seed)

    def maybe(value, p=0.1):
        return None if rng.random() < p else value

    def reading():
        return {
            "a": maybe(float(rng.normal())),
            "kind": maybe(str(rng.choice(["p", "q", "r"]))),
            "ref": float(rng.normal()),
            "held": bool(rng.random() < 0.3),
        }

    return pa.Table.from_pylist(
        [
            {
                "x": maybe(float(rng.normal())),
                "y": maybe(float(rng.normal())),
                "c": maybe(str(rng.choice(["a", "b", "c", "d"]))),
                "b": maybe(bool(rng.random() < 0.5)),
                "hx": bool(rng.random() < 0.4),
                "hc": bool(rng.random() < 0.3),
                "s": maybe([maybe(reading(), 0.05) for _ in range(rng.integers(0, 5))]),
            }
            for _ in range(count)
        ]
    )


def model(**changes):
    fields = {"x": rf.Number(task=rf.reconstruct(rate=0.35)), "y": rf.Number(task=rf.reconstruct(rate=0.35))}
    return rf.Model(preset="small", width=32, **{**fields, **changes})


def numbers(count, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=count)
    return pa.table({"x": x, "y": 2 * x + rng.normal(scale=0.1, size=count), "held": rng.random(count) < 0.3})


def test_a_rate_draws_its_share_again_each_epoch_and_the_same_outside_training():
    built, table = model(), numbers(4000)
    first, again = (built.encode(table, strata="train", seed=1, epoch=0) for _ in range(2))
    later = built.encode(table, strata="train", seed=1, epoch=1)
    share = first["/x"].trainable.mean()
    # 4000 draws at 0.35 have a standard deviation of 0.0075.
    assert abs(share - 0.35) < 0.03, share
    assert (first["/x"].trainable == again["/x"].trainable).all()
    assert (first["/x"].trainable != later["/x"].trainable).any()
    # The two fields draw on their own.
    both = (first["/x"].trainable & first["/y"].trainable).mean()
    assert abs(both - 0.35**2) < 0.03, both
    assert (first["/x"].visible == ~first["/x"].trainable).all()
    validate = [built.encode(table, strata="validate", seed=1, epoch=epoch)["/x"].trainable for epoch in (0, 5)]
    assert (validate[0] == validate[1]).all() and abs(validate[0].mean() - 0.35) < 0.03
    predicted = built.encode(table)["/x"]
    assert not predicted.inferred.any() and predicted.visible.all()


def test_hiding_masks_inputs_only_while_training():
    built, table = model(x=rf.Number(hide=(0.5, "held"))), numbers(4000)
    hidden = built.encode(table, strata="train")["/x"]
    held = np.asarray(table["held"])
    assert not hidden.trainable.any() and hidden.present.all()
    assert not hidden.visible[held].any()
    assert abs(hidden.visible[~held].mean() - 0.5) < 0.04
    assert built.encode(table, strata="validate")["/x"].visible.all()


def test_a_query_is_answered_in_predictions_with_its_flag():
    built = model(y=rf.Number(task=rf.reconstruct(query="held")))
    table = numbers(512)
    built.fit(table, epochs=1, batch_size=64)
    predicted = built.predict(table)
    assert predicted.columns == ["y"]
    said = predicted["y"].struct
    assert said["inferred"].to_list() == table["held"].to_pylist()
    assert said["value"].dtype.is_float()


def test_embed_writes_what_the_model_makes_of_every_row():
    built, table = model(embed=True), numbers(64)
    built.fit(table, epochs=1, batch_size=32)
    written = built.predict(table)
    assert written.schema == {"embedding": pl.Array(pl.Float32, 32)}
    vectors = written["embedding"].to_numpy()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, rtol=1e-5)
    assert len(np.unique(vectors, axis=0)) == 64
    # A root reduced to several outputs has a vector for each.
    built = model(embed=True, outputs=3)
    built.fit(table, epochs=1, batch_size=32)
    written = built.predict(table)
    assert written.schema == {"embedding": pl.Array(pl.Float32, (3, 32))}
    np.testing.assert_allclose(np.linalg.norm(written["embedding"].to_numpy(), axis=2), 1, rtol=1e-5)


def test_embed_needs_its_column():
    built = rf.Model(x=rf.Number, embedding=rf.Number(predict=True), embed=True)
    built.fit(pa.table({"x": [1.0, 2.0], "embedding": [1.0, 2.0]}), steps=1)
    with pytest.raises(ValueError, match="writes a column called 'embedding'.*Rename the field"):
        built.predict(pa.table({"x": [1.0]}))


@pytest.mark.parametrize(
    ("declare", "error"),
    [
        (lambda: rf.reconstruct(span=2), "span: needs a rate"),
        (lambda: rf.reconstruct(rate=1.5), "reconstruct: rate: greater than 1"),
        (lambda: rf.reconstruct(rate="held"), 'reconstruct: rate: invalid type: string "held"'),
        (
            lambda: rf.Number(hide=True),
            "Number: hide: invalid type: expected a share of records or the path of a Boolean",
        ),
        (lambda: rf.Number(hide=1.0), "Number: hide: must be at least 0 and below 1, got 1"),
        (
            lambda: rf.Number(task="rate"),
            r"Number: task must be rf.reconstruct\(...\), rf.forecast\(...\), rf.contrast\(...\), several",
        ),
        (lambda: model(x=rf.Number(task=rf.reconstruct(fields=2))), "is for a branch, not for the leaf"),
        (lambda: model(x=rf.Number(task=rf.reconstruct(rate=0.5, span=2))), "is for a branch, not for the leaf"),
        (lambda: model(task=rf.reconstruct(rate=0.5, span=2)), "the model root is a singleton"),
        (lambda: model(z=rf.Number(predict=True, task=rf.reconstruct())), "both tasks claim the same answers"),
        (lambda: model(task=rf.reconstruct(rate=0.5, ignore="nothing")), "ignore names unknown direct child 'nothing'"),
    ],
)
def test_misplaced_tasks_are_refused(declare, error):
    with pytest.raises((TypeError, ValueError), match=error):
        declare()


def test_a_task_from_above_leaves_targets_and_text_alone():
    rows = {"x": [1.0, 2.0, 3.0, 4.0], "note": ["a b", "b c", "c a", "a"], "y": [1.0, 2.0, 3.0, 4.0]}
    table = pa.table(rows | {"s": [[{"a": 1.0, "late": True}]] * 4})

    def build(**settings):
        lines = rf.Branch(a=rf.Number, late=rf.Boolean(predict=True), length=2)
        fields = {"x": rf.Number, "note": rf.Text, "s": lines, "y": rf.Number(predict=True)}
        return rf.Model(width=16, fields=fields, **settings)

    built = build(task=rf.reconstruct(rate=0.5))
    assert built.objectives == ["/x", "/s/a", "/s/late", "/y"]
    assert [node.address for node in built.select(rf.get("reconstruct"))] == ["/x", "/s/a"]
    # Naming them too changes nothing.
    named = build(task=rf.reconstruct(rate=0.5, ignore=("note", "y")))
    assert named.objectives == built.objectives
    built.fit(table, steps=2, batch_size=2)
    masks = built.encode(table, strata="train", seed=0)
    assert not masks["/note"].trainable.any() and masks["/note"].visible.all()
    # So does a field added later.
    built.extend(rf.get("/"), review=rf.Text, z=rf.Number(predict=True), w=rf.Number)
    assert [node.address for node in built.select(rf.get("reconstruct"))] == ["/x", "/s/a", "/w"]


def test_text_can_be_hidden_but_not_asked_for():
    with pytest.raises(ValueError, match="'/note' has a task, but type 'text' cannot be predicted"):
        rf.Model(x=rf.Number, note=rf.Text(task=rf.reconstruct()))
    with pytest.raises(ValueError, match="'/note' is a target, but type 'text' cannot be predicted"):
        rf.Model(x=rf.Number, note=rf.Text(predict=True))
    table = pa.table({"x": [1.0, 2.0, 3.0, 4.0], "note": ["a b", "b c", "c a", "a"]})
    built = rf.Model(x=rf.Number, note=rf.Text(hide=0.5), task=rf.reconstruct(rate=0.5))
    built.fit(table, steps=2, batch_size=2)
    hidden = built.encode(table, strata="train", seed=0)["/note"]
    assert hidden.present.all() and not hidden.trainable.any()


def test_whole_numbers_are_shares_too():
    assert rf.reconstruct(rate=1) == rf.reconstruct(rate=1.0)
    plain, zero = (rf.Model(x=rf.Number(**more), y=rf.Number(predict=True)) for more in ({}, {"hide": 0, "ablate": 0}))
    assert plain.native.declaration == zero.native.declaration
    built = rf.Model(x=rf.Number(ablate=1), y=rf.Number(predict=True))
    assert not built.encode(numbers(16), strata="train")["/x"].present.any()


def test_a_step_on_several_devices_takes_what_any_batch_asks():
    # Each device's batch that asks nothing adds no gradient; the step still counts.
    table = pa.table({"x": np.arange(12.0), "y": np.arange(12.0), "held": [False, False, True, True] + [False] * 8})
    told = []
    built = rf.Model(preset="small", width=16, x=rf.Number(task=rf.reconstruct(query="held")), y=rf.Number)
    built.fit(table, epochs=1, batch_size=2, devices=2, shuffle=0, on_step=told.append)
    reports = built.history
    assert reports[-1]["steps"] == 3
    # Only the first step asked anything, so only it has a loss.
    assert ["loss/train" in step for step in told] == [True, False, False]


def test_a_run_with_tasks_resumes_bit_for_bit(tmp_path):
    train = labelled(120, seed=4)

    def build():
        return rf.Model(
            preset="small",
            width=16,
            x=rf.Number(task=rf.reconstruct(rate=0.4), hide=0.1),
            code=rf.Category(task=rf.reconstruct(query="held")),
            held=rf.Boolean,
            y=rf.Number(predict=True),
        )

    settings = {"epochs": 3, "batch_size": 8, "seed": 3, "learning_rate": 3e-3}
    for name, extra in (
        ("plain", {}),
        ("accumulated", {"jacobian": True, "accumulate": 2}),
        ("shared", {"jacobian": True, "devices": 2}),
    ):
        whole, cut, again = build(), build(), build()
        whole.fit(train, **settings, **extra)
        runs = rf.Checkpoint(path=tmp_path / name, every=3, resume=True)
        cut.fit(train, checkpoint=runs, steps=7, **settings, **extra)
        again.fit(train, checkpoint=runs, **settings, **extra)
        ours, theirs = again.weights(), whole.weights()
        assert [weight for weight in theirs if not np.array_equal(ours[weight], theirs[weight])] == [], name


def test_a_task_may_ignore_inactive_fields_and_indexes_as_in_relflow():
    class Visit(rf.Branch):
        when = rf.Index(source="at")
        cost = rf.Number

    built = rf.Model(
        x=rf.Number(active=False),
        y=rf.Number(predict=True),
        visits=Visit(hide=0.5, task=rf.reconstruct(rate=0.5, ignore="when")),
        hide=0.2,
        task=rf.reconstruct(rate=0.2, ignore=("x", "y")),
    )
    rows = [{"x": 1.0, "y": 2.0, "visits": [{"at": 1, "cost": 3.0}]}] * 4
    built._adopt(built.profile(pa.Table.from_pylist(rows)))
    # The model's task names x, so x cannot go, and nothing changes.
    declared = built.native.declaration
    with pytest.raises(ValueError, match="ignore names unknown direct child 'x'"):
        built.delete(rf.get("/x"))
    assert built.native.declaration == declared


def labelled(count, seed=0):
    """A number, a label that follows it, a flag that marks some rows, and a target that is twice it."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=count)
    codes = np.where(x > 0.5, "high", np.where(x < -0.5, "low", "mid"))
    return pa.table({"x": x, "code": codes, "held": rng.random(count) < 0.3, "y": 2 * x})


def test_training_tells_the_losses_of_the_fields_a_task_reconstructs():
    built = rf.Model(preset="small", width=16, x=rf.Number(task=rf.reconstruct(rate=0.5)), y=rf.Number(predict=True))
    assert built.objectives == ["/x", "/y"] and built.targets == ["/y"]
    told = []
    built.fit(labelled(128), epochs=1, batch_size=32, on_step=told.append)
    assert {".x/train.loss.state", ".x/train.loss.content", ".y/train.loss.content"} <= told[0].keys()


def test_validation_scores_a_reconstructed_field_where_its_query_chose():
    built = rf.Model(preset="small", width=16, x=rf.Number, code=rf.Category(task=rf.reconstruct(query="held")))
    table = labelled(600)
    built.fit(table, epochs=2, batch_size=32, learning_rate=3e-3)
    held = labelled(300, seed=1)
    found = built.validate(held, batch_size=64)
    chosen = np.asarray(held["held"])
    assert found[".code/validate.targets.known"] + found[".code/validate.targets.unavailable"] == chosen.sum()
    # A query draws nothing at random, so predictions hide and ask about the same values.
    said = built.predict(held)["code"].struct
    assert said["inferred"].to_list() == chosen.tolist()
    right = said["value"].to_numpy()[chosen] == np.asarray(held["code"])[chosen]
    assert found[".code/validate.accuracy.content"] == pytest.approx(right.mean())
    assert found[".code/validate.loss.content"] == found[".code/validate.nll.content"] > 0


def test_validation_hides_what_a_rate_draws_the_same_every_time_and_otherwise_in_tests():
    built = rf.Model(
        preset="small", width=16, x=rf.Number, code=rf.Category(task=rf.reconstruct(rate=0.35)), y=rf.Number
    )
    built.fit(labelled(600), epochs=2, batch_size=32, learning_rate=3e-3)
    held = labelled(400, seed=1)
    found = built.validate(held, batch_size=400)
    again = built.validate(held, batch_size=400)
    assert {k: v for k, v in again.items() if "throughput" not in k} == {
        k: v for k, v in found.items() if "throughput" not in k
    }
    # One batch draws as the first batch that encode draws.
    drawn = built.encode(held, strata="validate", seed=0)["/code"].trainable.sum()
    count = found[".code/validate.targets.known"] + found[".code/validate.targets.unavailable"]
    assert count == drawn and abs(count / 400 - 0.35) < 0.08
    tested = built.test(held, batch_size=400)
    assert tested[".code/test.targets.known"] + tested[".code/test.targets.unavailable"] == (
        built.encode(held, strata="test", seed=0)["/code"].trainable.sum()
    )
    other = built.validate(held, batch_size=400, seed=1)
    assert other[".code/validate.accuracy.all"] != found[".code/validate.accuracy.all"]


def test_a_target_is_measured_with_the_inputs_validation_hides():
    built = rf.Model(preset="small", width=32, x=rf.Number(task=rf.reconstruct(rate=0.5)), y=rf.Number(predict=True))
    table = labelled(2000)
    built.fit(table, epochs=4, batch_size=64, learning_rate=3e-3)
    held = labelled(500, seed=1)
    found = built.validate(held, batch_size=500)
    said = built.predict(held)["y"].struct["value"].to_numpy()
    seen = np.abs(said - np.asarray(held["y"])).mean()
    # Prediction reads every x, and validation hides half of them, as relflow's does.
    assert found[".y/validate.mae.content"] > 2 * seen


def test_labels_never_learned_leave_the_loss_of_labels_undefined():
    built = rf.Model(preset="small", width=16, x=rf.Number, code=rf.Category(task=rf.reconstruct(query="held")))
    built.fit(labelled(300), epochs=1, batch_size=32)
    held = labelled(100, seed=1)
    held = held.set_column(1, "code", pa.array(["never"] * 100))
    found = built.validate(held)
    assert found[".code/validate.targets.known"] == 0 and found[".code/validate.accuracy.all"] == 0
    for key in ("accuracy.content", "loss.content", "nll.content"):
        assert np.isnan(found[f".code/validate.{key}"])


def test_tasks_and_hidden_inputs_are_attributes_to_select_and_change():
    built = rf.Model(
        preset="small", width=16, x=rf.Number(task=rf.reconstruct(rate=0.5)), y=rf.Number(predict=True), hide=0.1
    )
    assert [node.address for node in built.select(rf.get("reconstruct"))] == ["/x"]
    assert [node.address for node in built.select(rf.get("task").is_not_null())] == ["/x"]
    root, x = built.select(rf.get("address").is_in(("/", "/x")))
    assert (root.hide, root.embed, x.task, x.ablate) == (0.1, False, rf.reconstruct(rate=0.5), 0.0)
    built.update(rf.get("/y"), hide=(0.2, "held"))
    assert built.select(rf.get("/y"))[0].hide == (0.2, "held")
    # relflow's checks of each value, and of where it may sit. A refused change leaves the model as it was.
    before = built.native.declaration
    for change, error in (
        ({"hide": 2}, "/y: hide: must be at least 0 and below 1, got 2"),
        ({"task": "reconstruct"}, "/y: task must be rf.reconstruct"),
        ({"embed": True}, "writes only the model's own representation"),
    ):
        with pytest.raises((TypeError, ValueError), match=error):
            built.update(rf.get("/y"), **change)
    with pytest.raises(ValueError, match="ablate applies to a leaf or child branch"):
        built.update(rf.get("/"), ablate=0.1)
    with pytest.raises(ValueError, match="both tasks claim the same answers"):
        built.update(rf.get("/y"), task=rf.reconstruct())
    assert built.native.declaration == before


def test_a_task_added_to_a_trained_model_learns_a_new_decoder_and_changes_no_prediction():
    built = rf.Model(preset="small", width=16, x=rf.Number, y=rf.Number(predict=True))
    table = labelled(400)
    built.fit(table, epochs=1, batch_size=32)
    before, weights = built.predict(table), built.weights()
    built.update(rf.get("/x"), task=rf.reconstruct(rate=0.5))
    assert built.objectives == ["/x", "/y"]
    # A task that draws at random does nothing to predictions, and every weight is kept.
    assert built.predict(table).equals(before)
    kept = built.weights()
    assert all(np.array_equal(kept[name], values) for name, values in weights.items())
    assert any(name.startswith("/x.") and name not in weights for name in kept)
    built.fit(table, epochs=1, batch_size=32)
    assert ".x/validate.mae.content" in built.validate(table)
    # Taking it away again leaves only the target.
    built.update(rf.get("/x"), task=None)
    assert built.objectives == ["/y"] and not built.select(rf.get("reconstruct"))


def test_extend_reset_and_delete_keep_tasks_as_relflow_does():
    built = rf.Model(preset="small", width=16, x=rf.Number, y=rf.Number(predict=True), hide=0.2)
    table = labelled(300)
    built.fit(table, epochs=1, batch_size=32)
    built.extend(rf.get("/"), code=rf.Category(task=rf.reconstruct(query="held")))
    assert built.objectives == ["/y", "/code"]
    built.fit(table, epochs=1, batch_size=32)
    assert built.predict(table)["code"].struct["inferred"].to_list() == table["held"].to_pylist()
    before = built.weights()
    built.reset(rf.get("/code"))
    after = built.weights()
    changed = {name for name in before if not np.array_equal(before[name], after[name])}
    # Nothing else reads labels, so the table of them starts over with the field.
    assert "label" in changed and all(name.startswith(("/code.", "label")) for name in changed)
    assert built.select(rf.get("/code"))[0].task == rf.reconstruct(query="held")
    # A field turned off leaves the tasks that reached it.
    built.update(rf.get("/code"), active=False)
    assert built.objectives == ["/y"]


# Labels of three training batches, a flag that asks for some of them, and how a Set holds them.
ADMITTED = [
    (["b", "a", None, "b", "c", "a"], [True, False, False, True, False, False]),
    (["d", "a", "e", "b", "f"], [False] * 5),
    (["g", "h", "a", "i"], [False, True, False, True]),
]


def test_a_vocabulary_grows_under_tasks_and_jacobian_descent_on_two_devices():
    # The profile reads the first 8 rows. The other labels come as batches train, in order, so with no
    # shuffling the vocabulary a run grows is the one encoding its rows for training makes, and every value
    # counts once when profiled and once an epoch, hidden or not.
    rng = np.random.default_rng(5)
    codes = [str(code) for code in rng.choice([f"c{at}" for at in range(40)], size=96)]
    table = pa.table({"x": rng.normal(size=96), "code": codes, "held": rng.random(96) < 0.3, "y": rng.normal(size=96)})

    def build():
        return rf.Model(
            preset="small",
            width=16,
            x=rf.Number(task=rf.reconstruct(rate=0.3)),
            code=rf.Category(task=rf.reconstruct(query="held")),
            y=rf.Number(predict=True),
        )

    trained, encoded = build(), build()
    trained._adopt(trained.profile(rf.Data(table, sample=8)))
    trained.fit(table, epochs=2, batch_size=8, shuffle=0, jacobian=True, devices=2, seed=2)
    reports = trained.history
    encoded._adopt(encoded.profile(rf.Data(table, sample=8)))
    encoded.encode(table, strata="train")
    assert reports[-1]["steps"] == 12

    def counts(model):
        learned = model.profiled.learned("/code")
        return dict(zip(learned["labels"], learned["counts"], strict=True))

    assert list(counts(trained)) == list(counts(encoded))
    profiled, once = Counter(codes[:8]), Counter(codes)
    assert len(counts(trained)) == len(once) > len(profiled)
    assert counts(encoded) == {label: profiled[label] + count for label, count in once.items()}
    assert counts(trained) == {label: profiled[label] + 2 * count for label, count in once.items()}
    assert all(np.isfinite(values).all() for values in trained.weights().values())
