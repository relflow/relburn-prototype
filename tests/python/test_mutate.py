"""Changing a model, trained or not: relflow's selection, rules and messages, and what is kept."""

import json

import numpy as np
import pytest
import relflow as rf

OFFSETS = (-0.75, -0.25, 0.25, 0.75)


class Small(rf.Model):
    x = rf.Number
    code = rf.Category(unknown=0.0)
    y = rf.Number(predict=True)


class Order(rf.Branch):
    amount = rf.Number
    late = rf.Boolean(predict=True)


class Nested(rf.Model):
    x = rf.Number
    orders = Order(length=3)
    y = rf.Number(predict=True)


def rows(count, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        x, code = float(rng.uniform(-1, 1)), int(rng.integers(4))
        yield {"x": x, "code": f"code-{code}", "y": x + OFFSETS[code], "w": 2 * x}


def nested(count, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        orders = [
            {"amount": float(rng.normal()), "late": bool(rng.random() < 0.5), "gift": bool(rng.random() < 0.5)}
            for _ in range(rng.integers(0, 4))
        ]
        yield {"x": float(rng.normal()), "orders": orders, "y": float(rng.normal())}


@pytest.fixture
def trained():
    model = Small(preset="small", width=32, heads=4)
    model.fit(lambda: rows(512, 1), epochs=1, steps=30, batch_size=64)
    return model


@pytest.fixture
def tree():
    return Nested(preset="small", width=16, heads=2)


def guess(model, data, target="y"):
    return model.predict(list(data))[target].struct["value"].to_numpy()


HIDDEN = [{"x": row["x"], "code": row["code"]} for row in rows(64, 3)]


def weights_equal(one, other):
    return one.keys() == other.keys() and all(np.array_equal(one[name], other[name]) for name in one)


# Selection


def test_select_walks_the_record_root_first(tree):
    assert [node.address for node in tree.select()] == ["/", "/x", "/orders", "/orders/amount", "/orders/late", "/y"]
    assert tree.select(include_root=False)[0].address == "/x"
    late = tree.select(rf.get("address") == "/orders/late")[0]
    assert (late.parent.address, late.name, late.type, late.predict) == ("/orders", "late", "boolean", True)
    assert [node.address for node in late.ancestors] == ["/", "/orders"]
    assert rf.get("ancestors").get(late) == ("/", "/orders")
    assert rf.get("parent").get(tree.select(rf.get("address") == "/x")[0]) == "/"
    assert [node.address for node in tree.select(rf.get("predict"))] == ["/orders/late", "/y"]
    assert [node.address for node in tree.select(~rf.get("predict"), include_root=False)] == [
        "/x",
        "/orders",
        "/orders/amount",
    ]


def test_predicates_compose(tree):
    picked = tree.select(rf.get("type").is_in(["number", "boolean"]) & ~rf.get("predict"))
    assert [node.address for node in picked] == ["/x", "/orders/amount"]
    picked = tree.select(rf.get("address").matches("^/orders/") | rf.predicate(lambda node: node.name == "y"))
    assert [node.address for node in picked] == ["/orders/amount", "/orders/late", "/y"]
    assert [node.address for node in tree.select(rf.get("length").exists())] == ["/", "/orders"]
    assert [node.address for node in tree.select(rf.get("length") == 3)] == ["/orders"]
    assert [node.address for node in tree.select(rf.get("children").contains("/orders/late"))] == ["/orders"]
    assert tree.select(rf.get("bogus") == 1) == []
    assert [node.address for node in tree.select(rf.get("name").is_null())] == ["/"]


def test_selectors_say_how_to_use_them(tree):
    with pytest.raises(TypeError, match=r"Use ~rf.get\(\.\.\.\) for negated predicates"):
        tree.select(not rf.get("predict"))
    with pytest.raises(TypeError, match=r"get\('name'\) selects boolean attributes, but node '/x' has str 'x'"):
        tree.select(rf.get("name"))
    with pytest.raises(TypeError, match=r"node predicates must be rf.get\(\.\.\.\)"):
        tree.select(3)


def test_an_address_picks_its_node(tree):
    assert [node.address for node in tree.select(rf.get("/orders/late"))] == ["/orders/late"]
    assert [node.address for node in tree.select(rf.get("/x") | rf.get("/y"))] == ["/x", "/y"]
    assert [node.address for node in tree.select(~rf.get("/orders") & rf.get("children").exists())][:2] == ["/", "/x"]
    assert tree["orders/late"].address == tree["/orders/late"].address == tree["orders"]["late"].address
    assert (tree["orders"].length, tree["y"].predict, tree["/"].type) == (3, True, "branch")
    with pytest.raises(TypeError, match="nothing to compare"):
        tree.select(rf.get("/x") == 3)


def test_an_address_no_node_has_is_refused(tree):
    near = r"there is no field at '/orders/lat'. Did you mean '/orders/late'\?"
    with pytest.raises(KeyError, match=near):
        tree["orders/lat"]
    with pytest.raises(KeyError, match=near):
        tree["orders"]["lat"]
    for wrong in (
        rf.get("/orders/lat"),
        rf.get("address") == "/orders/lat",
        rf.get("address").is_in(["/x", "/orders/lat"]),
        ~rf.get("/orders/lat"),
        rf.get("/x") | rf.get("/orders/lat"),
    ):
        for change in (tree.select, tree.delete, tree.reset, lambda pick: tree.update(pick, nullable=False)):
            with pytest.raises(KeyError, match=near):
                change(wrong)
    # A model is no sequence of its fields.
    with pytest.raises(TypeError):
        "x" in tree  # noqa: B015


# Rules and messages, as relflow has them


def test_update_follows_relflows_rules(tree):
    with pytest.raises(ValueError, match="update requires at least one field value"):
        tree.update(rf.get("/x"))
    with pytest.raises(ValueError, match="update matched no nodes"):
        tree.update(rf.get("type") == "text", nullable=False)
    with pytest.raises(AttributeError, match=r"^/x has no attribute\(s\): \['bogus'\]$"):
        tree.update(rf.get("/x"), bogus=1)
    with pytest.raises(AttributeError, match=r"selected schema nodes have no attribute\(s\): \['bogus'\]"):
        tree.update(rf.get("/x"), strict=False, bogus=1)
    with pytest.raises(AttributeError, match=r"^/orders has no attribute\(s\): \['active'\]$"):
        tree.update(rf.get("/orders"), active=False)
    with pytest.raises(ValueError, match="model root must remain a singleton with length=1 and overflow='error'"):
        tree.update(rf.get("/"), length=2)
    with pytest.raises(ValueError, match="a field's type cannot change"):
        tree.update(rf.get("/x"), type="category")
    tree.update((rf.get("type") == "number") | rf.get("/orders"), strict=False, nullable=False, length=5)
    assert {node.address: node.nullable for node in tree.select(rf.get("nullable").exists())}["/y"] is False
    assert tree.select(rf.get("/orders"))[0].length == 5
    tree.update(rf.get("/x"), name="z", description="renamed")
    assert [node.name for node in tree.select(rf.get("description") == "renamed")] == ["z"]


def test_extend_follows_relflows_rules(tree):
    with pytest.raises(ValueError, match="extend requires at least one schema field"):
        tree.extend(rf.get("/"))
    with pytest.raises(ValueError, match=r"duplicate field name\(s\): \['x'\]"):
        tree.extend(rf.get("/"), x=rf.Number)
    with pytest.raises(ValueError, match=r"duplicate field name\(s\): \['w'\]"):
        tree.extend(rf.get("/"), fields={"w": rf.Number}, w=rf.Number)
    with pytest.raises(ValueError, match="extend requires exactly one matching branch node, found 0"):
        tree.extend(rf.get("/x"), w=rf.Number)
    with pytest.raises(ValueError, match="extend requires exactly one matching branch node, found 2"):
        tree.extend(rf.get("type") == "branch", w=rf.Number)
    tree.extend(rf.get("/orders"), fields={"gift": rf.Boolean}, kind=rf.Category)
    assert [node.address for node in tree.select(rf.get("parent") == "/orders")][-2:] == [
        "/orders/gift",
        "/orders/kind",
    ]


def test_delete_follows_relflows_rules(tree):
    with pytest.raises(ValueError, match="delete requires at least one predicate"):
        tree.delete()
    with pytest.raises(ValueError, match="delete matched no nodes"):
        tree.delete(rf.get("type") == "text")
    with pytest.raises(ValueError, match="delete cannot remove the root branch"):
        tree.delete(rf.get("/"), include_root=True)
    with pytest.raises(ValueError, match="delete would remove every request"):
        tree.delete(rf.get("type") != "branch")
    with pytest.raises(ValueError, match="delete would leave branch '/orders' without request descendants"):
        tree.delete(rf.get("parent") == "/orders")
    tree.delete(rf.get("/orders"))
    assert [node.address for node in tree.select()] == ["/", "/x", "/y"]


def test_reset_follows_relflows_rules(tree):
    with pytest.raises(ValueError, match="reset matched no nodes"):
        tree.reset(rf.get("type") == "text")
    with pytest.raises(ValueError, match="reset matched no nodes"):
        tree.reset(rf.get("/"), include_root=False)


def test_override_puts_back_what_it_changed(tree):
    with tree.override(rf.get("/x"), nullable=False, description="for now"):
        assert tree.select(rf.get("/x"))[0].nullable is False
    after = tree.select(rf.get("/x"))[0]
    assert (after.nullable, after.description) == (True, None)
    with pytest.raises(KeyError), tree.override(rf.get("/x"), active=False):
        raise KeyError
    assert tree.select(rf.get("/x"))[0].active


def test_changes_wait_for_training_to_finish(trained):
    seen = []

    def report(row):
        with pytest.raises(
            RuntimeError, match=r"model.update\(\.\.\.\) cannot run while the model is in an active loop: train"
        ):
            trained.update(rf.get("/x"), description="later")
        seen.append(row)

    trained.fit(lambda: rows(64, 1), epochs=1, steps=1, batch_size=64, on_epoch=report)
    assert seen


# What is kept


def test_changes_that_touch_no_weight_keep_predictions(trained):
    before, weights = guess(trained, HIDDEN), trained.weights()
    trained.update(rf.get("/x"), description="notes")
    trained.extend(rf.get("/"), unused=rf.Number(active=False))
    assert "unused: number, inactive" in repr(trained)
    trained.delete(rf.get("/unused"))
    trained.update(rf.get("/x"), source="renamed")
    renamed = [{"renamed": row["x"], "code": row["code"]} for row in HIDDEN]
    assert np.array_equal(guess(trained, renamed), before)
    trained.update(rf.get("/x"), source=None)
    assert np.array_equal(guess(trained, HIDDEN), before)
    assert weights_equal(trained.weights(), weights)


def test_an_inactive_leaf_keeps_what_it_learned(trained, tmp_path):
    before, weights = guess(trained, HIDDEN), trained.weights()
    statistics = trained.profiled.table().to_dicts()
    trained.update(rf.get("/x"), active=False)
    assert not np.array_equal(guess(trained, HIDDEN), before)
    kept = json.loads(trained.native.kept())
    assert list(kept["leaves"]) == ["/x"]
    assert weights_equal(trained.weights(), weights)
    trained.save(tmp_path / "off.rf")
    loaded = rf.load(tmp_path / "off.rf")
    assert loaded.native.kept() == trained.native.kept()
    assert weights_equal(loaded.weights(), weights)
    for model in (trained, loaded):
        model.update(rf.get("/x"), active=True)
        assert np.array_equal(guess(model, HIDDEN), before)
        assert model.profiled.table().to_dicts() == statistics


def test_override_reads_without_a_leaf_for_a_while(trained):
    before = guess(trained, HIDDEN)
    with trained.override(rf.get("/code"), active=False):
        assert not np.array_equal(guess(trained, HIDDEN), before)
    assert np.array_equal(guess(trained, HIDDEN), before)


def test_a_target_turned_input_keeps_its_input_weights_only(trained):
    weights = trained.weights()
    trained.update(rf.get("/y"), predict=False)
    trained.extend(rf.get("/"), w=rf.Number(predict=True))
    names = trained.weights().keys()
    assert {name for name in weights if name.startswith("/y.") and name not in names} == {
        name for name in weights if name.startswith(("/y.decode", "/y.head"))
    }
    trained.update(rf.get("/y"), predict=True)
    assert all(
        np.array_equal(trained.weights()[name], weights[name]) for name in weights if name.startswith("/y.embed")
    )


def test_new_fields_are_measured_when_training_starts(trained, tmp_path):
    before = guess(trained, HIDDEN)
    trained.extend(rf.get("/"), w=rf.Number(predict=True))
    unmeasured = {row["field"]: row for row in trained.profiled.table().to_dicts()}["/w"]
    assert (unmeasured["valued"], json.loads(unmeasured["learned"])["raw"]["count"]) == (0, 0)
    # A hidden target leaves what the model reads alone.
    assert np.allclose(guess(trained, HIDDEN), before, atol=1e-6)
    trained.save(tmp_path / "fresh.rf")
    assert rf.load(tmp_path / "fresh.rf").native.kept() == trained.native.kept()
    old = {name: values for name, values in trained.weights().items() if not name.startswith("/w.")}
    # One step that moves nothing: the old weights reach training as they were.
    trained.fit(lambda: rows(512, 1), epochs=1, steps=1, batch_size=64, learning_rate=0.0, weight_decay=0.0)
    measured = {row["field"]: row for row in trained.profiled.table().to_dicts()}["/w"]
    assert json.loads(measured["learned"])["raw"]["count"] == 512
    now = trained.weights()
    assert all(np.allclose(now[name], old[name], atol=1e-6) for name in old)
    trained.fit(lambda: rows(512, 1), epochs=4, batch_size=64, learning_rate=3e-3, average=0.9)
    w = guess(trained, HIDDEN, "w")
    assert np.abs(w - 2 * np.array([row["x"] for row in HIDDEN])).mean() < 0.2


def test_reset_starts_a_node_over(trained):
    weights = trained.weights()
    trained.reset(rf.get("/code"))
    now = trained.weights()
    # No other field reads the table of labels, so that starts over too.
    assert all(np.array_equal(now[name], weights[name]) for name in weights if not name.startswith(("/code.", "label")))
    assert not np.array_equal(now["label"], weights["label"])
    trained.fit(lambda: rows(512, 1), epochs=1, steps=1, batch_size=64)
    learned = {row["field"]: row for row in trained.profiled.table().to_dicts()}["/code"]
    assert learned["valued"] == 512


def test_fields_that_come_and_go_find_the_labels_the_model_knows(trained, tmp_path):
    """The table of labels is the model's: one row for each label, whichever fields read it."""
    still = {"epochs": 1, "steps": 1, "batch_size": 64, "learning_rate": 0.0, "weight_decay": 0.0}
    labels, table = trained.profiled.learned("/code")["labels"], trained.weights()["label"]
    assert table.shape == (4, 32)

    # A field with the same labels and two of its own reads the rows there are, and the table grows for the others.
    def with_more(count, seed):
        for at, row in enumerate(rows(count, seed)):
            yield row | {"other": [row["code"], "new", "newer"][at % 3]}

    trained.extend(rf.get("/"), other=rf.Category)
    trained.fit(lambda: with_more(512, 1), **still)
    now = trained.weights()["label"]
    assert now.shape == (8, 32) and np.array_equal(now[:4], table)
    assert now[4:].all(), "a new label starts from a draw, and so does the room to spare"
    assert trained.profiled.learned("/code")["labels"] == labels
    assert set(trained.profiled.learned("/other")["labels"]) == {*labels, "new", "newer"}

    # One of them starting over leaves what the other reads.
    data = list(with_more(64, 2))
    before = guess(trained, data)
    trained.reset(rf.get("/other"))
    assert np.array_equal(trained.weights()["label"], now)
    trained.delete(rf.get("/other"))
    assert np.array_equal(trained.weights()["label"], now)

    # With no field left to read it, it waits for one that is off, in a file too, and goes with the last one.
    before = guess(trained, data)
    trained.update(rf.get("/code"), active=False)
    trained.save(tmp_path / "off.rf")
    for model in (trained, rf.load(tmp_path / "off.rf")):
        assert np.array_equal(model.weights()["label"], now)
        model.update(rf.get("/code"), active=True)
        assert np.array_equal(guess(model, data), before)
        model.delete(rf.get("/code"))
        assert "label" not in model.weights()


def test_an_inactive_text_keeps_the_wordpieces_no_other_field_reads(tmp_path):
    said = [{"note": note, "y": float(len(note))} for note in ("a short note", "a much longer note", "hello")]
    model = rf.Model(width=16, heads=2, note=rf.Text, x=rf.Number(source="y"), y=rf.Number(predict=True))
    model.fit(said, steps=2)
    before, weights = guess(model, said), model.weights()
    model.update(rf.get("/note"), active=False)
    assert weights_equal(model.weights(), weights)
    model.save(tmp_path / "off.rf")
    for own in (model, rf.load(tmp_path / "off.rf")):
        own.update(rf.get("/note"), active=True)
        assert np.array_equal(guess(own, said), before)


def test_an_untrained_model_takes_any_change(tree):
    tree.extend(rf.get("/orders"), gift=rf.Boolean)
    tree.update(rf.get("/orders/late"), active=False)
    tree.fit(lambda: nested(256), epochs=1, steps=2, batch_size=32)
    tree.update(rf.get("/orders/late"), active=True)
    tree.fit(lambda: nested(256), epochs=1, steps=1, batch_size=32)


def test_an_extended_branch_keeps_the_rest(tree, tmp_path):
    tree.fit(lambda: nested(256), epochs=1, steps=4, batch_size=32)
    weights = tree.weights()
    tree.extend(rf.get("/"), items=Order(length=2, fields={"amount": rf.Number}))
    tree.save(tmp_path / "grown.rf")
    loaded = rf.load(tmp_path / "grown.rf")
    loaded.extend(rf.get("/"), more=Order(length=2))
    now = tree.weights()
    assert all(np.array_equal(now[name], weights[name]) for name in weights)


def test_a_seed_repeats_the_weights_that_changes_draw(trained, tmp_path):
    path = trained.save(tmp_path / "small.rf")

    def grown(seed):
        rf.seed(seed)
        model = rf.load(path)
        model.extend(rf.get("/"), w=rf.Number(predict=True))
        model.reset(rf.get("/code"))
        return model.weights()

    one = grown(7)
    assert weights_equal(one, grown(7))
    assert not weights_equal(one, grown(8))
    with pytest.raises(ValueError, match="seed"):
        rf.seed(-1)


def test_a_setting_changes_nothing_beside_it(tree):
    def shape(node):
        return (node.layers, node.outputs, node.heads, node.mixer, node.reducer)

    # What the small preset gives a branch, but for what is said.
    assert shape(tree["orders"]) == (1, 4, 4, "transformer", "attention")
    grown = Nested(preset="small", width=16, layers=3)
    assert shape(grown["/"]) == (3, 1, 4, "transformer", "attention")
    tree.update(rf.get("/orders"), outputs=8)
    assert shape(tree["orders"]) == (1, 8, 4, "transformer", "attention")
    tree.update(rf.get("/orders"), layers=2, heads=2)
    assert shape(tree["orders"]) == (2, 8, 2, "transformer", "attention")
    # 0 layers is no mixer. Settings that need each other change together, in any order.
    tree.update(rf.get("/orders"), layers=0)
    assert shape(tree["orders"]) == (0, 8, 2, "transformer", "attention")
    with tree.override(rf.get("/orders"), reducer="mean"):
        assert shape(tree["orders"]) == (0, 1, 2, "transformer", "mean")
    assert shape(tree["orders"]) == (0, 8, 2, "transformer", "attention")
    tree.update(rf.get("/orders"), reducer="mean")
    tree.update(rf.get("/orders"), outputs=3, reducer="attention")
    assert shape(tree["orders"]) == (0, 3, 2, "transformer", "attention")
    with pytest.raises(ValueError, match="/orders: outputs: must be 1 for reducer='mean'"):
        tree.update(rf.get("/orders"), reducer="mean", outputs=3)
    with pytest.raises(TypeError, match="/orders: heads: invalid type: null"):
        tree.update(rf.get("/orders"), heads=None)


def test_more_layers_keep_what_the_first_ones_learned(trained):
    weights = trained.weights()
    trained.update(rf.get("/"), layers=3)
    now = trained.weights()
    assert all(np.array_equal(now[name], values) for name, values in weights.items())
    assert {name.split(".")[2] for name in now if name.startswith("/.mixer.")} == {"0", "1", "2"}
