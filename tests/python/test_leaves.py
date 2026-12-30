"""Fields built from what their types say of themselves in Rust: one declaration, checked in one place."""

import dataclasses
import datetime
import functools
import inspect
import json
import math

import numpy as np
import pyarrow as pa
import pytest
import relflow as rf
from relflow import generate, leaves, native, settings


def test_every_type_registered_in_rust_has_a_field_class():
    described = {kind for kind in json.loads(native.describe()) if ":" not in kind}
    assert described == set(leaves.DESCRIPTIONS)
    for kind in described:
        field = getattr(rf, leaves.class_name(kind))
        assert field.kind == kind
        assert field.__module__ == "relflow.leaves"
        assert field.__doc__.strip(), f"{kind} has no doc"


def test_a_class_carries_its_options_forms_and_defaults():
    options = {item.name: item for item in dataclasses.fields(rf.Category)}
    assert "labels" not in options, "relflow learns every label it is trained on"
    assert options["unknown"].default == 0.01, "a float32 default reads as written"
    assert options["top"].default == 0
    assert "Args:" in rf.Category.__doc__ and "top: Also predict" in rf.Category.__doc__


def test_the_stub_for_editors_is_up_to_date():
    with open(generate.STUB, encoding="utf-8") as stub:
        assert stub.read() == generate.written(leaves.DESCRIPTIONS), "run: python -m relflow.generate"


@pytest.mark.parametrize(
    ("given", "keywords"),
    [
        (lambda: rf.Enum("low", "high"), lambda: rf.Enum(values=("low", "high"))),
        (lambda: rf.Period("day_of_week", "hour_of_day"), lambda: rf.Period(parts=("day_of_week", "hour_of_day"))),
        (lambda: rf.Group(8), lambda: rf.Group(groups=8)),
    ],
)
def test_an_option_may_be_given_in_order(given, keywords):
    assert given().options() == keywords().options()


@pytest.mark.parametrize("twice", [lambda: rf.Enum("a", values=("b",)), lambda: rf.Group(2, 3)])
def test_an_option_in_order_is_given_once(twice):
    with pytest.raises(TypeError, match="once: in order, or as"):
        twice()


@pytest.mark.parametrize(
    "field", [rf.Text, rf.Hash, functools.partial(rf.Group, 8), functools.partial(rf.Period, "hour_of_day")]
)
def test_what_is_only_read_cannot_be_predicted_or_reconstructed(field):
    with pytest.raises(
        ValueError, match="'/seen' is a target, but type '[a-z]+' cannot be predicted. Drop predict=True"
    ):
        rf.Model(seen=field(predict=True), y=rf.Boolean)
    with pytest.raises(ValueError, match="'/seen' has a task, but type '[a-z]+' cannot be predicted"):
        rf.Model(seen=field(task=rf.reconstruct(rate=0.5)), y=rf.Boolean(predict=True))


def test_an_option_must_be_known_and_given_when_it_has_no_default():
    with pytest.raises(TypeError, match="size"):
        rf.Vector()
    with pytest.raises(TypeError, match="colour"):
        rf.Hash(colour="red")


@pytest.mark.parametrize(
    ("declare", "refusal"),
    [
        (lambda: rf.Vector(size=0), "Vector: size: lower than 1, got 0"),
        (lambda: rf.Enum("a", "a"), "unique"),
        (lambda: rf.Enum("a", 1), "one scalar type"),
        (lambda: rf.Category(unknown=2.0), "Category: unknown: must be below 1, got 2.0"),
        (lambda: rf.Enum("a", unknown=2.0), "Enum: unknown: greater than 1"),
        (lambda: rf.Category(top=-1), "Category: top: invalid value: integer `-1`"),
        (lambda: rf.Period("day_of_weak"), "did you mean 'day_of_week'"),
        (lambda: rf.Period("DayOfWeek", "day-of-week"), "unique"),
        (lambda: rf.Category(unknown=math.nan), "Category: unknown must be a finite number, got nan"),
        (lambda: rf.Vector(size=2, objective="l3"), "Vector: objective: unknown variant `l3`, expected `l1` or `l2`"),
        (lambda: rf.Boolean(threshold=1.5), "threshold must be from 0 to 1, got 1.5"),
        (lambda: rf.Boolean(threshold=[0.5, -0.1]), "threshold must be from 0 to 1, got -0.1"),
        (lambda: rf.Boolean(threshold=[]), "empty list"),
    ],
)
def test_rust_checks_options_when_a_field_is_declared(declare, refusal):
    with pytest.raises(ValueError, match=refusal):
        declare()


@pytest.mark.parametrize(
    ("declare", "refusal"),
    [
        (lambda: rf.Category(unknown="x"), 'Category: unknown: invalid type: string "x"'),
        (lambda: rf.Category(unknown=True), "Category: unknown: invalid type: boolean `true`"),
        (lambda: rf.Category(top=2.0), "Category: top: invalid type: floating point `2.0`"),
        (lambda: rf.Category(unknown=object()), "Category: unknown cannot be <object"),
        (lambda: rf.Number(predict="yes"), 'Number: predict: invalid type: string "yes", expected a boolean'),
        (lambda: rf.Number(source=3), "Number: source: invalid type: integer `3`, expected a string"),
        (lambda: rf.Branch(a=rf.Number, length="4"), 'Branch: length: invalid type: string "4"'),
        (lambda: rf.Branch(a=rf.Number, outputs=1.5), "Branch: outputs: invalid type: floating point `1.5`"),
        (lambda: rf.presets.Shape(heads=None), "Shape: heads: invalid type: null"),
        (
            lambda: rf.Branch(outputs=rf.Number),
            "outputs is a setting. Declare a field of that name as fields={'outputs'",
        ),
        (lambda: rf.Index(source=1), "Index: source: invalid type: integer `1`, expected a string"),
    ],
)
def test_a_setting_of_a_wrong_kind_is_a_type_error(declare, refusal):
    with pytest.raises(TypeError, match=refusal):
        declare()


@pytest.mark.parametrize(
    ("declare", "refusal"),
    [
        (
            lambda: rf.Branch(a=rf.Number, overflow="middle"),
            "Branch: overflow: unknown variant `middle`, expected one of `tail`, `head`, `error`",
        ),
        (lambda: rf.Branch(a=rf.Number, dropout=1), "Branch: dropout: must be below 1"),
        (
            lambda: rf.Index(granularity="hour"),
            "Index: granularity: unknown variant `hour`, expected one of `seconds`, `minutes`, `hours`",
        ),
        (lambda: rf.Branch(a=rf.Number, layers=-1), "Branch: layers: invalid value: integer `-1`"),
        (
            lambda: rf.Branch(a=rf.Number, reducer="meen"),
            "Branch: reducer: unknown variant `meen`, expected `attention` or `mean`",
        ),
        (lambda: rf.Branch(a=rf.Number, reducer="mean", outputs=4), "outputs: must be 1 for reducer='mean', got 4"),
        (lambda: rf.Model(a=rf.Number, width=0), "Model: width: lower than 1"),
        (
            lambda: rf.Model(a=rf.Number, y=rf.Number(predict=True), heads=3),
            "heads=3, which does not divide the model width",
        ),
        (lambda: rf.presets.Training(average=1.0), "Training: average: must be below 1"),
        (lambda: rf.presets.Decoder(heads=0), "Decoder: heads: lower than 1"),
    ],
)
def test_how_a_record_computes_is_checked_where_it_is_declared(declare, refusal):
    with pytest.raises(ValueError, match=refusal):
        declare()


@pytest.mark.parametrize(("takes", "group"), [(rf.Model.fit, "training"), (rf.Branch, "shape"), (rf.Model, "shape")])
def test_a_method_takes_every_setting_that_rust_declares(takes, group):
    """What is written by hand of a group of settings: the signatures that take them one by one, and their docs."""
    described = settings.DESCRIPTIONS[group]["properties"]
    taken = inspect.signature(takes).parameters
    own = {name for name in described if name in taken}
    # Only the records of a list have an order to be causal in.
    assert own == set(described) - ({"causal"} if takes is rf.Model else set())
    doc = inspect.getdoc(takes) if takes is rf.Model.fit else inspect.getdoc(takes.__init__)
    for name in own:
        assert taken[name].default in (None, described[name]["default"]), name
        assert f"{name}: " in doc, name


def test_numbers_of_numpy_are_numbers():
    field = rf.Category(unknown=np.float32(0.25), top=np.int64(2))
    assert field.options() == rf.Category(unknown=0.25, top=2).options()


def test_other_defaults_are_a_partial_and_a_type_of_ones_own_is_refused():
    Money = functools.partial(rf.Number, objective="huber")

    class Order(rf.Branch):
        price = Money
        tax = Money(source="vat")

    class Shop(rf.Model):
        orders = Order(length=4)
        spend = Money(predict=True)

    assert Shop()["orders/price"].objective == Shop()["spend"].objective == "huber"
    assert Shop()["orders/tax"].source == ("vat",)
    with pytest.raises(TypeError, match="'Euro' cannot subclass rf.Number.*functools.partial\\(rf.Number"):
        type("Euro", (rf.Number,), {})


def test_declarations_print_as_they_were_made():
    class Order(rf.Branch):
        placed = rf.Index(granularity="hours")
        amount = rf.Number(objective="huber")

    assert repr(rf.Number()) == "Number()"
    assert repr(rf.Enum("low", "high", predict=True)) == "Enum(predict=True, values=('low', 'high'))"
    said = "Order(placed=Index(granularity='hours'), amount=Number(objective='huber'), length=8, heads=2)"
    assert repr(Order(length=8, heads=2)) == said
    assert repr(Order(layers=0, heads=None, reducer="mean")).endswith("layers=0, reducer='mean')")
    model = rf.Model(age=rf.Number, orders=Order(length=8), note=rf.Text(active=False), churn=rf.Boolean(predict=True))
    assert repr(model).splitlines() == [
        "Model(width=128, untrained)",
        "├── age: number",
        "├── orders: up to 8 of",
        "│   ├── placed: index",
        "│   └── amount: number",
        "├── note: text, inactive",
        "└── churn: boolean, predicted",
    ]


def test_a_field_may_have_the_name_of_a_method():
    class Shop(rf.Model):
        test = rf.Number
        fit = rf.Number
        update = rf.Number
        describe = rf.Branch(describe=rf.Number, length=2)
        predict = rf.Boolean(predict=True)

    rows = {"test": [1.0, 2.0], "fit": [1.0, 2.0], "update": [1.0, 2.0], "describe": [[{"describe": 1.0}], []]}
    model = Shop(width=16)
    model.fit(pa.table(rows | {"predict": [True, False]}), steps=1)
    assert model.predict(pa.table(rows)).columns == ["predict"]
    assert model["test"].address == "/test"
    # A subclass can drop a field, and one named as a method cannot be a processor.
    assert [node.name for node in type("Less", (Shop,), {"test": None})().select(include_root=False)][:2] == [
        "fit",
        "update",
    ]
    with pytest.raises(TypeError, match="has the name of a method of every model"):
        type("Odd", (rf.Model,), {"save": rf.preprocess(lambda frame: frame)})


@pytest.mark.parametrize("name", ["day_of_week", "DayOfWeek", "day-of-week", "dayofweek", " Day Of Week "])
def test_calendar_parts_are_read_by_any_spelling_relflow_takes(name):
    rf.Period(name, "hour_of_day")
    with pytest.raises(ValueError, match="unique"):
        rf.Period(name, "day_of_week")


@pytest.mark.parametrize(
    "declare",
    [
        lambda: rf.Duration(source="placed"),
        lambda: rf.Duration(source=("placed", "shipped"), start=datetime.date(2026, 1, 1)),
        lambda: rf.Duration(source=("a", "b", "c")),
    ],
)
def test_a_duration_reads_two_columns_or_one_and_a_declared_moment(declare):
    with pytest.raises(ValueError, match="source=\\(start, end\\), or one column and a declared start or end"):
        declare()


def test_declared_moments_and_bytes_are_written_as_relflow_writes_them():
    zoned = datetime.datetime(2026, 1, 1, 12, tzinfo=datetime.timezone(datetime.timedelta(hours=2)))
    assert rf.Duration(end=zoned).options()["end"] == {"type": "datetime", "value": "2026-01-01T10:00:00+00:00"}
    assert rf.Duration(start=datetime.date(2026, 1, 1)).options()["start"] == {"type": "date", "value": "2026-01-01"}
    assert rf.Enum(b"\x01", b"\xff").options()["values"] == [{"bytes": "01"}, {"bytes": "ff"}]


def test_chances_are_true_ones():
    """A model that knows nothing else says how often an answer is true, and how often there is one, however rare."""
    rng = np.random.default_rng(0)
    late, held = rng.random(8192) < 0.1, rng.random(8192) < 0.9
    rows = {"noise": rng.normal(size=8192), "late": [bool(yes) if there else None for yes, there in zip(late, held)]}
    model = rf.Model(noise=rf.Number, late=rf.Boolean(predict=True), width=16, layers=0)
    model.fit(pa.table(rows), epochs=20, batch_size=256, learning_rate=0.01, seed=0)
    said = model.predict(pa.table({"noise": rng.normal(size=500)}))["late"]
    assert said.struct["probability"].mean() == pytest.approx(0.1, abs=0.02)
    assert said.struct["present"].mean() == pytest.approx(0.9, abs=0.02)
    # What it says is the likelier answer.
    assert (said.struct["value"] == (said.struct["probability"] >= 0.5)).all()


def test_places_that_are_all_the_same_are_learned():
    rows = pa.table({"x": [float(at % 7) for at in range(64)], "home": [[52.37, 4.89]] * 64})
    model = rf.Model(x=rf.Number, home=rf.Coordinates(predict=True), width=16)
    model.fit(rows, epochs=5, batch_size=8, learning_rate=1e-3)
    assert model.predict(rows)["home"].struct["value"][0].to_list() == pytest.approx([52.37, 4.89], abs=1e-3)
