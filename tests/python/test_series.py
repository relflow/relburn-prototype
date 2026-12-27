"""Lists whose records are steps in time: what is declared, forecasts, and contrasts."""

import json
import warnings

import numpy as np
import pyarrow as pa
import pytest
import relflow as rf

warnings.filterwarnings("ignore")


class Reading(rf.Branch):
    load = rf.Number
    kind = rf.Category
    high = rf.Boolean(predict=True)


def shape(model: rf.Model, name: str = "readings") -> dict:
    """The shape of a branch as the model keeps it."""
    fields = json.loads(model.native.declaration)["fields"]
    return next(field for field in fields if field["name"] == name)["shape"]


def test_series_are_records_that_a_causal_convolution_mixes():
    model = rf.Model(width=16, heads=2, a=rf.Number, readings=Reading.series(length=336, heads=2))
    kept = shape(model)
    # Seven layers reach over 509 records, and six over 253.
    assert (kept["mixer"], kept["layers"]) == ("convolution", 7)
    assert (kept["fieldwise"], kept["causal"]) == (False, True)
    node = model["readings"]
    assert (node.mixer, node.layers, node.fieldwise, node.causal) == ("convolution", 7, False, True)
    # A setting given wins, and any branch takes them one by one, with what they imply.
    chosen = Reading.series(length=8, mixer="transformer", layers=2, causal=False, heads=2)
    kept = shape(rf.Model(width=16, heads=2, a=rf.Number, readings=chosen))
    assert (kept["mixer"], kept["layers"], kept["fieldwise"], kept["causal"]) == ("transformer", 2, False, False)
    for settings in ({"causal": True}, {"mixer": "convolution"}):
        assert (
            shape(rf.Model(width=16, a=rf.Number, readings=Reading(length=8, heads=2, **settings)))["fieldwise"]
            is False
        )
    assert shape(rf.Model(width=16, a=rf.Number, readings=Reading(length=8, heads=2)))["fieldwise"] is None
    assert repr(rf.Branch(a=rf.Number, causal=True)) == "Branch(a=Number(), causal=True)"


@pytest.mark.parametrize(
    ("declare", "error"),
    [
        (
            lambda: rf.Model(a=rf.Number, r=Reading(length=4, causal=True, fieldwise=True)),
            "has causal=True, which reads",
        ),
        (
            lambda: rf.Model(a=rf.Number, r=Reading(length=4, mixer="convolution", fieldwise=True)),
            "has mixer='convolution', which reads one token for each record",
        ),
        (
            lambda: rf.Model(a=rf.Number, r=rf.Branch(b=rf.Number, inner=Reading(length=2), length=4, causal=True)),
            "target '/r/inner/high' sits below the causal branch '/r'",
        ),
        (
            lambda: rf.Model(a=rf.Number, r=Reading(at=rf.Index, length=4, mixer="convolution", reducer="mean")),
            "'/r' has a convolution and a mean reduction",
        ),
        (lambda: rf.Branch(a=rf.Number, causal="yes"), "causal"),
    ],
)
def test_what_a_series_cannot_be_is_refused(declare, error):
    with pytest.raises((TypeError, ValueError), match=error):
        declare()


def test_a_model_s_own_record_can_be_one_token_and_not_causal():
    model = rf.Model(width=16, heads=2, a=rf.Number, b=rf.Number, y=rf.Number(predict=True), fieldwise=False)
    rng = np.random.default_rng(0)
    rows = [{"a": a, "b": b, "y": a + b} for a, b in rng.normal(size=(512, 2)).tolist()]
    model.fit(rows_of(rows), epochs=8, batch_size=32, learning_rate=3e-3)
    assert model.validate(rows)[".y/validate.mae.content"] < 0.4
    assert not any("decode.queries" in name for name in model.weights())
    with pytest.raises(ValueError, match="the model's own record is one"):
        model.update(rf.get("/"), causal=True)


def rows_of(rows: list[dict]):
    return lambda: iter(rows)


def steps(count: int, seed: int) -> list[dict]:
    """Readings that are high when the one before had a load above 0: the past alone tells."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(count):
        loads = rng.normal(size=rng.integers(2, 9))
        readings = [
            {"load": float(load), "kind": "k", "high": bool(at > 0 and loads[at - 1] > 0)}
            for at, load in enumerate(loads)
        ]
        rows.append({"a": float(rng.normal()), "readings": readings})
    return rows


@pytest.mark.parametrize("settings", [{}, {"mixer": "transformer", "layers": 2}])
def test_a_target_in_a_series_is_told_from_its_past_alone(settings, tmp_path):
    model = rf.Model(width=32, heads=4, a=rf.Number, readings=Reading.series(length=8, heads=4, **settings))
    train, valid = steps(2048, 1), steps(256, 2)
    model.fit(rows_of(train), epochs=6, batch_size=32, learning_rate=3e-3)
    assert model.validate(valid)[".readings.high/validate.accuracy@0.5.content"] > 0.95

    def chances(rows: list[dict]) -> list[list[float]]:
        bare = [
            {**row, "readings": [{k: v for k, v in it.items() if k != "high"} for it in row["readings"]]}
            for row in rows
        ]
        return [[it["high"]["probability"] for it in row] for row in model.predict(bare)["readings"].to_list()]

    row = next(row for row in valid if len(row["readings"]) == 8)
    before = chances([row])[0]
    for cut in (1, 4, 7):
        changed = [*row["readings"][:cut], *({**it, "load": -5 * it["load"]} for it in row["readings"][cut:])]
        after = chances([{**row, "readings": changed}])[0]
        assert after[:cut] == before[:cut] and after[cut:] != before[cut:]
    model.save(tmp_path / "series.rf")
    again = rf.load(tmp_path / "series.rf")
    assert shape(again) == shape(model) and again.predict(valid).equals(model.predict(valid))
    # Shorter lists of the same kind keep what was learned.
    model.update(rf.get("/readings"), length=4)
    assert shape(model)["mixer"] == shape(again)["mixer"]


class Day(rf.Branch):
    sold = rf.Number
    price = rf.Number
    weekday = rf.Enum(*range(7))


def shop(count: int, seed: int, ahead: int = 0) -> list[dict]:
    """Days whose sales follow the weekday, which is known, and a level of each shop, which its past tells. The last
    ``ahead`` days are still to come."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(count):
        level, first, size = rng.uniform(1, 5), int(rng.integers(7)), int(rng.integers(6, 16))
        days = [
            {
                "sold": level + ((first + at) % 7 in (5, 6)) * 3.0,
                "price": float(rng.normal()),
                "weekday": (first + at) % 7,
            }
            for at in range(size)
        ]
        for day in days[size - ahead :]:
            day["sold"] = None
        rows.append({"a": 0.0, "days": days})
    return rows


def forecaster(**settings) -> rf.Model:
    task = rf.forecast(horizon=3, targets="sold", known="weekday")
    days = Day.series(**({"length": 8, "heads": 4, "task": task} | settings))
    return rf.Model(width=32, heads=4, a=rf.Number, days=days)


@pytest.fixture(scope="module")
def trained_forecaster() -> rf.Model:
    model = forecaster(mixer="transformer", layers=2)
    model.fit(rows_of(shop(3000, 1)), epochs=8, batch_size=32, learning_rate=3e-3)
    return model


def test_a_forecast_tells_the_days_to_come_from_the_past_and_what_is_known(trained_forecaster, tmp_path):
    model, held = trained_forecaster, shop(300, 2)
    assert model.validate(held)[".days.sold/validate.mae.content"] < 0.35
    # The days to come, two at most here, with their truth.
    ahead = [
        {
            **row,
            "days": [
                {**day, "sold": None} if at >= len(row["days"]) - 2 else day for at, day in enumerate(row["days"])
            ],
        }
        for row in held
    ]
    said = model.predict(ahead)["days"].to_list()
    errors = []
    for row, days in zip(held, said, strict=True):
        # Up to eight days before them were read, and the days before those say nothing.
        read = [day["sold"] for day in days]
        assert [day is not None and day["inferred"] for day in read][-3:] == [False, True, True]
        assert all(day is None for day in read[: max(0, len(read) - 10)])
        errors += [abs(day["value"] - it["sold"]) for day, it in zip(read[-2:], row["days"][-2:], strict=True)]
    assert np.mean(errors) < 0.35
    # What is not known ahead changes nothing, and what is known does.
    changed = lambda name, value: [
        {**row, "days": [{**day, name: value} if day["sold"] is None else day for day in row["days"]]} for row in ahead
    ]
    assert model.predict(changed("price", 99.0)).equals(model.predict(ahead))
    assert not model.predict(changed("weekday", 5)).equals(model.predict(ahead))
    # History alone asks for nothing.
    assert not any(
        day["sold"]["inferred"] for row in model.predict(held)["days"].to_list() for day in row if day["sold"]
    )
    model.save(tmp_path / "shop.rf")
    again = rf.load(tmp_path / "shop.rf")
    assert again["days"].task == rf.forecast(horizon=3, targets="sold", known="weekday")
    assert again.predict(ahead).equals(model.predict(ahead))


def test_days_to_come_that_a_forecast_cannot_tell_are_mistakes_of_their_row(trained_forecaster):
    model = trained_forecaster
    fine, long, blank = shop(1, 5, ahead=2)[0], shop(1, 6, ahead=4)[0], shop(1, 7, ahead=1)[0]
    blank["days"][-1]["weekday"] = None
    with pytest.raises(ValueError, match="branch '/days' ends with 4 records without a value of 'sold' at row 1"):
        model.predict([fine, long])
    with pytest.raises(ValueError, match="field '/days/weekday' is known ahead, and null in a record"):
        model.predict([blank])
    said = model.predict([fine, long, blank], errors="column")
    assert [why is None for why in said["error"].to_list()] == [True, False, False]
    # A column that is to be told may be missing: then every day is one to come.
    bare = [{**fine, "days": [{k: v for k, v in day.items() if k != "sold"} for day in fine["days"][:3]]}]
    schema = pa.schema(
        [("a", pa.float64()), ("days", pa.list_(pa.struct([("price", pa.float64()), ("weekday", pa.int64())])))]
    )
    said = model.predict(pa.Table.from_pylist(bare, schema=schema))["days"].to_list()[0]
    assert [day["sold"]["inferred"] for day in said] == [True] * 3
    with pytest.raises(ValueError, match="the data has no column for '/days/price'"):
        model.predict(pa.Table.from_pylist([{"a": 0.0, "days": [{"weekday": 1}]}]))


def test_a_forecast_beside_other_tasks_and_changes():
    # Records drawn from a longer list are a window of the length and the horizon.
    model = forecaster(overflow="random")
    table = pa.Table.from_pylist(shop(200, 3), schema=model_schema())
    drawn = model.encode(table, strata="train", seed=1)["/days/sold"]
    assert drawn.present.shape == (200, 1, 11) and (drawn.trainable.sum(axis=2) == 3).all()
    # A task of the model leaves alone what a forecast tells, and takes the rest.
    both = rf.Model(
        width=16,
        a=rf.Number,
        days=Day(length=8, task=rf.forecast(horizon=2, targets="sold")),
        task=rf.reconstruct(rate=0.2),
    )
    assert set(both.objectives) == {"/a", "/days/sold", "/days/price", "/days/weekday"}
    # A forecast needs the fields it names.
    model = forecaster()
    with pytest.raises(ValueError, match="'/days' has no field 'sold' for forecast"):
        model.delete(rf.get("/days/sold"))
    model.update(rf.get("/days"), task=None)
    assert model.objectives == []


def model_schema() -> pa.Schema:
    day = pa.struct([("sold", pa.float64()), ("price", pa.float64()), ("weekday", pa.int64())])
    return pa.schema([("a", pa.float64()), ("days", pa.list_(day))])


@pytest.mark.parametrize(
    ("declare", "error"),
    [
        (lambda: rf.forecast(horizon=0, targets="a"), "horizon: lower than 1"),
        (lambda: rf.forecast(horizon=1, targets=()), "targets: length is lower than 1"),
        (lambda: rf.forecast(horizon=1, targets=("a", "a")), "names 'a' twice"),
        (lambda: rf.forecast(horizon=1, targets="a", known=("b", "a")), "known: names 'a', which is in targets"),
        (lambda: rf.Model(a=rf.Number, task=rf.forecast(horizon=1, targets="a")), "Give it to a branch, not to '/'"),
        (lambda: rf.Model(a=rf.Number(task=rf.forecast(horizon=1, targets="a"))), "Give it to a branch, not to '/a'"),
        (lambda: forecaster(length=None), "Give it a length"),
        (lambda: forecaster(overflow="head"), "overflow='tail' or 'random'"),
        (lambda: forecaster(task=rf.forecast(horizon=1, targets="sales")), "has no field 'sales' for forecast"),
        (
            lambda: forecaster(task=(rf.forecast(horizon=1, targets="sold"), rf.forecast(horizon=2, targets="price"))),
            "more than one forecast",
        ),
        (
            lambda: rf.Model(
                a=rf.Number, d=rf.Branch(b=rf.Number(source="../a"), length=3, task=rf.forecast(horizon=1, targets="b"))
            ),
            "'/d/b' reads a record above its own",
        ),
        (
            lambda: rf.Model(
                a=rf.Number,
                d=rf.Branch(b=rf.Number(predict=True), c=rf.Number, length=3, task=rf.forecast(horizon=1, targets="b")),
            ),
            "task conflict between supervised on '/d/b' and forecast on '/d'",
        ),
        (
            lambda: rf.Model(a=rf.Number, d=rf.Branch(b=rf.Text, length=3, task=rf.forecast(horizon=1, targets="b"))),
            "type 'text' cannot be predicted",
        ),
    ],
)
def test_what_a_forecast_cannot_be_is_refused(declare, error):
    with pytest.raises((TypeError, ValueError), match=error):
        declare()


class Visit(rf.Branch):
    a = rf.Number
    b = rf.Number
    c = rf.Number


def visits(count: int, seed: int) -> list[dict]:
    """Lists of one person's visits, each a noisy sample of what the person is like, which nothing else tells."""
    rng = np.random.default_rng(seed)

    def person() -> list[dict]:
        own, size = rng.normal(size=3), int(rng.integers(3, 25))
        return [dict(zip("abc", map(float, own + rng.normal(scale=0.7, size=3)), strict=True)) for _ in range(size)]

    return [{"visits": person()} for _ in range(count)]


def test_a_contrast_learns_from_lists_alone(tmp_path):
    lists = Visit.series(length=24, heads=4, mixer="transformer", layers=1, task=rf.contrast())
    model = rf.Model(width=32, heads=4, embed=True, visits=lists)
    assert model.objectives == ["/visits"] and model.targets == []
    # Two windows of 16 fit in 24 records when they share half of themselves.
    assert model["visits"].task == rf.contrast(width=16)
    told, held = [], visits(300, 3)
    train, validate = rows_of(visits(1500, 1)), rows_of(visits(300, 2))
    model.fit(train, validate, epochs=6, batch_size=64, learning_rate=3e-3, on_step=told.append)
    first, last = model.history[0], model.history[-1]
    assert last["loss"] < 0.8 * first["loss"] and last["validation"] < 0.9 * first["validation"]
    assert last["metrics"][".visits/validate.loss"] == pytest.approx(last["validation"], rel=0.05)
    # Its loss is all there is to learn from, so a step's loss is its own.
    assert all(step[".visits/train.loss"] == step["loss/train"] for step in told)
    # A pass cuts the same windows whenever it is made, from its seed.
    names = {"loss/validate", ".visits/validate.loss"}

    def losses(model: rf.Model, seed: int = 0) -> dict[str, float]:
        found = model.validate(held, seed=seed)
        assert names <= set(found)
        return {name: found[name] for name in names}

    found = losses(model)
    assert losses(model) == found != losses(model, seed=1)
    # A prediction cuts none.
    said = model.predict(held[:8])
    assert said.columns == ["embedding"]
    model.save(tmp_path / "visits.rf")
    again = rf.load(tmp_path / "visits.rf")
    assert again["visits"].task == rf.contrast(width=16)
    assert losses(again) == found and again.predict(held[:8]).equals(said)


def test_people_are_told_apart_by_what_a_contrast_learned():
    lists = Visit.series(length=24, heads=4, mixer="transformer", layers=1, task=rf.contrast())
    model = rf.Model(width=32, heads=4, embed=True, visits=lists)
    model.fit(rows_of(visits(3000, 1)), epochs=8, batch_size=64, learning_rate=3e-3)
    # The halves of a person's list are nearer to each other than to those of others.
    whole = [row for row in visits(400, 5) if len(row["visits"]) >= 12][:200]
    halves = [[{"visits": row["visits"][half::2]} for row in whole] for half in (0, 1)]
    one, two = (np.asarray(model.predict(half)["embedding"].to_list()) for half in halves)
    one, two = ((x - x.mean(0)) / np.linalg.norm(x - x.mean(0), axis=1, keepdims=True) for x in (one, two))
    ranks = ((one @ two.T) > np.sum(one * two, axis=1)[:, None]).sum(1)
    assert np.median(ranks) < 20, np.median(ranks)


@pytest.mark.parametrize("jacobian", [False, True])
def test_a_contrast_beside_a_target_and_in_lists_of_lists(jacobian):
    class Stay(rf.Branch):
        day = rf.Index
        cost = rf.Number
        late = rf.Boolean(predict=True)
        visits = Visit(length=5, task=rf.contrast(width=3, mask=0.2))

    stays = Stay(length=6, layers=1, heads=4, task=rf.contrast(overlap=0.25, mask=0.0))
    model = rf.Model(width=16, heads=4, age=rf.Number, y=rf.Number(predict=True), stays=stays)
    # A branch that contrasts reads one token for each record.
    assert model["stays"].fieldwise is False and model["stays"]["visits"].fieldwise is False
    assert model["stays"].task.width == 3
    rng = np.random.default_rng(0)
    rows = [
        {
            "age": float(rng.normal()),
            "y": float(rng.normal()),
            "stays": [
                {"day": at * 3, "cost": float(rng.normal()), "late": bool(rng.random() < 0.5)} | visits(1, at)[0]
                for at in range(int(rng.integers(0, 7)))
            ],
        }
        for _ in range(96)
    ]
    # A list of one record, one of none and one that is null are read as any others.
    rows[0]["stays"], rows[1]["stays"], rows[2]["stays"] = rows[0]["stays"][:1], [], None
    told = []
    model.fit(rows_of(rows), rows_of(rows), epochs=2, batch_size=32, jacobian=jacobian, on_step=told.append)
    losses = {".stays/train.loss", ".stays.visits/train.loss", ".y/train.loss.state", ".stays.late/train.loss.state"}
    assert losses <= set(told[-1])
    assert {".stays/validate.loss", ".stays.visits/validate.loss"} <= set(model.history[-1]["metrics"])
    assert all(np.isfinite(value) for step in told for value in step.values())
    # A batch of which no list has a record leaves the contrast out.
    bare = [{**row, "stays": []} for row in rows]
    assert not any("stays" in name for name in model.validate(bare) if name.endswith("loss"))
    assert model.predict(rows).columns == ["y", "stays"]


def test_a_contrast_beside_other_tasks():
    known = rf.forecast(horizon=2, targets="sold", known="weekday")
    model = forecaster(task=(known, rf.contrast(), rf.reconstruct(rate=0.3, ignore="weekday")))
    # Of 8 records and the 2 it tells, at an overlap of a half.
    assert model["days"].task[1] == rf.contrast(width=6)
    assert set(model.objectives) == {"/days", "/days/sold", "/days/price"}
    assert [node.address for node in model.select(rf.get("reconstruct"))] == ["/days/sold", "/days/price"]
    model.fit(rows_of(shop(200, 1)), epochs=1, batch_size=32)
    model.update(rf.get("/days"), task=known)
    assert model.objectives == ["/days/sold"] and model["days"].fieldwise is False


@pytest.mark.parametrize(
    ("declare", "error"),
    [
        (lambda: rf.contrast(width=0), "width: lower than 1"),
        (lambda: rf.contrast(overlap=1.0), "contrast: overlap: must be below 1"),
        (lambda: rf.contrast(overlap=0.0), "overlap: must be above 0"),
        (lambda: rf.contrast(mask=1.0), "mask: must be below 1"),
        (lambda: rf.Model(a=rf.Number, task=rf.contrast()), "Give it to a branch, not to '/'"),
        (lambda: rf.Model(a=rf.Number(task=rf.contrast())), "Give it to a branch, not to '/a'"),
        (lambda: rf.Model(d=Visit(length=4, task=(rf.contrast(), rf.contrast(width=2)))), "more than one contrast"),
        (
            lambda: rf.Model(d=Visit(length=4, fieldwise=True, task=rf.contrast())),
            r"'/d' has a contrast\(...\), which reads one token for each record, and fieldwise=True",
        ),
    ],
)
def test_what_a_contrast_cannot_be_is_refused(declare, error):
    with pytest.raises((TypeError, ValueError), match=error):
        declare()
