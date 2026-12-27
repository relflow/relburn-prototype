"""``source=``: fields, lists and the model's own record read by path, compared with relflow's ``query=`` where both
say which values a model sees, and then followed through training, metrics, files, serving and changes."""

import datetime as dt
import json
import urllib.request

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import relflow as rf
from relflow.model import header

ITEM = pa.struct(
    [
        ("a", pa.float64()),
        ("w", pa.struct([("z", pa.float64())])),
        ("flag", pa.bool_()),
        ("late", pa.bool_()),
        ("on", pa.date32()),
    ]
)
RECORD = pa.struct(
    [
        ("base", pa.float64()),
        ("billing", pa.struct([("total", pa.float64()), ("job code", pa.string())])),
        ("scores", pa.list_(pa.float64())),
        ("metrics", pa.map_(pa.string(), pa.float64())),
        ("labels", pa.list_(pa.struct([("name", pa.string())]))),
        ("data", pa.struct([("events", pa.list_(ITEM))])),
        ("answer", pa.struct([("value", pa.float64())])),
    ]
)


def records(count, seed=0):
    """Records nested in every way a path can enter, with something missing at every depth."""
    random = np.random.default_rng(seed)

    def maybe(value, chance=0.15):
        return None if random.random() < chance else value

    def many(make, most=4):
        return maybe([make() for _ in range(random.integers(0, most))])

    def item():
        return {
            "a": maybe(random.normal()),
            "w": maybe({"z": maybe(random.normal())}),
            "flag": bool(random.random() < 0.5),
            "late": maybe(bool(random.random() < 0.5)),
            "on": dt.date(2026, 1, 1) + dt.timedelta(days=int(random.integers(0, 30))),
        }

    def record():
        metrics = [("risk score", maybe(random.normal())), ("other", 1.0)][: random.integers(0, 3)]
        return {
            "base": maybe(random.normal()),
            "billing": maybe({"total": maybe(random.normal()), "job code": maybe(str(random.choice(["x", "y"])))}),
            "scores": many(lambda: maybe(random.normal())),
            "metrics": maybe(metrics),
            "labels": many(lambda: maybe({"name": maybe(str(random.choice(list("abc"))))})),
            "data": maybe({"events": many(lambda: maybe(item(), 0.1), 5)}),
            "answer": maybe({"value": maybe(random.normal())}),
        }

    rows = [{"payload": maybe(record())} for _ in range(count)]
    return pa.Table.from_pylist(rows, schema=pa.schema([("payload", RECORD)]))


def reader(**settings):
    class Event(rf.Branch):
        on = rf.Index
        a = rf.Number
        base = rf.Number(source="../base")
        late = rf.Boolean(predict=True)

    return rf.Model(
        source="payload",
        width=16,
        total=rf.Number(source="billing.total"),
        job=rf.Category(source='billing["job code"]'),
        last=rf.Number(source="scores[-1]"),
        risk=rf.Number(source='metrics["risk score"]', predict=True),
        tags=rf.Set(source="labels[*].name"),
        events=Event(source="data.events[-2:]", length=2),
        **settings,
    )


@pytest.fixture(scope="module")
def trained():
    model = reader()
    model.fit(records(600), epochs=2, batch_size=64)
    return model


def test_a_row_without_the_object_a_model_reads_is_predicted_as_null(trained):
    table = records(80, 1)
    held = [row["payload"] for row in table.to_pylist()]
    found = trained.predict(table).to_dicts()
    assert [row["risk"] is None for row in found] == [row is None for row in held]
    for row, given in zip(found, held, strict=True):
        events = ((given or {}).get("data") or {}).get("events")
        # Predictions nest as the records the branch selects: one entry each.
        assert (row["events"] is None) == (events is None)
        assert [entry is None for entry in row["events"] or []] == [event is None for event in (events or [])[-2:]]


def test_a_profile_counts_what_no_path_reaches_apart(trained):
    table = records(600)
    counts = {row["field"]: row for row in trained.profiled.table().to_dicts()}
    held = [row["payload"] or {} for row in table.to_pylist()]
    scores = [row.get("scores") for row in held]
    ends = [score[-1] if score else "absent" for score in scores]
    assert counts["/last"]["absent"] == ends.count("absent")
    assert counts["/last"]["null"] == ends.count(None)
    assert counts["/last"]["valued"] == 600 - ends.count("absent") - ends.count(None)
    assert counts["/total"]["absent"] == sum(row.get("billing") is None for row in held)


def test_metrics_compare_predictions_with_what_the_paths_read(trained):
    table = records(150, 2)
    found, guesses = trained.validate(table), trained.predict(table).to_dicts()
    held = [row["payload"] for row in table.to_pylist()]
    risks = [dict((row or {}).get("metrics") or []).get("risk score") for row in held]
    errors = [
        abs(guess["risk"]["value"] - risk) for guess, risk in zip(guesses, risks, strict=True) if risk is not None
    ]
    assert found[".risk/validate.mae.content"] == pytest.approx(np.mean(errors), rel=1e-5)
    right = []
    for guess, row in zip(guesses, held, strict=True):
        events = (((row or {}).get("data") or {}).get("events") or [])[-2:]
        for entry, event in zip(guess["events"] or [], events, strict=True):
            if event is not None and event["late"] is not None:
                right.append((entry["late"]["probability"] > 0.5) == event["late"])
    assert found[".events.late/validate.accuracy@0.5.content"] == pytest.approx(np.mean(right))


def test_files_are_read_as_tables_are(trained, tmp_path):
    table = records(120, 3)
    pq.write_table(table.append_column("spare", pa.array(range(120))), tmp_path / "rows.parquet")
    assert trained.predict(tmp_path / "rows.parquet").equals(trained.predict(table))


def test_requests_hold_what_the_paths_read(trained):
    row = {
        "payload": {
            "base": 1,
            "billing": {"total": 2, "job code": "x"},
            "scores": [1, 2],
            "metrics": {"risk score": 0.5},
            "labels": [{"name": "a"}, {"name": "b"}],
            "data": {"events": [{"a": 1, "on": "2026-01-02"}, {"a": 3, "on": "2026-01-05"}]},
        }
    }
    with trained.serve(port=0) as server:
        request = urllib.request.Request(
            f"{server.url}/predict", json.dumps([row, {}]).encode(), {"content-type": "application/json"}
        )
        with urllib.request.urlopen(request) as answer:
            full, empty = json.loads(answer.read())
    assert full["error"] is None and len(full["predictions"]["events"]) == 2
    assert 0 < full["predictions"]["risk"]["present"] <= 1
    assert empty["predictions"] == {"risk": None, "events": None}


def test_sources_of_branches_and_the_model_change_as_a_fields_does(trained):
    table = records(60, 4)
    before = trained.predict(table)
    weights = trained.weights()
    with trained.override(rf.get("/events"), source="data.events[:1]"):
        assert max(len(row["events"] or []) for row in trained.predict(table).to_dicts()) == 1
        assert trained["events"].source == "data.events[:1]"
    assert trained.predict(table).equals(before)
    flat = pa.Table.from_struct_array(pa.array([row["payload"] or {} for row in table.to_pylist()], type=RECORD))
    with trained.override(rf.get("/"), source=None):
        assert trained["/"].source is None
        flattened = trained.predict(flat)
    there = np.array(before["risk"].is_not_null())
    assert flattened.filter(there).equals(before.filter(there))
    assert all(np.array_equal(value, weights[name]) for name, value in trained.weights().items())


def test_a_file_of_another_format_is_refused(tmp_path):
    table = pa.table({"x": [1.0, 2.0], "up": [True, False]})
    model = rf.Model(width=16, x=rf.Number, up=rf.Boolean(predict=True))
    model.encode(table, strata="train")
    path = tmp_path / "old.rf"
    model.save(path)
    now = header(path)["__metadata__"]["format"]
    data = path.read_bytes()
    assert data.count(b'"format":"%b"' % now.encode()) == 1
    path.write_bytes(data.replace(b'"format":"%b"' % now.encode(), b'"format":"7"'))
    with pytest.raises(ValueError, match=f"has format 7, this version reads {now}"):
        rf.load(path)


@pytest.mark.parametrize(
    ("declare", "refusal"),
    [
        (lambda: rf.Number(source="job code"), r"Number: source: invalid query .*write '\[\"job code\"\]'"),
        (lambda: rf.Number(source="../a.b-c"), r"write '\.\./a\[\"b-c\"\]'"),
        (lambda: rf.Number(source="a[0"), r"at its end: expected \]$"),
        (lambda: rf.Number(source=()), "source: must name at least one column"),
        (lambda: rf.Coordinates(source=("lat", "l n")), r"write '\[\"l n\"\]'"),
        (lambda: rf.Branch(a=rf.Number, source="../b"), "Branch: source: .* starts from the record at hand"),
        (lambda: rf.Branch(a=rf.Number, source="b[*]"), "never gives one for each record above"),
        (lambda: rf.Model(a=rf.Number, source="b[*].c"), "Model: source: .* never gives one for each record above"),
        (lambda: rf.Number(hide="a b"), "Number: hide: invalid query"),
        (lambda: rf.reconstruct(query="../a"), "reconstruct: query: .* starts from the record at hand"),
        (
            lambda: rf.Model(b=rf.Branch(at=rf.Index(source="../t"), a=rf.Number), y=rf.Number(predict=True)),
            "An index reads one value from each record of its own branch",
        ),
        (
            lambda: rf.Model(b=rf.Branch(a=rf.Number(source="/c/x")), y=rf.Number(predict=True)),
            "must name the current branch or an ancestor",
        ),
    ],
)
def test_a_source_that_cannot_be_read_is_refused_where_it_is_declared(declare, refusal):
    with pytest.raises(ValueError, match=refusal):
        declare()


@pytest.mark.parametrize(
    ("source", "refusal"),
    [
        ("payload.bse", "the data has no column for '/a'. It has: base, billing"),
        ("payload.scores", r"got List\(Float64|source='payload.scores\[-1\]' does"),
        ("payload.base[0]", "bracket literal is invalid for Float64"),
        ("payload.labels[0].nme", "the data has no column for '/a'. It has: name"),
    ],
)
def test_a_source_the_data_does_not_hold_says_what_it_met(source, refusal):
    model = rf.Model(width=16, a=rf.Number(source=source), y=rf.Number(source="payload.answer.value", predict=True))
    with pytest.raises(ValueError, match=refusal):
        model.fit(records(20), steps=1)


def test_a_branch_whose_list_the_data_lacks_fails_the_fit():
    lost = rf.Branch(a=rf.Number, source="payload.evnts", length=2)
    model = rf.Model(width=16, b=rf.Number(source="payload.base"), lost=lost, y=rf.Number(predict=True))
    with pytest.raises(ValueError, match="the data has no column for '/lost'. It has: base, billing"):
        model.fit(records(20), steps=1)


def test_templates_know_sources(tmp_path):
    (tmp_path / "shop.yaml").write_text(
        """
source: payload
width: 16
fields:
  last: {type: number, source: "scores[-1]"}
  events: {type: branch, source: "data.events[-2:]", length: 2, fields: {a: {type: number}}}
  value: {type: number, source: answer.value, predict: true}
"""
    )
    model = rf.Model.from_yaml(tmp_path / "shop.yaml")
    assert (model["/"].source, model["events"].source) == ("payload", "data.events[-2:]")
    model.fit(records(40), steps=2, batch_size=20)
