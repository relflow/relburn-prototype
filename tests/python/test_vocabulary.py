"""Labels admitted by a profile and while training: in the order they come, with their types, counts and room, and one
vector of each for every field that holds it."""

import logging
import warnings

import numpy as np
import pyarrow as pa
import pytest
import relflow as rf

warnings.filterwarnings("ignore")

TYPES = ("category", "set", "group")


def nested(values: list, arrow: pa.DataType, kind: str) -> tuple[list, pa.DataType]:
    """`values` as a field of `kind` holds them: one label per row, or a set of a few."""
    if kind != "set":
        return values, arrow
    sets = [values[at : at + 3] for at in range(0, len(values), 3)]
    return [*sets, None, []], pa.list_(arrow)


# Batches of labels, each held as one Arrow type.
BATCHES = {
    "text": [
        (["b", " B", "a", None, "b"], pa.string()),
        (["c", "A ", "d", "a"], pa.large_string()),
        (["e", "f", "g", "h", "i"], pa.string_view()),
    ],
    "numbers of every type": [
        ([1, 2, None, 1], pa.int64()),
        ([1.0, 2.5, float("nan"), -0.0, 0.0], pa.float64()),
        ([True, False, True], pa.bool_()),
        ([2**64 - 1, 3, 7], pa.uint64()),
        ([0.5, 7.0], pa.float32()),
    ],
    "bytes and dictionaries": [
        ([b"x", b"y'", b"\x00"], pa.binary()),
        (["p", "q", "p"], pa.dictionary(pa.int32(), pa.string())),
        (["r", "p", "s", "t", "u"], pa.string()),
    ],
}


def tables(case: str, kind: str) -> list[pa.Table]:
    """Each batch as a table with the field as an input, `x`, and as a target, `t`."""
    found = []
    for values, arrow in BATCHES[case]:
        held, typed = nested(values, arrow, kind)
        column = pa.array(held, typed)
        found.append(pa.table({"x": column, "t": column, "y": np.arange(len(held), dtype=np.float64)}))
    return found


def ours(kind: str) -> rf.Model:
    """A model that has measured nothing: encoding its first batch for training profiles it, which admits and
    counts that batch's labels as relflow's first batch does."""
    fields = {
        "category": {"x": rf.Category(), "t": rf.Category(predict=True)},
        "set": {"x": rf.Set(), "t": rf.Set(predict=True)},
        "group": {"x": rf.Group(3)},
    }[kind]
    return rf.Model(preset="small", fields=fields | {"y": rf.Number(predict=True)})


def typed(labels) -> list[tuple[str, object]]:
    """Labels with their Python types, since `1 == 1.0 == True`. NaN is no label, so needs no care."""
    return [(type(label).__name__, label) for label in labels]


def our_state(model: rf.Model, kind: str, address: str) -> dict:
    learned = model.profiled.learned(address)
    found = {"labels": typed(learned["labels"]), "room": learned["capacity"], "counts": learned["counts"]}
    weights = model.weights()
    if address == "/x":
        # The one Category or Set here has the model's table of labels to itself, and a Group a table of its own.
        table = weights["/x.embed.group" if kind == "group" else "label"]
        found |= {"rows": table.shape[0], "numbers": table.shape[1]}
    elif kind != "group":
        found["outputs"] = weights[f"/t.head.{ {'category': 'label', 'set': 'members'}[kind] }.weight"].shape[1]
    return found


@pytest.mark.parametrize("kind", TYPES)
def test_evaluation_admits_nothing(kind):
    batches = tables("text", kind)
    mine = ours(kind)
    mine.encode(batches[0], strata="train")
    before = our_state(mine, kind, "/x")
    for strata in ("validate", "test", "predict"):
        mine.encode(batches[1], strata=strata)
    assert our_state(mine, kind, "/x") == before


TRIPS = {
    "home": ["Rome", "Oslo", "Rome", "Rome"],
    "away": ["Oslo", "Bonn", "Oslo", None],
    "seen": [["Kyiv", "Rome"], [], ["Bonn", "Kyiv"], None],
    "team": ["Rome", "Lima", "Lima", "Oslo"],
    "next": ["Bonn", "Rome", "Kyiv", "Bonn"],
    "cost": [1.0, 2.0, 3.0, 4.0],
}


class Trips(rf.Model):
    home = rf.Category
    away = rf.Category
    seen = rf.Set
    team = rf.Group(2)
    next = rf.Category(predict=True)
    cost = rf.Number(predict=True)


def test_equal_labels_read_one_vector_whatever_the_field():
    model = Trips(width=16, heads=2)
    model.encode(pa.table(TRIPS), strata="train")
    weights = model.weights()
    assert weights["label"].shape == (4, 16), "Rome, Oslo, Bonn and Kyiv"
    assert weights["/team.embed.group"].shape == (4, 2), "a Group keeps a number of each label for each group"
    assert not [name for name in weights if ".embed." in name and weights[name].shape == (4, 16)]
    # Each field admits its own labels, in its own order, and counts them itself.
    want = {
        "/home": (["Rome", "Oslo"], [3, 1]),
        "/away": (["Oslo", "Bonn"], [2, 1]),
        "/seen": (["Kyiv", "Rome", "Bonn"], [2, 1, 1]),
        "/team": (["Rome", "Lima", "Oslo"], [1, 2, 1]),
        "/next": (["Bonn", "Rome", "Kyiv"], [2, 1, 1]),
    }
    learned = {address: model.profiled.learned(address) for address in want}
    assert {address: (found["labels"], found["counts"]) for address, found in learned.items()} == want
    # A target says its labels in the order it admitted them, and none of the others'.
    assert weights["/next.head.label.weight"].shape == (16, 4)
    # Unlike its order and its outputs, a label's vector is every field's: moving Oslo's moves what each of them says.
    told = [{"home": "Oslo"}, {"away": "Oslo"}, {"seen": ["Oslo", "Rome"]}, {"home": "Rome"}]
    given = [{"home": "Rome", "away": "Bonn", "seen": ["Rome"], "team": "Lima"} | row for row in told]
    # The fit learns "Oslo" as a member too: until then a set reads it as unknown.
    model.fit(pa.table(TRIPS | {"seen": [["Oslo", "Kyiv", "Rome"], [], ["Bonn"], None]}), steps=2)
    before, table = model.predict(given)["cost"].struct["value"].to_numpy(), model.weights()["label"].copy()
    table[1] += np.random.default_rng(0).normal(size=16)
    model.restore({"label": table}, partial=True)
    moved = model.predict(given)["cost"].struct["value"].to_numpy() != before
    assert moved.tolist() == [True, True, True, False]


def test_a_target_names_labels_in_its_own_order_beside_inputs_that_share_them(tmp_path):
    """Four cities in a ring, each told from the one before it. The two fields first hold them in other orders, so
    that a label's row in the table and its place among the answers differ."""
    ring = {"Rome": "Kyiv", "Kyiv": "Oslo", "Oslo": "Bonn", "Bonn": "Rome"}
    homes = np.array(["Oslo", "Rome", "Bonn", "Kyiv"])[np.arange(400) % 4]
    table = pa.table({"home": homes, "next": [ring[home] for home in homes]})
    model = rf.Model(preset="small", width=32, home=rf.Category, next=rf.Category(predict=True))
    model.fit(table, epochs=20, batch_size=50, learning_rate=3e-3, average=0.9)
    orders = [model.profiled.learned(address)["labels"] for address in ("/home", "/next")]
    assert orders == [["Oslo", "Rome", "Bonn", "Kyiv"], ["Bonn", "Kyiv", "Rome", "Oslo"]]
    model.save(tmp_path / "ring.rf")
    for own in (model, rf.load(tmp_path / "ring.rf")):
        named = own.predict([{"home": home} for home in ring])["next"].struct["value"].to_list()
        assert named == list(ring.values())


def test_booleans_enums_and_numbers_say_what_training_saw():
    class Shop(rf.Model):
        churn = rf.Boolean(predict=True)
        tier = rf.Enum("gold", "silver", "bronze")
        spend = rf.Number
        rank = rf.Ordinal

    model = Shop(width=16, heads=2)
    rows = {"churn": [True, False, True, True], "tier": ["gold", "gold", None, "bronze"], "spend": [1.0, 2.0, 3.0, 6.0]}
    model.fit(pa.table(rows | {"rank": [1, 2, 2, 5]}), steps=1)
    learned = model.profiled.learned
    assert (learned("/churn")["labels"], learned("/churn")["counts"]) == ([False, True], [1, 3])
    assert (learned("/tier")["labels"], learned("/tier")["counts"]) == (["gold", "silver", "bronze"], [2, 0, 1])
    spend = learned("/spend")["raw"]
    assert (spend["mean"], spend["var"], spend["std"]) == pytest.approx((3.0, 3.5, 3.5**0.5))
    assert spend["count"] == learned("/rank")["raw"]["count"] == 4


def test_a_warning_of_labels_read_too_little_names_their_field(caplog):
    columns = {"plan": ["free", "pro"] * 20, "city": [str(at) for at in range(40)], "churn": [True, False] * 20}
    model = rf.Model(plan=rf.Category, city=rf.Category, churn=rf.Boolean(predict=True), width=16)
    model.fit(pa.table(columns), epochs=1)
    with caplog.at_level(logging.WARNING, logger="relflow"):
        model.test(pa.table(columns))
    [record] = caplog.records
    assert record.getMessage().startswith("'/city' learned 40 of its 40 labels from fewer than 10 observations each")
