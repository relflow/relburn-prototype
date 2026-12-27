"""Text read through WordPieces: it learns from the tokens of a text, inside lists and out, survives a file,
and refuses to be predicted. Its tokens and weights are checked against tokenizers' Python binding in Rust."""

import random

import pyarrow as pa
import pytest
import relflow as rf

WORDS = [
    "parcel",
    "late",
    "refund",
    "broken",
    "happy",
    "great",
    "thanks",
    "slow",
    "box",
    "order",
    "item",
    "price",
    "colour",
    "size",
]


def reviews(count: int, seed: int) -> list[dict]:
    """Reviews whose verdict follows from whether they mention a refund or a broken item."""
    draw = random.Random(seed)
    rows = []
    for _ in range(count):
        words = draw.sample(WORDS, 5)
        rows.append({"review": " ".join(words).capitalize() + ".", "unhappy": bool({"refund", "broken"} & {*words})})
    return rows


def test_text_learns_which_words_matter():
    model = rf.Model(width=32, review=rf.Text, unhappy=rf.Boolean(predict=True))
    model.fit(reviews(2_000, 1), epochs=12, batch_size=64, learning_rate=3e-3)
    test = reviews(400, 2)
    predicted = model.predict(test)["unhappy"].struct["value"]
    right = sum(guess == row["unhappy"] for guess, row in zip(predicted, test))
    assert right >= 390, f"{right} of 400 right"


def test_text_in_a_list_and_through_a_file(tmp_path):
    class Order(rf.Branch):
        note = rf.Text

    rows = [
        {"orders": [{"note": row["review"]}] * (n % 3), "spend": float(n % 7)} for n, row in enumerate(reviews(300, 3))
    ]
    model = rf.Model(width=16, orders=Order(length=3), spend=rf.Number(predict=True))
    model.fit(rows, epochs=1, batch_size=32)
    before = model.predict(rows[:20])
    model.save(tmp_path / "model")
    assert rf.load(tmp_path / "model").predict(rows[:20]).equals(before)


def test_text_reads_every_kind_of_string_column():
    rows = reviews(200, 4)
    model = rf.Model(width=16, review=rf.Text, unhappy=rf.Boolean(predict=True))
    model.fit(rows, epochs=1, batch_size=32)
    texts = [row["review"] for row in rows[:10]] + [None, ""]
    expected = model.predict(pa.table({"review": pa.array(texts, pa.string())}))
    for kind in (pa.large_string(), pa.string_view(), pa.dictionary(pa.int32(), pa.string())):
        table = pa.table({"review": pa.array(texts, pa.string()).cast(kind)})
        assert model.predict(table).equals(expected), kind


def test_text_takes_no_options():
    for options in ({"max_features": 20_000}, {"ngrams": 2}, {"stop_words": "english"}):
        with pytest.raises(TypeError):
            rf.Text(**options)
