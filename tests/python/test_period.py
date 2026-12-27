"""A Period: calendar parts from text, dates and timestamps, learned from when things happen."""

import datetime as dt
import warnings

import numpy as np
import pyarrow as pa
import pytest
import relflow as rf

warnings.filterwarnings("ignore")


def test_a_period_learns_when_things_happen():
    rng = np.random.default_rng(3)
    hours = rng.integers(0, 24, 512)
    moments = [dt.datetime(2024, 1, 1 + int(day), int(hour)) for day, hour in zip(rng.integers(0, 28, 512), hours)]
    night = (hours < 6) | (hours >= 22)
    model = rf.Model(preset="small", seen=rf.Period("hour_of_day"), night=rf.Boolean(predict=True))
    model.fit(pa.table({"seen": moments, "night": night}), steps=300, learning_rate=1e-2, average=0.9)
    rows = model.predict(pa.table({"seen": [dt.datetime(2024, 2, 1, 3), dt.datetime(2024, 2, 1, 14)]}))
    night, day = rows["night"].struct["probability"]
    assert night > 0.8 and day < 0.2


def test_text_reads_as_a_duration_reads_it():
    """ISO 8601 times, as Arrow's cast from text reads them. Blank text and "NaT" are missing values in either type,
    as a null is. Any other text that is not a time is a mistake of its own row, and no pattern lays text out."""
    times = ["2024-01-05T10:20:30+02:00", " 2024-01-05 08:20:30Z ", "2024-01-05T08:20z"]
    texts = [*times, "NaT", "", " nat ", "2024", "today"]
    rows = pa.table({"seen": texts, "y": [float(row) for row in range(len(texts))]})
    nulled = rows.set_column(0, "seen", pa.array([*times, None, None, None, "2024", "today"], pa.string()))

    def read(**fields):
        model = rf.Model(width=8, y=rf.Number(predict=True), **fields)
        model.fit(rows.slice(0, 3), steps=1)
        said = model.predict(rows, errors="column")
        assert said.slice(3, 3).equals(model.predict(nulled, errors="column").slice(3, 3)), "missing, as a null is"
        return said["error"].is_not_null().to_list()

    assert read(seen=rf.Period("hour_of_day")) == [False] * 6 + [True] * 2
    assert read(wait=rf.Duration(source="seen", start="2024-01-01T00:00:00Z")) == [False] * 6 + [True] * 2
    with pytest.raises(TypeError, match="pattern"):
        rf.Period("hour_of_day", pattern="%Y-%m-%d %H:%M:%S")
