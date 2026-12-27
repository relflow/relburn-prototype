"""A Duration with delta=True: each moment measured from the record before it in its list, before the list is
cropped."""

import datetime
import warnings

import pyarrow as pa
import pytest
import relflow as rf

warnings.filterwarnings("ignore")

START = datetime.datetime(2025, 1, 1, 6, 30)


def test_the_record_before_is_found_before_the_list_is_cropped():
    """Three kept of five: the first kept has the second as its record before, and a record after a null one
    or a null moment has none."""
    model = rf.Model(
        width=8,
        events=rf.Branch(
            fields={"gap": rf.Duration(source="at", delta=True, granularity="hours"), "y": rf.Number(predict=True)},
            length=3,
            overflow="tail",
        ),
    )
    hour = [START + datetime.timedelta(hours=n) for n in (0, 1, 3, 6, 10)]
    lists = [
        [{"at": moment, "y": 1.0} for moment in hour],
        [{"at": hour[0], "y": 1.0}, None, {"at": hour[2], "y": 1.0}, {"at": None, "y": 1.0}, {"at": hour[4], "y": 1.0}],
    ]
    table = pa.table({"events": lists})
    model._adopt(model.profile(table))
    learned = {row["field"]: row for row in model.profiled.table().to_dicts()}["/events/gap"]
    # The gaps: 2, 3 and 4 hours; then none after the null record, a null moment, none after it.
    assert (learned["valued"], learned["null"]) == (3, 3)


@pytest.mark.parametrize(
    ("fields", "refusal"),
    [
        (lambda: {"gap": rf.Duration(source="at", delta=True)}, "must sit in a branch"),
        (
            lambda: {"events": rf.Branch(fields={"gap": rf.Duration(source="../at", delta=True)}, length=2)},
            "one column of its own records",
        ),
        (lambda: {"gap": rf.Duration(source="at", delta=True, start="2026-01-01")}, "Declare no start or end"),
        (
            lambda: {"events": rf.Branch(fields={"gap": rf.Duration(source=("at", "to"), delta=True)}, length=2)},
            "reads one column",
        ),
    ],
)
def test_a_delta_duration_is_refused_where_relflow_refuses_it(fields, refusal):
    with pytest.raises(ValueError, match=refusal):
        rf.Model(width=8, **fields(), y=rf.Number(predict=True))
