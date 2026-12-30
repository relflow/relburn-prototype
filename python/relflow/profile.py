"""What one pass over some data measured of a model's fields: ``rf.Profile``.

A profile is a fingerprint of the data a model read. ``model.profile`` measures one, ``model.fit`` binds
the model to one and returns it, and every model file and checkpoint keeps the one its model is bound to.
Two profiles of the same model's fields merge as if one pass had read both, and compare: ``drift`` says
how far each field and list moved.
"""

from __future__ import annotations

import functools
import json
import math
from pathlib import Path
from typing import Any

import polars as pl
import rich.repr

from relflow import native
from relflow.groups import label

type Sample = float | int | None

STATES = ("valued", "hurdle", "null", "absent", "padded", "masked", "other")
TABLE = {"field": pl.String, "type": pl.String, **dict.fromkeys(STATES, pl.Int64), "learned": pl.String}
COUNTS = ("length", "lists", "records", "padded", "p50", "p90", "p99", "longest", "over", "tokens")
LISTS = {"branch": pl.String, **dict.fromkeys(COUNTS, pl.Int64)}
PERCENTILES = {"p50": 0.5, "p90": 0.9, "p99": 0.99}
MEASURES = pl.List(pl.Struct({"name": pl.String, "value": pl.Float64}))
DRIFT = {"field": pl.String, "type": pl.String, "part": pl.String, "score": pl.Float64, "measures": MEASURES}


@rich.repr.auto
class Profile:
    """What one pass over some data measured of a model's fields and lists.

    Every field counts its cells in each state: ``valued``, ``hurdle`` (a value that the field's ``hurdle`` names),
    ``null``, ``absent`` (out of its path's reach, such as an element past the end of a list), ``padded`` (places past
    the end of a list, up to its branch's length), ``masked`` and ``other`` (a value that means nothing to the type,
    such as NaN). Each type adds what it measures of the valued ones: the spread of numbers, the labels of a category,
    how often hashed values repeat. Lists count how long they are and how many were cut.

    Profiles pickle, compare equal when they measured the same, and save to a file of their own with
    ``save``. ``Profile.load`` reads one from that file, or from a model or a checkpoint.
    """

    def __init__(self, found: native.Profile) -> None:
        self.native = found

    @classmethod
    def load(cls, path: str | Path) -> Profile:
        """Read the profile of a file that ``Profile.save``, ``Model.save`` or a checkpoint wrote. A model's
        and a checkpoint's is the profile their model is bound to."""
        return cls(native.Profile.load(Path(path)))

    @classmethod
    def from_json(cls, text: str) -> Profile:
        """The profile that ``json`` wrote."""
        return cls(native.Profile.parse(text))

    def save(self, path: str | Path) -> Path:
        """Write the profile to a file of its own, which ``Profile.load`` reads, making its folder if there is none,
        and return its path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.native.save(path)
        return path

    def json(self) -> str:
        """The profile as JSON."""
        return self.native.json()

    @functools.cached_property
    def parsed(self) -> dict[str, Any]:
        """The profile as JSON, read."""
        return json.loads(self.native.json())

    @property
    def rows(self) -> int:
        """Rows read."""
        return self.native.rows

    @property
    def samples(self) -> list[Sample]:
        """How the rows of each source read were chosen, as ``rf.Data``'s ``sample`` says: None for every
        row, a float for a share of them, an int for the first so many."""
        return list(self.parsed["samples"])

    def learned(self, address: str) -> dict[str, Any]:
        """What the type of the field at ``address`` measured, such as ``learned("/plan")``.

        A Category, Set, Group, Enum or Boolean has its ``labels``, as Python values, and beside them their
        ``counts``: how often the profile read each, and training since. A Number, Duration or Ordinal has
        ``raw``, the ``count``, ``mean``, ``var`` and ``std`` of its values, and ``log``, those of their
        signed logarithms. The rest is as its type keeps it.
        """
        field = next((field for field in self.parsed["fields"] if field["address"] == address), None)
        if field is None:
            raise KeyError(f"the profile measured no field at {address!r}")
        found = dict(field["learned"] or {})
        if field["kind"] == "boolean":
            found = {"labels": [False, True], **found}
        elif field["kind"] == "enum":
            found = {"labels": field["options"]["values"], **found}
        if "labels" in found:
            found["labels"] = [label(written) for written in found["labels"]]
        for lane in ("raw", "log"):
            if lane in found:
                found[lane] = {**found[lane], "std": math.sqrt(found[lane]["var"])}
        return found

    def table(self) -> pl.DataFrame:
        """One row per field: its address and type, how many of its cells were in each state, and what its
        type measured, as JSON."""
        rows = [
            {
                "field": field["address"],
                "type": field["kind"],
                **{state: field["states"][state] for state in STATES},
                "learned": json.dumps(field["learned"]),
            }
            for field in self.parsed["fields"]
        ]
        return pl.DataFrame(rows, schema=TABLE)

    def lists(self) -> pl.DataFrame:
        """One row per branch, the root's first: its length, how many lists were read and how many records
        they kept, how many places they padded, how long lists were before they were cut, how many were cut,
        and the most tokens one held. The root's lists are its rows, of one record each.

        ``p50``, ``p90`` and ``p99`` are the lengths that 50%, 90% and 99% of the lists stay within, to about
        one list in a hundred, and ``longest`` the longest of all: what to choose a branch's ``length`` by."""
        rows = []
        lengths = self.native.lengths(list(PERCENTILES.values()))
        for found, reached in zip(self.parsed["lists"], lengths, strict=True):
            room = found["length"] if found["length"] is not None else found["longest"]
            padded = max(found["lists"] * room - found["records"], 0)
            names = ("length", "lists", "records", "longest", "over", "tokens")
            spread = {name: None if at is None else round(at) for name, at in zip(PERCENTILES, reached, strict=True)}
            counts = {name: found[name] for name in names}
            rows.append({"branch": found["address"], **counts, "padded": padded, **spread})
        return pl.DataFrame(rows, schema=LISTS)

    def merge(self, other: Profile) -> Profile:
        """This profile and ``other``, a profile of other rows of the same model's fields, as one: counts add
        up, and each type merges what it measured, as if one pass had read both."""
        return Profile(self.native.merge(other.native))

    def drift(self, reference: Profile) -> pl.DataFrame:
        """How far the data of this profile moved from ``reference``'s, by field and by list.

        A field has a row for its ``states``, the shares of its records with a value, without one and with
        one that means nothing, and one for its ``values`` if its type compares them. A branch has a row for
        the ``lengths`` of its lists, under the type ``list``. ``score`` runs from 0, the same, to 1, nothing
        in common, less what sampling alone gives two samples of the same data at most, about ninety-nine times
        in a hundred: fresh samples almost always score nothing. ``measures`` holds the numbers behind it, such
        as ``ks``, the largest gap between two cumulative shares, ``noise``, what sampling gives it at most,
        ``times_noise``, how many times that it is (under 1 is chance, and over 2 almost certainly is not), or
        ``unseen``, the share of values the reference never saw. A Category, Set or Group also has
        ``vanished_mass``, the share of the reference's values on labels this profile never saw, and
        ``missed_from_current`` and ``missed_from_reference``, how surprising it is, in powers of ten, that one
        side saw none of the labels it lacks: 0 where chance explains it. A ``values`` row of numbers, durations
        or ordinals also has ``mean_z`` and ``log_mean_z``, Welch's z of how far the mean of the values and of
        their logarithms moved, and ``log_sd_ratio``, the natural logarithm of how many times as widely they
        spread, each left out where there is no spread to compare by. The two z are left out too where a side
        holds fewer than 30 values, as a few skewed values often read as moved when they did not, and the
        ratio where one holds fewer than two. These z take rows or records (inside a list, records) to be
        independent of each other, so where they come in clumps, such as many orders of one customer, they read
        further beyond chance than they are, and heavy tails can overstate them too.
        """
        rows = json.loads(self.native.drift(reference.native))
        found = [
            {
                "field": row["address"],
                "type": row["kind"],
                "part": row["part"],
                "score": row["score"],
                "measures": [{"name": name, "value": value} for name, value in row["measures"].items()],
            }
            for row in rows
        ]
        return pl.DataFrame(found, schema=DRIFT)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Profile) and self.native == other.native

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, ...]:
        return (Profile.from_json, (self.json(),))

    def __rich_repr__(self) -> rich.repr.Result:
        yield "rows", self.rows
        yield "fields", len(self.parsed["fields"])
        yield "branches", len(self.parsed["lists"])
