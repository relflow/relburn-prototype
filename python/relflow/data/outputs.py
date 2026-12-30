"""The files that predictions go to. One that is there already keeps its rows, and gets the new ones after them."""

from __future__ import annotations

import contextlib
import csv
import json
import os
import shutil
import uuid
from collections.abc import Callable, Iterable
from functools import partial
from itertools import chain, zip_longest
from pathlib import Path
from typing import IO, Any, Protocol

import polars as pl
import pyarrow as pa
import pyarrow.csv as pacsv

from relflow import native
from relflow.data.connectors import format_of, is_url


class Output(Protocol):
    """A file that is written table by table."""

    def write(self, table: pa.Table) -> None: ...

    def close(self) -> None: ...


class Json:
    """JSON lines, an object for each row."""

    def __init__(self, path: Path, schema: pa.Schema, before: Path | None) -> None:
        if before is not None:
            with before.open(encoding="utf-8-sig") as file:
                try:
                    line = json.loads(file.readline())
                except ValueError as error:
                    raise ValueError("its first line is not JSON") from error
            agree(line, pl.Struct(pl.from_arrow(schema.empty_table()).schema))
        self.file = lines(path, before)

    def write(self, table: pa.Table) -> None:
        pl.from_arrow(table).write_ndjson(self.file)

    def close(self) -> None:
        self.file.close()


class Csv:
    """CSV, which holds no records: what a target predicts goes to columns such as ``churn.probability``."""

    def __init__(self, path: Path, schema: pa.Schema, before: Path | None) -> None:
        schema = self.flat(schema.empty_table()).schema
        if lists := [field.name for field in schema if pa.types.is_nested(field.type)]:
            raise ValueError(
                f"CSV holds no lists, and '{lists[0]}' is one. Name a file that ends with .parquet, .arrow or .jsonl, "
                "or take the list apart in a postprocessor"
            )
        if before is not None:
            with before.open(encoding="utf-8-sig", newline="") as file:
                same(next(csv.reader(file)), schema.names)
        self.file = lines(path, before)
        self.writer = pacsv.CSVWriter(
            self.file, schema, write_options=pacsv.WriteOptions(include_header=before is None)
        )

    @staticmethod
    def flat(table: pa.Table) -> pa.Table:
        while any(pa.types.is_struct(field.type) for field in table.schema):
            table = table.flatten()
        return table

    def write(self, table: pa.Table) -> None:
        self.writer.write_table(self.flat(table))

    def close(self) -> None:
        self.writer.close()
        self.file.close()


OUTPUTS: dict[str | None, Callable[[Path, pa.Schema, Path | None], Output]] = {
    "parquet": partial(native.Writer, parquet=True),
    "ipc": partial(native.Writer, parquet=False),
    "json": Json,
    "csv": Csv,
}
"""How each format starts a file, with the rows of another first if one is given. A ``ValueError`` says where the
columns of the two part."""


def lines(path: Path, before: Path | None) -> IO[bytes]:
    """A file of text to write to, after a copy of another."""
    if before is None:
        return path.open("wb")
    shutil.copyfile(before, path)
    file = path.open("rb+")
    file.seek(-1, os.SEEK_END)
    if file.read(1) != b"\n":
        file.write(b"\n")
    return file


def same(theirs: list[str], ours: list[str]) -> None:
    """Refuse a file whose columns are not those of the predictions."""
    for one, other in zip_longest(theirs, ours):
        if other is None:
            raise ValueError(f"it also has '{one}'")
        if one is None:
            raise ValueError(f"they also have '{other}'")
        if one != other:
            raise ValueError(f"it has '{one}' where they have '{other}'")


KINDS = {dict: "an object", list: "a list", bool: "true or false", float: "a number", str: "a text"}
"""What JSON calls the values that Python reads from it."""


def agree(value: Any, kind: pl.DataType, name: str = "") -> None:
    """Refuse a line of JSON, or the value ``name`` in one, that is not of a type. Null does not say what it is, nor
    does an empty list."""
    if value is None or kind == pl.Null:
        return
    number = kind.is_integer() or kind.is_float()
    wanted = float if number else bool if kind == pl.Boolean else str
    if kind.is_nested():
        wanted = dict if isinstance(kind, pl.Struct) else list
    found = float if type(value) is int else type(value)
    if found is not wanted:
        what = f"its '{name}'" if name else "its first line"
        raise ValueError(f"{what} is {KINDS[found]} where they have {KINDS[wanted]}")
    if isinstance(kind, pl.Struct):
        within = f"{name}." if name else ""
        same([f"{within}{key}" for key in value], [f"{within}{field.name}" for field in kind.fields])
        for field in kind.fields:
            agree(value[field.name], field.dtype, f"{within}{field.name}")
    elif isinstance(kind, pl.List | pl.Array):
        for item in value[:1]:
            agree(item, kind.inner, name)


def state(path: Path) -> tuple[int, ...] | None:
    """What changes when a file does. None if there is no file, or none that holds something."""
    try:
        found = path.stat()
    except FileNotFoundError:
        return None
    return (found.st_ino, found.st_size, found.st_mtime_ns) if found.st_size else None


def write(tables: Iterable[pa.Table], path: str | os.PathLike[str]) -> None:
    """Write tables to one file as they come, one of them at least, in the format its suffix names. A file that is there
    keeps its rows and gets these after them, unless it is of another format or has other columns.

    The rows go to a file beside it that takes its place at the end, so a job that fails leaves it as it was.
    """
    if is_url(os.fspath(path)):
        raise ValueError(f"predictions go to files on this machine, not to '{path}'. Write one, and copy it there")
    start = OUTPUTS.get(format_of(os.fspath(path)))
    if start is None:
        raise ValueError(f"cannot write '{path}'. Name a file that ends with .parquet, .arrow, .jsonl or .csv")
    tables = iter(tables)
    first = next(tables)
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    aside = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.partial")
    before, output = state(path), None
    try:
        aside.touch(exist_ok=False)
        if path.exists():
            shutil.copymode(path, aside)
        try:
            output = start(aside, first.schema, path if before else None)
        except ValueError as error:
            raise ValueError(f"'{path}' cannot take these predictions: {error}") from error
        for table in chain([first], tables):
            output.write(table)
        output.close()
    except BaseException:
        if output is not None:
            with contextlib.suppress(Exception):
                output.close()
        aside.unlink(missing_ok=True)
        raise
    if state(path) != before:
        raise RuntimeError(f"'{path}' changed while these predictions were made, so they are in '{aside}' instead")
    aside.replace(path)
