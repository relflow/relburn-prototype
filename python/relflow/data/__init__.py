"""A model's data: ``rf.Data``.

``rf.Data(data)`` reads data by its type: a path or a URL, a Polars frame, Arrow data, or a function that makes records
afresh. ``rf.Data.<module>(...)`` names a module, for what the data cannot say: credentials, a format, or SQL. A Data
never changes once made, and nothing is read until a model's method starts and opens it, afresh for every method, so
that one Data can go to several.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from functools import cache
from typing import Any, Protocol, Self, TypedDict, Unpack

import polars as pl
import pyarrow as pa
import pyarrow.dataset as ds

from relflow import native
from relflow.data import connectors
from relflow.given import check, written

__all__ = ["Data"]


class ArrowStream(Protocol):
    """Anything with an Arrow C stream: a pyarrow table, batch or reader, a pandas frame, a DuckDB relation."""

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...


type Rows = Sequence[Mapping[str, Any]]
"""Records in memory, each a mapping of columns to values."""
type Records = Iterable[Mapping[str, Any]] | Iterable[ArrowStream] | ArrowStream | Rows
"""What a generator's function makes: records one at a time, Arrow data, or batches of it."""
type Paths = str | os.PathLike[str] | Sequence[str | os.PathLike[str]]
"""Files on this machine: one path, or several."""
type Urls = str | Sequence[str]
"""Files in an object store: one URL, or several."""
type Bare = Paths | Urls | pl.DataFrame | pl.LazyFrame | ArrowStream | ds.Dataset | Rows | Callable[[], Records]
"""Data that a model's methods read as ``rf.Data(data)``."""
type Sample = float | int | None
"""How much of its data a pass reads: a share of the rows as a float, a number of rows as an int, or all."""


class Reading(TypedDict, total=False):
    """How a Data is read, whatever it is."""

    sample: Sample
    readers: int | None
    chunk: int | None


SAMPLED = frozenset({"fit", "validate", "profile"})
"""The methods that read as much of their data as its ``sample`` says: the others read all of it."""


class Data:
    """A model's data: what to read and how, made once and read afresh by every method it goes to.

    Args:
        data: A path or URL, a Polars frame, Arrow data, records in a list, or a function that makes
            records afresh. Name a module for anything else, such as ``rf.Data.duckdb(sql)``.
        sample: How much of it fit, validate and profile read, all of it if not given: a float above 0 and at
            most 1 is the chance that each row is read, and an int the most rows read, an epoch's first after
            shuffling for fit, and the first in order otherwise.
        readers: Parts of the source read at once. A part is a file's row group, a file, or a fragment.
        chunk: Most rows read from the source at a time. Parquet reads fewer where rows are large.
    """

    __slots__ = ("_module", "_open", "_reading")

    def __init__(self, data: Bare, /, **reading: Unpack[Reading]) -> None:
        if isinstance(data, Data):
            raise TypeError("rf.Data takes data, not another rf.Data. Pass that one as it is")
        module = getattr(Data, claimed(data))
        for name, value in ((name, getattr(module(data, **reading), name)) for name in Data.__slots__):
            object.__setattr__(self, name, value)

    @classmethod
    def _made(cls, module: str, open: Callable[[], connectors.Opened], reading: Reading) -> Self:
        """The Data of one module, which ``open`` reads for every method that starts."""
        if unknown := sorted(reading.keys() - Reading.__annotations__):
            raise TypeError(f"rf.Data.{module}() got an unexpected keyword argument {unknown[0]!r}")
        check("data", "rf.Data", **{name: reading.get(name) for name in Reading.__annotations__})
        made = cls.__new__(cls)
        given = {name: written(value, name) for name, value in reading.items() if value is not None}
        for name, value in (("_module", module), ("_open", open), ("_reading", given)):
            object.__setattr__(made, name, value)
        return made

    @classmethod
    def local(cls, path: Paths, /, **reading: Unpack[Reading]) -> Self:
        """Files on this machine: a file, a folder, or a glob such as ``orders/*.parquet``, or a list of these, read in
        its order.

        relflow reads Parquet itself, a row group at a time and only in the columns the model's fields need.
        Folders, CSV, JSON lines, Arrow IPC and ORC go through ``pyarrow.dataset``, a file at a time. Files that need
        settings are a scan of Polars, ``rf.Data(pl.scan_csv("orders.csv", separator=";"))``, or a dataset of pyarrow.
        """
        paths = connectors.listed(path)
        for one in paths:
            if connectors.is_url(one):
                raise ValueError(f"'{one}' is a URL. Read it with rf.Data.remote")
        return cls._made("local", lambda: connectors.local(paths), reading)

    @classmethod
    def remote(cls, url: Urls, /, **reading: Unpack[Reading]) -> Self:
        """Files in an object store, named by a URL such as ``s3://shop/orders/``, ``gs://``, ``az://`` or ``https://``:
        a file, a folder, or a glob, or a list of these, read in its order.

        relflow reads Parquet itself, a row group at a time across readers and only in the columns the model's
        fields need. Credentials and settings come from the environment, such as ``AWS_ACCESS_KEY_ID``,
        ``GOOGLE_APPLICATION_CREDENTIALS`` and ``AZURE_STORAGE_ACCOUNT_NAME``, and for S3 also from what
        ``aws configure`` saved. Other files are read as ``local`` reads them.
        """
        urls = connectors.listed(url)
        for one in urls:
            if not connectors.is_url(one):
                raise ValueError(f"'{one}' has no scheme such as s3://. Read a path on this machine with rf.Data.local")
        return cls._made("remote", lambda: connectors.remote(urls), reading)

    @classmethod
    def polars(cls, frame: pl.DataFrame | pl.LazyFrame, /, **reading: Unpack[Reading]) -> Self:
        """A Polars DataFrame, or a LazyFrame, whose query runs again on every pass."""
        if isinstance(frame, pl.LazyFrame):
            return cls._made("polars", lambda: connectors.Lazy(frame), reading)
        return cls._made("polars", cache(lambda: connectors.held(frame)), reading)

    @classmethod
    def arrow(cls, data: ArrowStream | ds.Dataset | Rows, /, **reading: Unpack[Reading]) -> Self:
        """Arrow data: a table, record batch, reader or dataset, anything else with an ``__arrow_c_stream__``, such as a
        pandas frame or a DuckDB relation, or records in a list, each a mapping of columns to values.

        A dataset is read a fragment at a time on every pass. Anything else is read into memory once, when a model's
        method first opens it.
        """
        if isinstance(data, ds.Dataset):
            return cls._made("arrow", lambda: connectors.Fragments([data]), reading)
        return cls._made("arrow", cache(lambda: connectors.held(data)), reading)

    @classmethod
    def generator(
        cls, make: Callable[[], Records], /, *, schema: pa.Schema | None = None, **reading: Unpack[Reading]
    ) -> Self:
        """Records that a function makes afresh on every pass: anything Arrow reads, record batches it yields, or records
        it yields one at a time, each a mapping of columns to values, such as
        ``{"age": 41, "orders": [{"amount": 12.5}]}``.

        Records are read 4,096 at a time. Their columns are those of the first ones, unless declared.

        Args:
            schema: The columns of the records.
        """
        if schema is not None and not isinstance(schema, pa.Schema):
            raise TypeError(f"schema must be an Arrow schema, as pa.schema(...) makes, not {type(schema).__name__}")
        made = connectors.Generated(make, schema)
        return cls._made("generator", lambda: made, reading)

    @classmethod
    def duckdb(
        cls,
        sql: str,
        /,
        *,
        database: str | os.PathLike[str] = ":memory:",
        parameters: Sequence[Any] | Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
        **reading: Unpack[Reading],
    ) -> Self:
        """The rows of one DuckDB query, run afresh on every pass on a connection of its own: one SELECT, which may
        start with WITH, such as ``SELECT * FROM read_parquet('orders/*.parquet') ORDER BY id``. Order the rows if their
        order matters.

        Args:
            database: A DuckDB file, opened read-only. Without one, the database is empty and in memory, which suits
                queries over files.
            parameters: Values for the query's ``?`` or ``$name`` placeholders.
            config: DuckDB's settings, such as ``{"threads": 4}``.
        """
        return cls._made("duckdb", lambda: connectors.Query(sql, database, parameters, config), reading)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("an rf.Data never changes once made. Make another")

    __delattr__ = __setattr__  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"rf.Data.{self._module}({', '.join(['...', *(f'{k}={v!r}' for k, v in self._reading.items())])})"


MODULES = ("local", "remote", "polars", "arrow", "generator", "duckdb")
"""The modules of ``rf.Data``, by name."""


def claimed(data: Any) -> str:
    """The module that reads data of this type."""
    several = isinstance(data, list | tuple)
    files = data if several and data else [data]
    if all(isinstance(file, str) and connectors.is_url(file) for file in files):
        return "remote"
    if all(isinstance(file, os.PathLike) or isinstance(file, str) and not connectors.is_url(file) for file in files):
        return "local"
    if isinstance(data, pl.DataFrame | pl.LazyFrame):
        return "polars"
    if isinstance(data, ds.Dataset) or hasattr(data, "__arrow_c_stream__") or connectors.are_records(data):
        return "arrow"
    if callable(data) and not isinstance(data, type):
        return "generator"
    if isinstance(data, Iterator):
        why = (
            "an iterator can be read only once, and training reads its data every epoch. Pass a function that makes it "
            "afresh, as in lambda: records(...)"
        )
    elif several:
        why = (
            "a list holds files, or records. Files are all paths on this machine, or all URLs, and a record is a "
            "mapping of columns to values"
        )
    else:
        why = (
            f"rf.Data cannot tell how to read {type(data).__name__}. It reads paths, URLs, Polars frames, Arrow data and "
            "functions that make records. Name a module for anything else, as in rf.Data.duckdb(sql)"
        )
    raise TypeError(why)


def opened(data: Any, method: str | None = None) -> native.Source:
    """The data a model's method reads, opened afresh, or without a method only to be looked at. Bare data is read as
    ``rf.Data(data)`` reads it."""
    data = data if isinstance(data, Data) else Data(data)
    if method is not None and method not in SAMPLED and "sample" in data._reading:
        raise ValueError(
            f"{method} reads all of its data, and this rf.Data sets sample, which only fit, validate and "
            "profile take. Make one without it"
        )
    source = data._open()
    source = source if isinstance(source, native.Source) else native.Source.python(source)
    return source.reading(data._reading.get("readers"), data._reading.get("chunk"))


def taken(data: Any) -> Sample:
    """How much of its data a pass of fit, validate or profile reads: an int is a number of rows, a float a share of
    them, and None all of them."""
    return data._reading.get("sample") if isinstance(data, Data) else None
