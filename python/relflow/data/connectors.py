"""Where ``rf.Data`` reads from, and the files that predictions go to. A connector has a ``schema`` and a number of
``parts``, and ``read`` gives the batches of one part: of the columns named, at most ``rows`` rows each. Whatever it
raises reaches the caller as it is."""

from __future__ import annotations
import configparser

import glob
import os
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from itertools import batched, chain
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

import polars as pl
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from relflow import native

ROWS = 4096
"""Records that a generator's are turned into Arrow at a time."""
GROUP = 1 << 17
"""Rows at least in a row group of a Parquet file that predictions are written to."""
FORMATS = {
    ".parquet": "parquet",
    ".pq": "parquet",
    ".arrow": "ipc",
    ".ipc": "ipc",
    ".feather": "ipc",
    ".csv": "csv",
    ".json": "json",
    ".jsonl": "json",
    ".ndjson": "json",
    ".orc": "orc",
}
"""The formats of files by their suffixes."""
CSV = ds.CsvFileFormat(convert_options=pacsv.ConvertOptions(null_values=[""], strings_can_be_null=True))
"""How CSV is read: an empty text is a missing one, as an empty number is."""


class Connector(Protocol):
    parts: int
    schema: pa.Schema

    def read(self, part: int, columns: list[str], rows: int) -> Iterator[pa.RecordBatch]: ...


type Opened = Connector | native.Source


def is_url(location: str) -> bool:
    return re.match(r"[A-Za-z0-9+.-]+://", location) is not None


def are_records(value: Any) -> bool:
    """Whether a value is records in a list, each a mapping of columns to values."""
    return isinstance(value, list | tuple) and len(value) > 0 and isinstance(value[0], Mapping)


def listed(files: Any) -> list[str]:
    """One file, or each of a list of them."""
    several = files if isinstance(files, list | tuple) else [files]
    if not several:
        raise ValueError("the list of files is empty")
    return [os.fspath(file) for file in several]


def reader(data: Any, what: str = "the data") -> pa.RecordBatchReader:
    """Anything Arrow reads, streamed. ``what`` says what it is, for errors."""
    if isinstance(data, pl.DataFrame):
        data = data.to_arrow()  # Its Arrow stream holds string views, which arrow-rs refuses.
    elif are_records(data):
        data = pa.Table.from_pylist(list(data))
    if not hasattr(data, "__arrow_c_stream__"):
        kind = type(data).__name__
        raise TypeError(f"{what} is {kind}, which Arrow cannot read. Use an Arrow table or a Polars frame")
    return pa.RecordBatchReader.from_stream(data)


def held(data: Any) -> native.Source:
    """Data read into memory whole."""
    return native.Source.hold(reader(data).read_all())


def format_of(path: str) -> str | None:
    """The format that a file's suffix names, whatever query its URL ends with."""
    return FORMATS.get(Path(urlsplit(path).path if is_url(path) else path).suffix.lower())


def expand(path: str) -> list[str]:
    """The files that a glob matches, sorted, or the path itself if it is none."""
    if not glob.has_magic(path):
        return [path]
    if found := sorted(file for file in glob.glob(path, recursive=True) if os.path.isfile(file)):
        return found
    raise ValueError(f"'{path}' matches no files. Check the pattern")


def local(paths: list[str]) -> Opened:
    """Files on this machine. Rust reads Parquet, a row group at a time and only the columns a model needs, down to the
    fields of nested records. Folders and other formats go through ``pyarrow.dataset``."""
    paths = [file for path in paths for file in expand(path)]
    return native.Source.files(paths) if all(format_of(path) == "parquet" for path in paths) else datasets(paths)


def remote(urls: list[str]) -> Opened:
    """Files in object stores. As for ``local``, but that Rust reads folders and globs of Parquet too."""
    if not all(format_of(url) in (None, "parquet") for url in urls):
        return datasets(urls)
    amazon = any(urlsplit(url).scheme in ("s3", "s3a") for url in urls)
    return native.Source.remote(urls, list(saved_by_aws().items()) if amazon else [])


AWS = {
    "aws_access_key_id": "AWS_ACCESS_KEY_ID",
    "aws_secret_access_key": "AWS_SECRET_ACCESS_KEY",
    "aws_session_token": "AWS_SESSION_TOKEN",
}
"""The keys of a profile that ``aws configure`` saves, and the variables that hold them in an environment."""


def saved_by_aws() -> dict[str, str]:
    """What the profile in use holds under ``~/.aws`` that the environment does not: its keys, unless the environment
    has some way to get keys, and its region."""
    profile = os.environ.get("AWS_PROFILE") or "default"
    found: dict[str, str] = {}
    for variable, name, section in (
        ("AWS_CONFIG_FILE", "config", profile if profile == "default" else f"profile {profile}"),
        ("AWS_SHARED_CREDENTIALS_FILE", "credentials", profile),
    ):
        parser = configparser.RawConfigParser()
        parser.read(os.environ.get(variable) or os.path.expanduser(f"~/.aws/{name}"), encoding="utf-8")
        found |= dict(parser[section]) if section in parser else {}
    settings = {}
    if "region" in found and not os.environ.keys() & {"AWS_REGION", "AWS_DEFAULT_REGION"}:
        settings["AWS_REGION"] = found["region"]
    ways = {"AWS_ACCESS_KEY_ID", "AWS_WEB_IDENTITY_TOKEN_FILE", "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI"}
    if os.environ.keys() & (ways | {"AWS_CONTAINER_CREDENTIALS_FULL_URI", "AWS_SKIP_SIGNATURE"}):
        return settings
    others = found.keys() & {"credential_process", "role_arn", "sso_session", "sso_start_url"}
    if others and "aws_access_key_id" not in found:
        raise ValueError(
            f"the AWS profile '{profile}' has no keys but a {min(others)}, which AWS's own tools turn into some. "
            f'Put them in the environment: eval "$(aws configure export-credentials --profile {profile} --format env)"'
        )
    return settings | {variable: found[name] for name, variable in AWS.items() if name in found}


def datasets(paths: list[str]) -> Fragments:
    """Files that ``pyarrow.dataset`` reads, in the format that each one's suffix names."""
    formats = [format_of(path) or "parquet" for path in paths]
    found = [ds.dataset(path, format={"csv": CSV}.get(name, name)) for path, name in zip(paths, formats, strict=True)]
    if other := next((path for path, one in zip(paths, found, strict=True) if one.schema != found[0].schema), None):
        raise ValueError(f"'{paths[0]}' and '{other}' have different columns")
    return Fragments(found)


def gathered(tables: Iterable[pa.Table], rows: int) -> Iterator[pa.Table]:
    """The same rows in tables of at least ``rows`` each, but for the last."""
    held: list[pa.Table] = []
    for table in tables:
        held.append(table)
        if sum(map(len, held)) >= rows:
            yield pa.concat_tables(held)
            held = []
    if held:
        yield pa.concat_tables(held)


def write(tables: Iterable[pa.Table], path: str | os.PathLike[str]) -> None:
    """Write tables to one file as they come, one of them at least, in the format its suffix names."""
    tables = iter(tables)
    first = next(tables)
    tables = chain([first], tables)
    match format_of(os.fspath(path)):
        case "parquet":
            # Lists keep the name that predictions give their items, so that the file reads back as they were.
            settings = {"compression": "zstd", "compression_level": 1, "use_compliant_nested_type": False}
            writer = pq.ParquetWriter(path, first.schema, **settings)
            # Each table becomes a row group, and batches of predictions would make small ones.
            tables = gathered(tables, GROUP)
        case "ipc":
            writer = pa.ipc.new_file(path, first.schema)
        case "csv":
            writer = pacsv.CSVWriter(path, first.schema)
        case "json":
            with open(path, "wb") as file:
                for table in tables:
                    pl.from_arrow(table).write_ndjson(file)
            return
        case _:
            raise ValueError(f"cannot write '{path}'. Name a file that ends with .parquet, .arrow, .jsonl or .csv")
    with writer:
        for table in tables:
            writer.write_table(table)


class Fragments:
    """``pyarrow.dataset``s of the same columns, a fragment a part."""

    def __init__(self, datasets: list[ds.Dataset]) -> None:
        self.schema = datasets[0].schema
        self.fragments = [fragment for dataset in datasets for fragment in dataset.get_fragments()]
        self.parts = len(self.fragments)

    def read(self, part: int, columns: list[str], rows: int) -> Iterator[pa.RecordBatch]:
        yield from self.fragments[part].to_batches(schema=self.schema, columns=columns, batch_size=rows)


class Lazy:
    """A Polars query, run afresh on every pass and streamed."""

    parts = 1

    def __init__(self, query: pl.LazyFrame) -> None:
        self.query, self.schema = query, query.head(0).collect().to_arrow().schema

    def read(self, part: int, columns: list[str], rows: int) -> Iterator[pa.RecordBatch]:
        for frame in self.query.select(columns).collect_batches(chunk_size=rows):
            yield from frame.to_arrow().to_batches()


class Query:
    """A DuckDB query, run afresh on every pass on a connection of its own."""

    parts = 1

    def __init__(self, sql: str, database: str | os.PathLike[str], parameters: Any, config: Any) -> None:
        self.sql, self.parameters, self.config = sql, parameters, dict(config or {})
        self.database = ":memory:" if database == ":memory:" else str(Path(database).expanduser().absolute())
        with self.connect() as connection:
            self.schema = self.relation(connection).limit(0).to_arrow_table().schema

    def connect(self) -> Any:
        import duckdb

        connection = duckdb.connect(self.database, read_only=self.database != ":memory:", config=self.config)
        statements = connection.extract_statements(self.sql)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            connection.close()
            raise ValueError("a DuckDB query runs exactly one SELECT, which may start with WITH")
        return connection

    def relation(self, connection: Any) -> Any:
        return connection.sql(self.sql, params=self.parameters)

    def read(self, part: int, columns: list[str], rows: int) -> Iterator[pa.RecordBatch]:
        with self.connect() as connection:
            yield from self.relation(connection).to_arrow_reader(rows)


class Generated:
    """Records that a function makes afresh on every pass."""

    parts = 1

    def __init__(self, make: Callable[[], Any], schema: pa.Schema | None) -> None:
        if not callable(make) or isinstance(make, type) or hasattr(make, "__arrow_c_stream__"):
            kind = type(make).__name__
            raise TypeError(
                f"generator takes a function that makes records afresh, as in lambda: records(...), not {kind}"
            )
        self.make, self.declared, self.known = make, schema is not None, schema
        self.previous: Any = None
        self.begun: Iterator[pa.RecordBatch] | None = None
        """What was made to tell the columns, which the first pass reads."""

    @property
    def schema(self) -> pa.Schema:
        if self.known is None:
            batches = self.batches()
            first = next(batches)
            self.known, self.begun = first.schema, chain([first], batches)
        return self.known

    def read(self, part: int, columns: list[str], rows: int) -> Iterator[pa.RecordBatch]:
        begun, self.begun = self.begun, None
        yield from begun or self.batches()

    def batches(self) -> Iterator[pa.RecordBatch]:
        """Call the function, and read what it makes."""
        made = self.make()
        if not isinstance(made, Iterator) or hasattr(made, "__arrow_c_stream__"):
            yield from reader(made, "what a generator's function returned")
            return
        if made is self.previous:
            raise TypeError(
                "a generator's function gave back the iterator it gave last time, which is used up. Make a fresh one "
                "each time, as in lambda: records(...)"
            )
        self.previous = made
        first = next(made, None)
        if first is None and self.known is None:
            raise ValueError("a generator's function made no records. Declare its schema= to read nothing")
        items = chain([first], made) if first is not None else iter([])
        if isinstance(first, Mapping):
            yield from (self.batch(list(records)) for records in batched(items, ROWS))
        else:
            yield from (batch for item in items for batch in reader(item, "what a generator's function yielded"))

    def batch(self, records: list[Mapping[str, Any]]) -> pa.RecordBatch:
        """Records as one batch, with the columns of the first ones unless they are declared."""
        if self.known is None:
            batch = pa.RecordBatch.from_pylist(records)
            if empty := [field.name for field in batch.schema if pa.types.is_null(field.type)]:
                raise TypeError(f"the first records leave {', '.join(empty)} empty. Declare the generator's schema=")
            self.known = batch.schema
            return batch
        try:
            return pa.RecordBatch.from_pylist(records, schema=self.known)
        except (TypeError, ValueError) as error:
            given = "the declared schema" if self.declared else "the first records"
            raise TypeError(f"records of a generator do not match {given}: {error}") from error
