"""Processors: steps around the model, in terms of whole frames.

A processor belongs to the model it was declared on. Training, prediction and serving all run it, and
a saved model remembers it, so requests cannot be prepared differently from the training data.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Literal, Self

import polars as pl
import pyarrow as pa

__all__ = ["Processor", "postprocess", "preprocess"]


def arrow(value: Any, what: str) -> pa.Table | pa.RecordBatchReader:
    """Read anything that speaks Arrow, or a list of plain rows."""
    if isinstance(value, pa.Table | pa.RecordBatchReader):
        return value
    if isinstance(value, pa.RecordBatch):
        return pa.Table.from_batches([value])
    if hasattr(value, "__arrow_c_stream__"):
        return pa.RecordBatchReader.from_stream(value)
    if isinstance(value, Sequence) and value and all(isinstance(row, Mapping) for row in value):
        return pa.Table.from_pylist(list(value))
    raise TypeError(f"{what} is {type(value).__name__}, which Arrow cannot read. Use an Arrow table or a Polars frame")


class Processor:
    """A function from one frame to another, with the arguments bound to it."""

    def __init__(
        self,
        function: Callable[..., Any],
        stage: Literal["preprocess", "postprocess"],
        fields: Sequence[str] | None = None,
        bound: dict[str, Any] | None = None,
    ) -> None:
        self.function, self.stage, self.bound = function, stage, dict(bound or {})
        self.fields = None if fields is None else [field if field.startswith("/") else f"/{field}" for field in fields]
        functools.update_wrapper(self, function)
        first, *rest = inspect.signature(function).parameters.values()
        names = {parameter.name for parameter in rest}
        if unknown := self.bound.keys() - names:
            raise TypeError(f"{stage} '{self.name}' takes no argument '{min(unknown)}'")
        hint = typing.get_type_hints(function).get(first.name) if first.annotation is not first.empty else None
        self.arrow = getattr(hint, "__module__", "").startswith("pyarrow")

    @property
    def name(self) -> str:
        return getattr(self.function, "__qualname__", type(self.function).__name__)

    def partial(self, **arguments: Any) -> Self:
        """The same processor with more of its arguments settled. They are saved with the model."""
        return type(self)(self.function, self.stage, self.fields, {**self.bound, **arguments})

    def __call__(self, table: Any, **arguments: Any) -> Any:
        return self.function(table, **{**self.bound, **arguments})

    def run(self, table: pa.Table) -> pa.Table:
        """Run on an Arrow table, given as the function wants it, and read whatever comes back as one."""
        made = self(table if self.arrow else pl.from_arrow(table))
        if made is None:
            raise TypeError(f"{self.stage} '{self.name}' returned nothing. Return the table, even if it has no rows")
        made = arrow(made, f"what {self.stage} '{self.name}' returned")
        return made.read_all() if isinstance(made, pa.RecordBatchReader) else made

    def batch(self, batch: pa.RecordBatch) -> pa.RecordBatch:
        """Run on one record batch."""
        table = self.run(pa.Table.from_batches([batch])).combine_chunks()
        batches = table.to_batches()
        return batches[0] if batches else pa.RecordBatch.from_pylist([], table.schema)

    def __reduce__(self) -> tuple[Any, ...]:
        """It pickles as a saved model names it, as its module holds the processor under the function's name."""
        return restore, (self.reference(), self.stage)

    def __deepcopy__(self, _: Any) -> Self:
        """Itself, as it never changes."""
        return self

    def reference(self) -> dict[str, Any]:
        """Where a saved model finds this processor again."""
        module, name = self.function.__module__, self.function.__qualname__
        if "<" in name:
            raise ValueError(
                f"{self.stage} '{name}' cannot be saved, because nothing can import it. Move it to a module"
            )
        return {"module": module, "name": name, "bound": self.bound}


def restore(reference: dict[str, Any], stage: str) -> Processor:
    """Import a processor that a saved model names."""
    place = f"{reference['module']}:{reference['name']}"
    try:
        found: Any = importlib.import_module(reference["module"])
        for name in reference["name"].split("."):
            found = inspect.getattr_static(found, name)
    except (ImportError, AttributeError) as error:
        raise ImportError(f"the model needs the {stage} '{place}', which cannot be imported: {error}") from error
    # Only what was written to be a processor runs, whatever a model file names.
    if not isinstance(found, Processor):
        why = f"the model needs the {stage} '{place}', which is no longer decorated with @rf.{stage}"
        raise ImportError(why)  # noqa: TRY004
    return found.partial(**reference["bound"])


def decorate(function: Any, stage: Literal["preprocess", "postprocess"], fields: Sequence[str] | None = None) -> Any:
    """The processor a decorated function becomes, or what makes one, where the decorator was called first."""
    if function is None:
        return lambda function: Processor(function, stage, fields)
    return Processor(function, stage, fields)


def preprocess(function: Any = None, *, fields: Sequence[str] | None = None) -> Any:
    """Decorate a function that prepares rows before the model reads them.

    It takes a ``polars.DataFrame``, or a ``pyarrow.Table`` if its first parameter is annotated so, and returns
    either. It runs on a chunk of rows at a time, so it must not depend on rows it does not see. Its other parameters
    are settings, which ``partial`` binds::

        @rf.preprocess
        def ages(frame, year: int = 2026):
            return frame.with_columns(age=year - pl.col("born"))

        model = Customer(preprocess=ages.partial(year=2027))

    Args:
        function: The function.
        fields: The columns it needs, to keep reading only those. All of them if left out.
    """
    return decorate(function, "preprocess", fields)


def postprocess(function: Any = None) -> Any:
    """Decorate a function that turns predictions into what callers want.

    It takes a ``polars.DataFrame`` of retained columns and predictions, or a ``pyarrow.Table`` if its first
    parameter is annotated so, and returns one row for every row it got::

        @rf.postprocess
        def verdict(frame, above: float = 0.5):
            return frame.with_columns(leaves=pl.col("churn").struct.field("probability") > above)
    """
    return decorate(function, "postprocess")


def settle(processors: Processor | Iterable[Processor], stage: str) -> tuple[Processor, ...]:
    """Check a list of processors."""
    processors = (processors,) if isinstance(processors, Processor) else tuple(processors)
    for processor in processors:
        if not isinstance(processor, Processor) or processor.stage != stage:
            raise TypeError(f"{processor!r} is no {stage}or. Decorate a function with @rf.{stage}")
    return processors
