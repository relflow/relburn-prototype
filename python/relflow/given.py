"""What callers give, on its way to Rust, which checks it: one set of checks for Python, templates and run files."""

from __future__ import annotations

import datetime
import json
import math
import numbers
import os
from collections.abc import Mapping
from typing import Any

import numpy as np

from relflow import native

__all__ = ["check", "dumps", "written"]


def written(value: Any, name: str) -> Any:
    """A setting's value as JSON keeps it: a number of any kind as Python's own, bytes as ``{"bytes": hex}``, and
    dates and datetimes tagged, a datetime with a timezone in UTC."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number, got {value}")
        return value
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    if isinstance(value, datetime.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(datetime.UTC)
        return {"type": "datetime", "value": value.isoformat()}
    if isinstance(value, datetime.date):
        return {"type": "date", "value": value.isoformat()}
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, tuple | list):
        return [written(item, name) for item in value]
    raise TypeError(f"{name} cannot be {value!r}")


def dumps(given: Mapping[str, Any], who: str = "") -> str:
    """Settings by name as JSON. An error names the setting, after ``who`` takes it."""
    try:
        return json.dumps({name: written(value, name) for name, value in given.items()})
    except (TypeError, ValueError) as error:
        raise type(error)(f"{who}: {error}" if who else str(error)) from None


def check(what: str, who: str, **given: Any) -> None:
    """Have Rust check settings by name, those of ``what`` in ``src/python/settings.rs``. One of a kind it never takes
    raises TypeError, and one out of its bounds ValueError. The error names the setting, after ``who`` takes it."""
    native.check_settings(what, who, dumps(given, who))
