"""What Rust says of a type's options or of a group of settings, a JSON Schema, as Python has it: annotations, defaults
and docs."""

from __future__ import annotations

import datetime
import json
import os
import textwrap
from collections.abc import Mapping
from typing import Any, Literal

__all__ = ["Label", "Moment", "annotation", "explained", "held", "spelled"]

Label = bool | int | float | str | bytes
"""A label of a declared list: all of one of these types."""
Moment = datetime.datetime | datetime.date | str
"""A moment: a date, a datetime or ISO text."""

TYPES = {"integer": "int", "number": "float", "boolean": "bool", "string": "str", "null": "None"}
FORMATS = {"label": "Label", "moment": "Moment", "path": "str | PathLike[str]"}
"""What JSON's own types do not tell."""
NAMES = {"Label": Label, "Literal": Literal, "Moment": Moment, "PathLike": os.PathLike}


def words(schema: Mapping[str, Any]) -> list[str]:
    """The words a setting is one of, if it takes no others."""
    if "oneOf" in schema:
        return [word for way in schema["oneOf"] for word in words(way)]
    return [word for word in schema.get("enum", [schema.get("const")]) if word is not None]


def spelled(schema: Mapping[str, Any], several: str = "tuple[{}, ...]") -> str:
    """The Python type of a setting, as source. ``several`` spells one of any number of items."""
    kinds = [schema["type"]] if isinstance(schema.get("type"), str) else schema.get("type", [])
    if own := FORMATS.get(schema.get("format", "")):
        ways = [own]
    elif "anyOf" in schema:
        ways = [spelled(way, several) for way in schema["anyOf"]]
    elif choices := words(schema):
        ways = [f"Literal[{', '.join(map(json.dumps, choices))}]"]
    else:
        ways = [several.format(spelled(schema["items"])) if kind == "array" else TYPES[kind] for kind in kinds]
    return " | ".join(ways if "null" not in kinds or "None" in ways else [*ways, "None"])


def annotation(schema: Mapping[str, Any]) -> Any:
    """The Python type of a setting."""
    return eval(spelled(schema), NAMES)


def held(value: Any) -> Any:
    """A default as Python keeps it: lists as tuples, which a dataclass can share."""
    return tuple(held(item) for item in value) if isinstance(value, list) else value


def explained(schema: Mapping[str, Any]) -> str:
    """A type's doc with its options, as ``help`` shows them."""
    lines = [schema["description"]]
    if options := schema.get("properties"):
        lines += ["", "Args:"]
        for name, option in options.items():
            text = " ".join(option["description"].split())
            lines += textwrap.wrap(f"{name}: {text}", 96, initial_indent="    ", subsequent_indent="        ")
    return "\n".join(lines)
