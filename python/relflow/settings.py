"""The settings that Rust declares: of tasks, training, checkpoints and shapes, each group as a class.

A class is made here from what its Rust struct says of itself: its doc, its settings, their forms and defaults. Rust
checks the settings, when one is made. ``settings.pyi`` holds the same classes for editors and type checkers, and
``python -m relflow.generate`` writes it again when a setting changes. The modules that use them add their methods.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from typing import Any

from relflow import native
from relflow.described import annotation, explained, held
from relflow.given import check

DESCRIPTIONS: dict[str, dict[str, Any]] = json.loads(native.describe_settings())
"""What each group of settings says of itself, by its name in Rust."""


@dataclasses.dataclass(frozen=True)
class Described:
    """Which settings a class holds."""

    what: str
    """The group's name in Rust."""
    who: str
    """Who takes them, as errors say."""
    only: tuple[str, ...] = ()
    """Those of the group that the class holds: all of them, unless some are named."""
    doc: str = ""
    """What the class is, where that is not what the group is."""
    first: str | None = None
    """A setting that has to be given, by its name or first in order."""

    def described(self) -> dict[str, Any]:
        """The class's schema, as ``generate`` writes it too."""
        about = DESCRIPTIONS[self.what]
        options = {name: dict(about["properties"][name]) for name in self.only or about["properties"]}
        if self.first is not None:
            del options[self.first]["default"]
        return {"description": self.doc or about["description"], "properties": options, "positional": self.first}


GROUPS = {
    "Reconstruct": Described("reconstruct", "reconstruct"),
    "Forecast": Described("forecast", "forecast"),
    "Contrast": Described("contrast", "contrast"),
    "Checkpoint": Described("checkpoint", "Checkpoint"),
    "AdamW": Described(
        "training",
        "adamw",
        ("learning_rate", "weight_decay", "betas", "eps", "decay_bias", "decay_1d", "no_decay"),
        "AdamW's settings, and which weights decay: ``Model.fit(optimizer=...)``. ``fit`` also takes them directly.\n\n"
        "Linear weight matrices decay. Biases follow ``decay_bias`` and other weights of one dimension\n"
        "follow ``decay_1d``. Embedding tables, queries and gains never decay, nor do weights whose names\n"
        "hold one of ``no_decay`` outside the addresses of fields.",
        "learning_rate",
    ),
    "Training": Described(
        "training",
        "Training",
        ("epochs", "batch_size", "learning_rate", "weight_decay", "clip", "average", "shuffle"),
        "How a model trains.",
    ),
    "Shape": Described("shape", "Shape"),
    "Decoder": Described("decoder", "Decoder"),
}
"""The classes, by name."""


def made(name: str, group: Described) -> type:
    """The class of a group of settings: a frozen dataclass whose settings Rust checks."""
    about = group.described()
    options = about["properties"]

    def __post_init__(self: Any) -> None:
        given = {setting: getattr(self, setting) for setting in options}
        check(group.what, group.who, **given)
        for setting, schema in options.items():
            object.__setattr__(self, setting, settled(schema, given[setting]))

    namespace: dict[str, Any] = {
        "__module__": __name__,
        "__qualname__": name,
        "__doc__": explained(about),
        "__annotations__": {setting: annotation(schema) for setting, schema in options.items()},
        "__post_init__": __post_init__,
    }
    for setting, schema in options.items():
        if setting == group.first:
            namespace[setting] = dataclasses.field(kw_only=False)
        elif "default" in schema:
            namespace[setting] = held(schema["default"])
    return dataclasses.dataclass(frozen=True, kw_only=True)(type(name, (), namespace))


def settled(schema: Mapping[str, Any], value: Any) -> Any:
    """A setting as its class holds it: several, or one of what may be several, as a tuple, and a number as a float."""
    lists = [way for way in schema.get("anyOf", [schema]) if way.get("type") == "array"]
    if lists:
        return tuple(settled(lists[0]["items"], one) for one in (value if isinstance(value, list | tuple) else [value]))
    return float(value) if value is not None and "number" in schema.get("type", ()) else value


globals().update({name: made(name, group) for name, group in GROUPS.items()})

__all__ = sorted(GROUPS)  # noqa: PLE0605 - built from the groups
