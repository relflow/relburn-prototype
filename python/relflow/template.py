"""Models declared in YAML: the model's options, and its fields by name.

A template is one mapping. ``fields`` maps each field's name to its ``type`` and options; a ``branch`` holds its
own ``fields``, and an ``index`` takes its options. The other keys are the model's own options, those YAML can
write: ``preset``, ``source``, ``width``, ``layers``, ``outputs``, ``heads``, ``expand``, ``dropout``, ``mixer``,
``reducer``, ``fieldwise``, ``hide``, ``task`` and ``embed``. A task is a mapping of ``rf.reconstruct``'s arguments, or
with ``kind: forecast`` or ``kind: contrast`` of ``rf.forecast``'s or ``rf.contrast``'s, which are for branches, or a
list of them::

    preset: small
    width: 64
    fields:
      age: {type: number}
      churn: {type: boolean, predict: true}
      orders:
        type: branch
        length: 32
        layers: 2
        fields:
          placed: {type: index, granularity: days}
          amount: {type: number}
          channel: {type: category}

A key given twice is refused, where YAML would keep the last.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode

from relflow import leaves, tasks
from relflow.fields import SHAPE, Branch, Index, Leaf, class_name

OPTIONS = ("preset", "source", "width", *(name for name in SHAPE if name != "causal"), "hide", "task", "embed")
"""The model's options a template may set, besides its fields."""


class Loader(yaml.SafeLoader):
    """YAML's safe loader, refusing a key a mapping gives twice."""

    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict[Any, Any]:
        self.flatten_mapping(node)
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                twice = key in mapping
            except TypeError as error:
                raise ConstructorError(
                    "while reading a mapping", node.start_mark, "keys must be text", key_node.start_mark
                ) from error
            if twice:
                raise ConstructorError(
                    "while reading a mapping", node.start_mark, f"duplicate key {key!r}", key_node.start_mark
                )
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def kind(name: str) -> type[Leaf]:
    """The class of a data type, by the name it has in Rust."""
    if name not in leaves.DESCRIPTIONS:
        raise ValueError(
            f"unknown field type {name!r}: use 'branch', 'index' or one of {', '.join(leaves.DESCRIPTIONS)}"
        )
    return getattr(leaves, class_name(name))


def fields(given: Any, at: str) -> dict[str, Any]:
    """The fields a template declares under ``at``, by name."""
    if not isinstance(given, Mapping):
        raise TypeError(f"{at} must be a mapping of names to fields")
    found: dict[str, Any] = {}
    for name, field in given.items():
        here = f"{at}.{name}"
        if not isinstance(field, Mapping) or "type" not in field:
            raise ValueError(f"{here} must be a mapping with a 'type'")
        options = dict(field)
        if "name" in options:
            raise ValueError(f"{here}: its name is its key in {at}. Remove 'name'")
        named = options.pop("type")
        try:
            if named == "branch":
                found[name] = Branch(fields=fields(options.pop("fields", None), f"{here}.fields"), **options)
            elif named == "index":
                found[name] = Index(**options)
            else:
                found[name] = kind(str(named))(**options)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{here}: {error}") from error
    return found


def task(given: Any) -> Any:
    """A template's task: a mapping of ``rf.reconstruct``'s arguments, or of ``rf.forecast``'s or ``rf.contrast``'s with
    their ``kind``, or a list of them."""
    if given is None:
        return None
    if not isinstance(given, Mapping):
        return tuple(task(one) for one in given)
    if (kind := given.get("kind", "reconstruct")) not in tasks.KINDS:
        raise ValueError(f"unknown task kind {kind!r}: tasks are {', '.join(tasks.KINDS)}")
    options = {key: tuple(value) if isinstance(value, list) else value for key, value in given.items()}
    return tasks.KINDS[kind](**{key: value for key, value in options.items() if key != "kind"})


def read(path: str | Path, overrides: Mapping[str, Any]) -> dict[str, Any]:
    """The model's arguments from the template at `path`, `overrides` replacing its options."""
    path = Path(path)
    if unknown := sorted(overrides.keys() - set(OPTIONS)):
        raise TypeError(f"model template {path}: these cannot override a template's options: {unknown}")
    try:
        with path.open(encoding="utf-8") as source:
            given = yaml.load(source, Loader=Loader)
        if not isinstance(given, Mapping) or any(not isinstance(key, str) for key in given):
            raise ValueError("expected one mapping of the model's options and its 'fields'")
        if unknown := sorted(given.keys() - {*OPTIONS, "fields"}):
            raise ValueError(f"unknown model options {unknown}. Fields go under 'fields'")
        options = {key: value for key, value in given.items() if key != "fields"} | dict(overrides)
        if isinstance(options.get("hide"), list):
            options["hide"] = tuple(options["hide"])
        if "task" in options and not isinstance(options["task"], tasks.Task | tuple):
            options["task"] = task(options["task"])
        return {**options, "fields": fields(given.get("fields"), "fields")}
    except (yaml.YAMLError, TypeError, ValueError) as error:
        raise ValueError(f"model template {path}: {error}") from error
