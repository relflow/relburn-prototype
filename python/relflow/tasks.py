"""Tasks: what a model learns besides its targets, and which inputs it hides while it learns."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from relflow import settings
from relflow.given import check, written

__all__ = ["Contrast", "Forecast", "Hide", "Reconstruct", "Task", "contrast", "forecast", "reconstruct"]

POLICY = ("hide", "ablate", "task", "embed")
"""What a node declares beside what it is: what it hides, leaves alone, drops, learns and writes out."""

Hide = float | str | Sequence[float | str]
"""Inputs to hide while training: a share of records, a Boolean column that marks them, or several."""


class Task:
    """What a model learns beside its targets: ``rf.reconstruct(...)``, ``rf.forecast(...)`` or ``rf.contrast(...)``."""

    kind: ClassVar[str]

    def write(self) -> dict[str, Any]:
        """The task as the declaration keeps it."""
        given = {item.name: getattr(self, item.name) for item in dataclasses.fields(self)}  # type: ignore[arg-type]
        return {"kind": self.kind, **{name: written(value, name) for name, value in given.items()}}

    @staticmethod
    def read(declared: Mapping[str, Any]) -> Task:
        """A task from what ``write`` wrote."""
        return KINDS[declared["kind"]](**{name: value for name, value in declared.items() if name != "kind"})


class Reconstruct(settings.Reconstruct, Task):
    kind = "reconstruct"
    __doc__ = settings.Reconstruct.__doc__


class Forecast(settings.Forecast, Task):
    kind = "forecast"
    __doc__ = settings.Forecast.__doc__


class Contrast(settings.Contrast, Task):
    kind = "contrast"
    __doc__ = settings.Contrast.__doc__


KINDS: dict[str, type[Reconstruct | Forecast | Contrast]] = {
    "reconstruct": Reconstruct,
    "forecast": Forecast,
    "contrast": Contrast,
}

reconstruct, forecast, contrast = Reconstruct, Forecast, Contrast
"""What ``rf`` calls them."""


def policy(
    who: str,
    hide: Hide = (),
    ablate: float = 0.0,
    task: Task | Sequence[Task] | None = None,
    embed: bool = False,
) -> dict[str, Any] | None:
    """What ``who`` hides, drops, learns and writes out, as the declaration keeps it. ``None`` when it declares none
    of these."""
    check("policy", who, hide=hide, ablate=ablate)
    tasks = [] if task is None else [task] if isinstance(task, Task) else task
    if not isinstance(tasks, list | tuple) or not all(isinstance(item, Task) for item in tasks):
        made = "rf.reconstruct(...), rf.forecast(...), rf.contrast(...)"
        raise TypeError(f"{who}: task must be {made}, several of them, or None, got {task!r}")
    selectors = hide if isinstance(hide, list | tuple) else (hide,)
    declared = {
        # A share of 0 hides nothing.
        "hide": [written(selector, "hide") for selector in selectors if selector != 0],
        "ablate": float(ablate),
        "task": [item.write() for item in tasks],
        "embed": embed,
    }
    return declared if any(declared.values()) else None


def read(declared: Mapping[str, Any] | None) -> dict[str, Any]:
    """A policy the declaration keeps, in the forms ``policy`` takes: one hide selector alone and several
    as a tuple, and one task alone and several as a tuple."""
    declared = declared or {}
    hide = tuple(declared.get("hide", ()))
    tasks = tuple(Task.read(task) for task in declared.get("task", ()))
    return {
        "hide": hide[0] if len(hide) == 1 else hide,
        "ablate": float(declared.get("ablate", 0.0)),
        "task": None if not tasks else tasks[0] if len(tasks) == 1 else tasks,
        "embed": bool(declared.get("embed", False)),
    }
