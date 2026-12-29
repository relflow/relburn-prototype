"""Presets: named defaults for a model's shape and its training."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from relflow import settings
from relflow.fields import check_shape
from relflow.given import check

__all__ = ["Decoder", "Preset", "Shape", "Training", "find", "names", "register"]


class Shape(settings.Shape):
    __doc__ = settings.Shape.__doc__

    def override(self, given: Mapping[str, Any], who: str) -> Shape:
        """This shape with every setting that ``who`` gives. Another kind of mixer or reducer starts from its own
        number of layers or from one output, as this one's number was chosen for its own kind."""
        changed = dict(given)
        for kind, number, own in (("mixer", "layers", None), ("reducer", "outputs", 1)):
            if changed.get(kind, getattr(self, kind)) != getattr(self, kind):
                changed.setdefault(number, own)
        check_shape(who, **(dataclasses.asdict(self) | changed))
        return dataclasses.replace(self, **changed)


Decoder, Training = settings.Decoder, settings.Training


@dataclass(frozen=True, kw_only=True)
class Preset:
    """Defaults for a whole model. A setting that a model, a branch or ``fit`` is given wins over them."""

    width: int = 128
    """Width of every token."""
    root: Shape = dataclasses.field(default_factory=Shape)
    """How the model's own record computes."""
    branch: Shape = dataclasses.field(default_factory=Shape)
    """How each branch computes."""
    decoder: Decoder = dataclasses.field(default_factory=Decoder)
    """How the decoders of targets compute."""
    training: Training = dataclasses.field(default_factory=Training)
    """How ``fit`` trains."""

    def __post_init__(self) -> None:
        check("branch", "Preset", width=self.width)
        for name, kind in (("root", Shape), ("branch", Shape), ("decoder", Decoder), ("training", Training)):
            if not isinstance(getattr(self, name), kind):
                raise TypeError(f"Preset: {name} must be rf.presets.{kind.__name__}(...), got {getattr(self, name)!r}")


PRESETS: dict[str, Preset] = {
    "small": Preset(
        width=128,
        root=Shape(layers=2, heads=4, expand=2),
        branch=Shape(outputs=4, heads=4, expand=8),
        training=Training(learning_rate=0.0001504508367492947),
    ),
    "medium": Preset(
        width=64,
        root=Shape(layers=2, heads=8, expand=4),
        branch=Shape(layers=2, heads=4, expand=8),
        training=Training(batch_size=512, learning_rate=0.00021681002964478338, weight_decay=0.0),
    ),
}


def register(name: str, preset: Preset) -> None:
    """Make a preset available by name."""
    PRESETS[name] = preset


def names() -> list[str]:
    """The presets there are, by name."""
    return sorted(PRESETS)


def recipe(preset: str | Preset | Training) -> Training:
    """How to train: a recipe as given, or the one of a preset, given or by name."""
    return preset if isinstance(preset, Training) else find(preset).training


def find(preset: str | Preset) -> Preset:
    if isinstance(preset, Preset):
        return preset
    if preset not in PRESETS:
        raise KeyError(f"there is no preset '{preset}'. Known presets: {', '.join(names())}. Register it first")
    return PRESETS[preset]
