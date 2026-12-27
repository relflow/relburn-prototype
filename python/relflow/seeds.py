"""The package's random generator: what draws new weights outside a fit, which has a ``seed`` of its own."""

from __future__ import annotations

import random

from relflow.given import check

__all__ = ["draw", "seed"]

GENERATOR = random.Random(0)


def seed(value: int) -> None:
    """Set the generator that ``Model.extend`` and ``Model.reset`` draw new weights from.

    It starts at 0. Every draw moves it on, so the same calls in the same order give the same weights. ``fit``
    does not use it: its own ``seed`` decides its starting weights and the order of its rows.
    """
    check("pass", "rf.seed", seed=value)
    GENERATOR.seed(int(value))


def draw() -> int:
    """The next seed for new weights."""
    return GENERATOR.getrandbits(63)
