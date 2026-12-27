"""Metrics: how they are named, and what ``fit`` records of them.

A metric's name is a dotted address, a slash, and a dotted key: ``.orders.late/validate.loss.state`` is the state loss of
the field at ``/orders/late`` in a validation pass, and ``loss/train`` the loss of a training step.

While ``fit`` runs, every step records ``loss/train``, ``throughput/train`` in rows per second, and by the address of
each field:

- of each target its batch asked for, ``train.loss.state`` and ``train.loss.content``;
- of a target that learns labels, ``train.vocabulary.size``, how many it has;
- of a Group that is read, how its labels spread over its groups now: ``train.vocabulary.imbalance``,
  ``train.vocabulary.majority_class`` and ``train.vocabulary.standard_deviation``.

Every epoch records ``loss/train_epoch`` and, with validation data, ``loss/validate`` and what ``Model.validate`` would
measure then. ``Model.track`` adds metrics of one's own.

``Model.validate`` and ``Model.test`` measure the loss and every leaf the model learns to predict, its targets and the
leaves a task reconstructs, each where its task chose a value, or, for a target, wherever it has one. Tasks hide and
choose values from ``seed``. Every leaf has ``loss.state``, ``accuracy.state``, how often its state is named right, and
``loss.content``, and its type's own metrics:

- Number, Duration, Ordinal and Vector: ``mae.content`` and ``rmse.content``, in the target's units, an Ordinal's before
  its rank is rounded.
- Coordinates: the same, in metres along the ground.
- Boolean: ``auc.content``, and ``accuracy``, ``precision``, ``recall`` and ``specificity`` at each of its ``threshold``,
  such as ``recall@0.5.content``.
- Category and Enum: ``targets.known``, ``targets.unavailable``, ``coverage.content``, ``accuracy.content`` and
  ``nll.content`` over the labels the model knows, ``accuracy.all`` over every one, and with ``top``, ``accuracy.top{k}``.
- Set: the same counts of members; ``sets.valued``, ``sets.complete`` and ``coverage.set``, sets and those with no unknown
  member; ``accuracy.content`` over every label of every set and ``accuracy.set`` over whole sets; and
  ``precision.content``, ``recall.content`` and ``f1.content``, with ``recall.all`` and ``f1.all`` over unknown members too.
- Hash: ``accuracy.content``, the share of its hashes whose bucket is named.
- Period: ``mae.content.{part}`` for each part of the calendar it reads, in radians.
- Category, Enum, Set and Group: ``vocabulary.size``.

A ratio of nothing is NaN.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

__all__ = ["name"]


def name(names: Sequence[Any]) -> str:
    """A metric's name from its parts: an address or a word, then the words of its key."""
    if len(names) < 2:
        raise ValueError(f"a metric needs a group and at least one key, got {tuple(names)!r}")
    group, *keys = (str(part.value if hasattr(part, "value") else part) for part in names)
    group = ("." if group.startswith("/") else "") + group.strip("/").replace("/", ".")
    return f"{group}/" + ".".join(part.replace("/", ".").lower() for part in keys)
