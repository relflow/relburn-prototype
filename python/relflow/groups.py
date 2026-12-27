"""What a group field has learned, read from a trained model, and labels pinned to a group: what ``rf.Group`` has
besides its options."""

from __future__ import annotations

import json
import math
from collections.abc import Generator, Mapping
from contextlib import AbstractContextManager, contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from relflow.fields import Label
    from relflow.model import Model

OVERRIDES = "group assignment overrides"
"""What a model is busy with while a Group override lasts."""


def label(written: Any) -> Label:
    """A label as Python holds it, from the JSON the statistics write it in: bytes as ``{"bytes": hex}``."""
    return bytes.fromhex(written["bytes"]) if isinstance(written, dict) else written


def written(token: Any) -> Any:
    """A label as the statistics write it, refusing what a Group field can never read, such as None, NaN or a tuple:
    no column holds them as labels. A NumPy value is taken as the Python value it equals."""
    if isinstance(token, np.generic):
        token = token.item()
    hash(token)
    if isinstance(token, bool | str):
        return token
    if isinstance(token, bytes):
        return {"bytes": token.hex()}
    if isinstance(token, int):
        if not -(2**63) <= token < 2**64:
            raise ValueError(f"a Group label that is an integer must fit in int64 or uint64; got {token}")
        return token
    if isinstance(token, float):
        if not math.isfinite(token):
            raise ValueError(f"a Group label that is a float must be finite; got {token!r}")
        return token
    raise TypeError(f"Group labels are booleans, integers, floats, text or bytes; got {type(token).__name__}")


def place(address: Any) -> str:
    """An address in full: ``"user"`` is ``"/user"``."""
    text = str(address)
    return text if not text or text.startswith("/") else f"/{text}"


def resolve(model: Model, address: str) -> int:
    """How many groups the Group field at `address` has, refusing an address that is no field's, a field of another
    type and one that is inactive."""
    from relflow.mutate import Tree

    node = Tree(model).at(address)
    if node.type != "group":
        raise TypeError(f"{node.address!r} is a {node.type} field, not a group")
    if not node.active:
        raise ValueError(
            f"the group field at {node.address!r} is inactive, so it keeps its labels aside. Turn it on "
            "with model.update(..., active=True)"
        )
    return node.groups


def writable(model: Model) -> None:
    """Refuse while the model trains, evaluates, predicts or a Group override lasts."""
    active = tuple(name for name, count in getattr(model, "loops", {}).items() if count > 0)
    if active:
        raise RuntimeError(f"Group assignments cannot change while the model is active: {', '.join(active)}")


def check(address: str, assignment: Any, count: int) -> None:
    """Refuse a group that is not one of the field's `count` groups."""
    if isinstance(assignment, bool) or not isinstance(assignment, int):
        raise TypeError(
            f"group assignment at {address} must be an integer group index, got {type(assignment).__name__}"
        )
    if not 0 <= assignment < count:
        raise ValueError(f"group must be in [0, {count}); got {assignment}")


@contextmanager
def overriding(model: Model, address: str, assignments: Mapping[Any, int], count: int) -> Generator[None, None, None]:
    """Pin labels while the ``with`` block runs, then put back what was pinned before."""
    from relflow.mutate import loop

    writable(model)
    for assignment in assignments.values():
        check(address, assignment, count)
    pairs = [[written(token), assignment] for token, assignment in assignments.items()]
    model.native.override_assignments(address, json.dumps(pairs))
    model.predictors.clear()
    try:
        with loop(model, OVERRIDES):
            yield
    finally:
        model.native.end_override()
        model.predictors.clear()


class Grouping:
    """What every ``rf.Group`` field has besides its options."""

    @classmethod
    def assignments(cls, model: Model, address: str, /) -> dict[Label, dict[str, int | tuple[float, ...]]]:
        """The group each label learned leans to most, with its leaning to every group, by label.

        That is ``{label: {"group": 2, "probabilities": (0.1, 0.2, 0.7)}}``, in the order the labels were
        learned. The probabilities are the softmax of how the label leans, and its group the likeliest of them,
        the first of a tie. A model that has seen no labels has none.

        Args:
            model: A model that has seen data.
            address: Where the field is, such as ``"/store"`` or ``"/orders/store"``.
        """
        address = place(address)
        resolve(model, address)
        labels, groups, probabilities = model.native.assignments(address)
        return {
            label(written): {"group": group, "probabilities": tuple(row)}
            for written, group, row in zip(json.loads(labels), groups, probabilities, strict=True)
        }

    @classmethod
    def assign(cls, model: Model, address: str, token: Any, assignment: int, /) -> int:
        """Pin one label to a group, and return the label's place in the vocabulary.

        The label then leans to ``assignment`` by 1 and to the other groups by 0. Those are logits, so it
        reads as that group, with probability e / (e + groups − 1) in ``assignments``, and training goes on
        from there. A label the field has not learned is learned now, after the others. Saved models keep
        both.

        Args:
            model: A model that has seen data.
            address: Where the field is, such as ``"/store"`` or ``"/orders/store"``.
            token: The label: a boolean, integer, float, text or bytes.
            assignment: The group, from 0.

        Raises:
            KeyError: There is no field at ``address``.
            TypeError: The field is not a Group, or ``assignment`` is not an integer.
            ValueError: ``assignment`` is not one of the field's groups.
            RuntimeError: The model is training, evaluating or predicting, or a Group override lasts.
        """
        address = place(address)
        count = resolve(model, address)
        writable(model)
        check(address, assignment, count)
        index = model.native.assign(address, json.dumps(written(token)), assignment)
        model.predictors.clear()
        return index

    @classmethod
    def override(cls, model: Model, address: str, assignments: Mapping[Any, int], /) -> AbstractContextManager[None]:
        """Pin labels to groups while a ``with`` block runs::

            with rf.Group.override(model, "/store", {"new store": 2, "old store": 0}):
                model.predict(rows)

        Each label is pinned as ``assign`` pins it. When the block ends, even by an error, the model is again
        what it was before. Meanwhile it cannot be trained, saved or changed, and labels cannot be pinned again.

        Args:
            model: A model that has seen data.
            address: Where the field is.
            assignments: The group of each label.

        Raises:
            KeyError, TypeError: As ``assign``, at once. The rest as ``assign`` raises them, as the
                block starts.
        """
        address = place(address)
        return overriding(model, address, assignments, resolve(model, address))
