"""The class of every data type, built from what each type says of itself in Rust.

A class is made here when the package is imported, from its type's description: its doc, its
options, their forms and defaults, and which option may be given in order. Rust checks the options.
``leaves.pyi`` holds the same classes for editors and type checkers, and
``python -m relflow.generate`` writes it again when a type changes.
"""

import json

from relflow import native
from relflow.fields import class_name, leaf_class
from relflow.groups import Grouping

DESCRIPTIONS = json.loads(native.describe())
"""Each type's description, by the name it is registered under."""

METHODS: dict[str, tuple[type, ...]] = {"group": (Grouping,)}
"""Classes that give a type's class methods besides its options, by the name the type is registered under."""

globals().update(
    {class_name(kind): leaf_class(kind, about, __name__, METHODS.get(kind, ())) for kind, about in DESCRIPTIONS.items()}
)

__all__ = sorted(class_name(kind) for kind in DESCRIPTIONS)  # noqa: PLE0605 - built from the registry
