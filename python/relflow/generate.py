"""Write the stubs of what Rust declares, for editors and type checkers: ``leaves.pyi``, the field classes
of every data type, and ``settings.pyi``, the classes of tasks, training, checkpoints and shapes. The classes themselves
are built when the package is imported::

    python -m relflow.generate            # write them again
    python -m relflow.generate --check    # fail if one is out of date
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from relflow.described import spelled
from relflow.fields import class_name
from relflow.leaves import DESCRIPTIONS, METHODS
from relflow.settings import GROUPS

STUB = Path(__file__).with_name("leaves.pyi")
SETTINGS = Path(__file__).with_name("settings.pyi")

HEADER = '''"""The class of every data type.

Written by ``python -m relflow.generate`` from each type's description. Do not edit.
"""

from collections.abc import Sequence
from typing import Literal, overload

from relflow.fields import Label, Leaf, Moment
from relflow.tasks import Hide, Task
'''

SHARED = [
    "predict: bool = False",
    "source: str | Sequence[str] | None = None",
    "active: bool = True",
    "nullable: bool = True",
    "description: str | None = None",
    "hide: Hide = ()",
    "ablate: float = 0.0",
    "task: Task | tuple[Task, ...] | None = None",
]


def default(value: Any) -> str:
    """An option's default as source, text in double quotes."""
    if isinstance(value, list):
        return f"({''.join(f'{default(item)}, ' for item in value).rstrip()})"
    return json.dumps(value) if isinstance(value, str) else repr(value)


def argument(name: str, schema: Mapping[str, Any]) -> str:
    """An option as an argument, which takes any sequence for a list."""
    return f"{name}: {spelled(schema, 'Sequence[{}]')}"


def docstring(text: str, indent: str) -> list[str]:
    lines = text.split("\n")
    if len(lines) == 1:
        return [f'{indent}"""{text}"""']
    return [f'{indent}"""{lines[0]}', *(f"{indent}{line}" if line else "" for line in lines[1:]), f'{indent}"""']


def signature(options: Mapping[str, Mapping[str, Any]], first: list[str], shared: list[str]) -> list[str]:
    keywords = [
        argument(name, schema) + (f" = {default(schema['default'])}" if "default" in schema else "")
        for name, schema in options.items()
    ]
    return ["        self,", *(f"        {part}," for part in [*first, *keywords, *shared])]


def stub(name: str, about: Mapping[str, Any], bases: list[str], shared: list[str]) -> list[str]:
    """One class: its doc, each option with its doc, and its ``__init__``, which takes the ``shared`` settings too."""
    lines = [f"class {name}{f'({", ".join(bases)})' if bases else ''}:", *docstring(about["description"], "    "), ""]
    others = dict(about.get("properties", {}))
    for option, schema in others.items():
        lines += [f"    {option}: {spelled(schema)}", *docstring(schema["description"], "    ")]
    if others:
        lines.append("")
    option = about.get("positional")
    if option is None:
        return [*lines, "    def __init__(", *signature(others, ["*"], shared), "    ) -> None: ..."]
    first = others.pop(option)
    keyword = argument(option, first)
    if first["type"] != "array":
        return [*lines, "    def __init__(", *signature(others, [keyword, "*"], shared), "    ) -> None: ..."]
    labels = f"*{option}: {spelled(first['items'])}"
    return [
        *lines,
        "    @overload",
        "    def __init__(",
        *signature(others, [labels], shared),
        "    ) -> None: ...",
        "    @overload",
        "    def __init__(",
        *signature(others, ["*", keyword], shared),
        "    ) -> None: ...",
    ]


def written(descriptions: Mapping[str, Mapping[str, Any]]) -> str:
    """The stub of every data type."""
    names = sorted(class_name(kind) for kind in descriptions)
    methods = sorted({(base.__module__, base.__name__) for kind in descriptions for base in METHODS.get(kind, ())})
    lines = [HEADER.rstrip("\n"), *(f"from {module} import {name}" for module, name in methods), ""]
    lines += ["__all__ = [", *(f'    "{name}",' for name in names), "]"]
    for kind in sorted(descriptions, key=class_name):
        bases = [*(base.__name__ for base in METHODS.get(kind, ())), "Leaf"]
        lines += ["", "", *stub(class_name(kind), descriptions[kind], bases, SHARED)]
    return "\n".join(lines) + "\n"


SETTINGS_HEADER = '''"""The settings that Rust declares: of tasks, training, checkpoints and shapes, each group as a class.

Written by ``python -m relflow.generate`` from each group's description. Do not edit.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from typing import Literal
'''


def grouped() -> str:
    """The stub of every group of settings."""
    lines = [SETTINGS_HEADER.rstrip("\n"), "", "__all__ = [", *(f'    "{name}",' for name in sorted(GROUPS)), "]"]
    for name in sorted(GROUPS):
        lines += ["", "", "@dataclass(frozen=True)", *stub(name, GROUPS[name].described(), [], [])]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail if a stub is out of date, and write nothing")
    stubs = {STUB: written(DESCRIPTIONS), SETTINGS: grouped()}
    if parser.parse_args().check:
        for path, text in stubs.items():
            if path.read_text(encoding="utf-8") != text:
                name = path.relative_to(STUB.parent)
                sys.exit(f"{name} is out of date. Write it again with: python -m relflow.generate")
        return
    for path, text in stubs.items():
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
