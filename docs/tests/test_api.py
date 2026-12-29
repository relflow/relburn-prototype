from __future__ import annotations

import sys
from pathlib import Path

import pytest

from docs.api import extract


@pytest.fixture
def package(tmp_path: Path) -> Path:
    source = tmp_path / "python/relflow"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text(
        '''"""A source-only package."""
from .types import Derived as Number, Root as Model
from .types import Alias as RequestBase
from .types import operation as preprocess
from .types import Either, Handle, Settings, open_settings
from missing_runtime import External
raise RuntimeError("the documentation must never execute this package")
'''
    )
    (source / "leaves.pyi").write_text("__all__ = []\n")
    (source / "types.py").write_text(
        '''from typing import Annotated, ClassVar, TypeAlias, overload

class Leaf:
    """Shared field documentation."""
    active: bool = True
    """Whether the field is read."""
    def normalization(self, value: float) -> float:
        """Normalize an observation."""
        return value

Alias: TypeAlias = Leaf

class Numeric(Alias):
    """Numbers retain their source units."""
    offset: int = 4
    """Added to every value."""
    spread: object = Field(default_factory=ExplosiveFactory)
    """How far values spread."""

class Derived(Numeric):
    offset: int = 8
    """Added to every value."""
    active: ClassVar[None] = None
    kind: ClassVar[str] = "derived"
    @property
    def logarithmic(self) -> bool:
        """Whether log scaling is active."""
        return False

class Root:
    """A record.

    Args:
        value: What it holds.
    """
    @overload
    def __init__(self, value: str) -> None: ...
    @overload
    def __init__(self, value: int) -> None: ...
    def __init__(self, value: str | int) -> None: ...

def operation(source: str, /, *paths: str, limit: int = 8, **options: object) -> list[str]:
    """Read the requested paths.

    Args:
        source: The source to read.
        limit: Maximum number of rows.

    Returns:
        The selected paths.

    Raises:
        ValueError: When a path is invalid.
    """
    raise RuntimeError("never execute reference examples")

class Either:
    """One of two::

        first = Either("a")

    or the other.

    Args:
        value: What it holds.
    """
    @overload
    def __init__(self, *value: str) -> None: ...
    @overload
    def __init__(self, *, value: int) -> None: ...

class Handle:
    """What the package opened."""
    def __init__(self, held: object) -> None: ...

class Settings:
    """What to open.

    Args:
        source: Where it is.
        limit: Most rows to read.
    """
    size: int
    """How large it is."""
    kind: str = "settings"

    def __init__(self, source: str, size: int = 4, **reading: object) -> None: ...

    def read(self) -> None:
        """Called by the package alone."""

    def close(self) -> None:
        """Close it."""

open_settings = Settings
'''
    )
    return tmp_path


def test_reference_resolves_reexports_and_typealias_bases_without_importing_sdk(package: Path):
    number = extract(package, ["rf.Number"])[0]
    fields = {field["name"]: field for field in number["fields"]}
    assert number["text"] == "Numbers retain their source units."
    assert number["source"]["file"] == "python/relflow/types.py"
    assert number["documentationSource"]["line"] < number["source"]["line"]
    assert "active" not in fields
    assert "kind" not in fields, "an attribute the source says nothing of is internal"
    assert fields["offset"]["default"] == "8"
    assert fields["offset"]["inherited"] is False
    assert fields["spread"]["default"] == "ExplosiveFactory()"
    assert fields["spread"]["factory"] is True
    assert fields["logarithmic"]["property"] is True
    assert number["methods"][0]["name"] == "rf.Number.normalization"
    assert "relflow" not in sys.modules
    assert "missing_runtime" not in sys.modules


def test_signature_keeps_parameter_kinds_defaults_and_source_documentation(package: Path):
    entry = extract(package, ["rf.preprocess"])[0]
    signature = entry["signatures"][0]
    assert "source: str, /, *paths: str, limit: int = 8, **options: object" in signature["code"]
    parameters = {parameter["name"]: parameter for parameter in signature["parameters"]}
    assert parameters["source"]["kind"] == "positional-only"
    assert parameters["source"]["default"] is None
    assert parameters["limit"]["default"] == "8"
    assert parameters["limit"]["description"] == "Maximum number of rows."
    assert signature["returns"] == [{"type": "list[str]", "description": "The selected paths."}]
    assert signature["raises"] == [{"type": "ValueError", "description": "When a path is invalid."}]


def test_constructor_parameters_take_their_words_from_the_class(package: Path):
    entry, alias = extract(package, ["rf.Settings", "rf.open_settings"])
    parameters = {parameter["name"]: parameter for parameter in entry["signatures"][0]["parameters"]}
    assert parameters["source"]["description"] == "Where it is."
    assert parameters["size"]["description"] == "How large it is."
    assert parameters["limit"] == {
        "name": "limit",
        "type": "",
        "default": None,
        "kind": "option",
        "description": "Most rows to read.",
    }, "an option that **reading takes is listed by itself"
    assert entry["fields"] == [], "the constructor lists its settings already"
    assert [method["name"] for method in entry["methods"]] == ["rf.Settings.close"]
    assert alias["text"] == entry["text"], "a second name of a class is that class"


def test_overloads_without_an_implementation_and_literal_blocks_are_read_from_the_source(package: Path):
    either = extract(package, ["rf.Either"])[0]
    assert [signature["code"] for signature in either["overloads"]] == [
        "rf.Either(*value: str)",
        "rf.Either(*, value: int)",
    ]
    assert either["signatures"][0]["code"] == "rf.Either(*value: str)"
    assert either["text"] == 'One of two:\n\n```python\nfirst = Either("a")\n```\n\nor the other.'


def test_a_class_that_the_package_alone_constructs_shows_no_signature(package: Path):
    handle = extract(package, ["rf.Handle"])[0]
    assert handle["signatures"] == []
    assert handle["definition"] == "class Handle: ..."


def test_overloads_and_external_reexports_do_not_fabricate_runtime_signatures(package: Path):
    model, external = extract(package, ["rf.Model", "rf.External"])
    assert len(model["overloads"]) == 2
    assert model["signatures"][0]["code"] == "rf.Model(value: str | int)"
    assert external["external"] == "missing_runtime.External"
    assert external["signatures"] == []
    assert external["source"]["file"] == "python/relflow/__init__.py"
    assert external["definition"] == "from missing_runtime import External"


def test_source_changes_refresh_reference_without_an_authored_snapshot(package: Path):
    source = package / "python/relflow/types.py"
    before = extract(package, ["rf.Number"])[0]
    source.write_text(
        source.read_text().replace("source units", "original units").replace("offset: int = 8", "offset: int = 16")
    )
    after = extract(package, ["rf.Number"])[0]
    assert before["text"] != after["text"]
    assert after["text"] == "Numbers retain their original units."
    assert next(field for field in after["fields"] if field["name"] == "offset")["default"] == "16"


def test_missing_local_symbol_fails_instead_of_publishing_stale_content(package: Path):
    with pytest.raises(KeyError):
        extract(package, ["rf.Removed"])
