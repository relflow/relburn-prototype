"""Extract API reference data from Python source without importing the SDK."""

from __future__ import annotations

import ast
import json
import re
import sys
import textwrap
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import griffe

INTERNAL = frozenset(
    {"batch", "flag", "from_selector", "get", "options", "read", "reference", "resumes", "run", "sources", "write"}
)
"""Methods that the package calls on its own objects, which a reader has no use for."""


LITERAL = re.compile(r"::[ \t]*\n\n((?:(?: {4}[^\n]*|[ \t]*)(?:\n|$))+)")
"""A docstring's ``text::``, and the indented lines after it."""


def fenced(text: str) -> str:
    """A docstring's literal blocks as fenced Python, which is what the site sets as code."""

    def fence(found: re.Match[str]) -> str:
        return f":\n\n```python\n{textwrap.dedent(found.group(1)).strip()}\n```\n\n"

    return LITERAL.sub(fence, text).strip()


def target(obj: griffe.Object | griffe.Alias) -> griffe.Object:
    """Resolve imports, retaining ordinary type aliases as declarations."""
    return obj.final_target if obj.is_alias else obj


def resolve(package: griffe.Module, path: str) -> griffe.Object | None:
    if not path.startswith(f"{package.path}."):
        return None
    try:
        return target(package[path.removeprefix(f"{package.path}.")])
    except (KeyError, griffe.AliasResolutionError):
        return None


def bases(package: griffe.Module, obj: griffe.Class) -> Iterable[griffe.Class]:
    """Follow local bases, including the RequestBase = Leaf type alias."""
    for expression in obj.bases:
        base = resolve(package, expression.canonical_path)
        seen: set[str] = set()
        while base is not None and base.is_attribute and base.path not in seen:
            seen.add(base.path)
            base = resolve(package, getattr(base.value, "canonical_path", ""))
        if base is not None and base.is_class:
            yield base


def members(package: griffe.Module, obj: griffe.Class) -> dict[str, griffe.Object]:
    """Use Python's local C3 order without loading external base classes."""

    def linearize(node: griffe.Class) -> list[griffe.Class]:
        parents = list(bases(package, node))
        queues = [linearize(parent) for parent in parents] + [parents.copy()]
        order = [node]
        while queues := [queue for queue in queues if queue]:
            candidate = next((queue[0] for queue in queues if all(queue[0] not in other[1:] for other in queues)), None)
            if candidate is None:
                raise ValueError(f"{node.path}: inconsistent source inheritance order")
            order.append(candidate)
            for queue in queues:
                if queue[0] is candidate:
                    queue.pop(0)
        return order

    def variable(member: griffe.Object) -> bool:
        """Griffe strips ``ClassVar`` and labels the annotated member a class attribute only."""
        return (
            member.is_attribute
            and getattr(member, "annotation", None) is not None
            and member.labels >= {"class-attribute"}
            and "instance-attribute" not in member.labels
        )

    result: dict[str, griffe.Object] = {}
    for node in reversed(linearize(obj)):
        for name, member in node.members.items():
            if member.is_alias:
                continue
            # A class variable over an inherited field removes that option from the subclass.
            if name in result and variable(member) and not variable(result[name]):
                del result[name]
                continue
            result[name] = member
    return result


def location(obj: griffe.Object, root: Path) -> dict[str, Any]:
    """Where an object is written. Griffe merges a stub into its module: what the module itself doesn't say at that
    line is written in the stub."""
    path, line = obj.filepath, obj.lineno or 1
    stub = path.with_suffix(".pyi")
    if path.suffix == ".py" and stub.is_file():
        lines = path.read_text(encoding="utf-8").splitlines()
        if line > len(lines) or obj.name not in lines[line - 1]:
            path = stub
    return {"file": path.relative_to(root).as_posix(), "line": line}


def documentation(obj: griffe.Object) -> dict[str, Any]:
    """Parse source-authored Google-style sections and preserve the remaining prose."""
    result: dict[str, Any] = {"text": "", "parameters": {}, "returns": [], "raises": []}
    if not obj.docstring:
        return result
    text = []
    for section in obj.docstring.parse(griffe.Parser.google, warnings=False):
        kind = section.kind.value
        if kind in {"parameters", "other parameters", "attributes"}:
            result["parameters"].update({item.name.lstrip("*"): fenced(item.description) for item in section.value})
        elif kind in {"returns", "yields", "receives", "raises"}:
            result["raises" if kind == "raises" else "returns"].extend(
                {"type": str(item.annotation or ""), "description": item.description} for item in section.value
            )
        elif kind == "examples":
            for example_kind, value in section.value:
                text.append(f"```pycon\n{value}\n```" if example_kind == "examples" else value)
        elif isinstance(section.value, str):
            text.append((f"### {section.title}\n\n" if section.title else "") + section.value)
        else:
            # Admonitions carry a description rather than a plain string.
            description = getattr(section.value, "description", "")
            if description:
                text.append(description)
    result["text"] = fenced("\n\n".join(text))
    return result


def default(value: str | None) -> dict[str, Any]:
    """Read Field/dataclass defaults as expressions; never call a factory."""
    result = {"value": value, "factory": False, "description": ""}
    if value is None:
        return result
    try:
        expression = ast.parse(value, mode="eval").body
    except SyntaxError:  # Griffe prints an expression without the parentheses it may need.
        return result
    if isinstance(expression, ast.Call) and ast.unparse(expression.func).split(".")[-1] == "cast":
        return default(ast.unparse(expression.args[-1]))
    if not isinstance(expression, ast.Call) or ast.unparse(expression.func).split(".")[-1] not in {"Field", "field"}:
        return result
    result["value"] = ast.unparse(expression.args[0]) if expression.args else None
    for option in expression.keywords:
        if option.arg == "default":
            result["value"] = ast.unparse(option.value)
        elif option.arg == "default_factory":
            result.update(value=f"{ast.unparse(option.value)}()", factory=True)
        elif option.arg == "description" and isinstance(option.value, ast.Constant):
            result["description"] = option.value.value
    if result["value"] == "...":
        result["value"] = None
    return result


def field(member: griffe.Attribute, root: Path, *, owner: griffe.Class) -> dict[str, Any]:
    value = default(str(member.value) if member.value is not None else None)
    return {
        "name": member.name,
        "type": str(member.annotation or ""),
        "default": value["value"],
        "factory": value["factory"],
        "description": documentation(member)["text"] or value["description"],
        "property": "property" in member.labels,
        "inherited": member.parent is not owner,
        "source": location(member, root),
    }


def function(
    obj: griffe.Function, name: str, root: Path, *, constructor: bool = False, described: dict[str, str] | None = None
) -> dict[str, Any]:
    """A signature, its parameters and what the source says of them. ``described`` are the words of a class for the
    parameters of its constructor."""
    docs = documentation(obj)
    words = {**(described or {}), **docs["parameters"]}
    parameters = [parameter for parameter in obj.parameters if parameter.name not in {"self", "cls"}]
    pieces = []
    keyword_marker = False
    for index, parameter in enumerate(parameters):
        kind = parameter.kind.value
        if kind == "keyword-only" and not keyword_marker:
            pieces.append("*")
            keyword_marker = True
        prefix = "**" if kind == "variadic keyword" else "*" if kind == "variadic positional" else ""
        if prefix == "*":
            keyword_marker = True
        piece = prefix + parameter.name
        if parameter.annotation is not None:
            piece += f": {parameter.annotation}"
        if parameter.default is not None and not prefix:
            piece += f" = {parameter.default}"
        pieces.append(piece)
        if kind == "positional-only" and (
            index + 1 == len(parameters) or parameters[index + 1].kind.value != "positional-only"
        ):
            pieces.append("/")
    returns = f" -> {obj.returns}" if not constructor and obj.returns is not None else ""
    code = f"{name}({', '.join(pieces)}){returns}"
    if len(code) > 100:
        code = f"{name}(\n" + "".join(f"    {piece},\n" for piece in pieces) + f"){returns}"
    listed = [
        {
            "name": parameter.name,
            "type": str(parameter.annotation or ""),
            "default": str(parameter.default) if parameter.default is not None else None,
            "kind": parameter.kind.value,
            "description": words.get(parameter.name, ""),
        }
        for parameter in parameters
    ]
    # What ``**options`` may hold stands in the docstring, one by one.
    if listed and listed[-1]["kind"] == "variadic keyword" and not listed[-1]["description"]:
        known = {parameter["name"] for parameter in listed}
        documented = docs["parameters"] if not constructor else words
        options = [
            {"name": option, "type": "", "default": None, "kind": "option", "description": text}
            for option, text in documented.items()
            if option not in known and text
        ]
        listed = [*listed[:-1], *options] if options else listed
    return {
        "name": name,
        "code": code,
        "text": docs["text"],
        "parameters": listed,
        "returns": docs["returns"]
        or ([{"type": str(obj.returns), "description": ""}] if not constructor and obj.returns is not None else []),
        "raises": docs["raises"],
        "source": location(obj, root),
    }


def reference(package: griffe.Module, name: str, root: Path) -> dict[str, Any]:
    path = name.replace("rf.", "", 1) if name.startswith("rf.") else name.replace("model.", "Model.", 1)
    # Leaf types reach the package by a star import that Griffe does not follow: their module lists them in a stub.
    leaves = package["leaves"]
    exported = leaves[path] if path in (leaves.exports or ()) else package[path]
    result: dict[str, Any] = {
        "name": name,
        "kind": "",
        "text": "",
        "definition": "",
        "signatures": [],
        "overloads": [],
        "fields": [],
        "methods": [],
        "external": "",
    }
    try:
        obj = target(exported)
    except griffe.AliasResolutionError:
        if not exported.is_alias or exported.target_path.startswith("relflow."):
            raise
        # The local re-export is authoritative; dependency APIs remain upstream.
        result.update(
            kind="re-export",
            external=exported.target_path,
            source={"file": exported.parent.filepath.relative_to(root).as_posix(), "line": exported.alias_lineno or 1},
            definition=f"from {exported.target_path.rsplit('.', 1)[0]} import {exported.target_path.rsplit('.', 1)[1]}",
        )
        return result

    # A second name of a class, such as rf.reconstruct, is that class.
    if obj.is_attribute and getattr(obj, "annotation", None) is None:
        named = resolve(package, getattr(getattr(obj, "value", None), "canonical_path", ""))
        obj = named if named is not None and named.is_class else obj
    result.update(kind=obj.kind.value, source=location(obj, root), canonicalPath=obj.path)
    documented = obj
    if obj.is_class and not obj.docstring:
        queue = list(bases(package, obj))
        while queue:
            parent = queue.pop(0)
            if parent.docstring:
                documented = parent
                break
            queue.extend(bases(package, parent))
    result.update(text=documentation(documented)["text"], documentationSource=location(documented, root))
    if obj.is_function:
        signature = function(obj, name, root)
        result.update(signatures=[signature])
        result["overloads"] = [function(overload, name, root) for overload in obj.overloads or []]
    elif obj.is_class:
        available = members(package, obj)
        constructor = available.get("__init__")
        # A stub may declare the ways to call a class and no implementation of them.
        overloads = obj.overloads.get("__init__", [])
        if overloads and "__init__" not in obj.members:
            constructor = overloads[0]
        elif constructor and constructor.is_function:
            overloads = constructor.overloads or []
        settable: set[str] = set()
        if constructor and constructor.is_function:
            described = {key: documentation(member)["text"] for key, member in available.items() if member.is_attribute}
            described |= documentation(documented)["parameters"]
            signature = function(constructor, name, root, constructor=True, described=described)
            # A constructor that the source says nothing of is the package's own to call.
            if any(parameter["description"] for parameter in signature["parameters"]):
                settable = {parameter["name"] for parameter in signature["parameters"]}
                result["signatures"] = [signature]
                result["overloads"] = [function(overload, name, root, constructor=True) for overload in overloads]
        if not result["signatures"]:
            suffix = f"({', '.join(str(base) for base in obj.bases)})" if obj.bases else ""
            result["definition"] = f"class {obj.name}{suffix}: ..."
        for key, member in available.items():
            if key.startswith("_") or key in {"model_config", "model_fields"}:
                continue
            if member.is_attribute:
                described_field = field(member, root, owner=obj)
                # The constructor's parameters say it already, and what the source says nothing of is its own affair.
                if described_field["description"] and key not in settable:
                    result["fields"].append(described_field)
            elif member.is_function and member.docstring and key not in INTERNAL:
                result["methods"].append(function(member, f"{name}.{key}", root))
    elif obj.is_attribute or obj.is_type_alias:
        annotation = getattr(obj, "annotation", None)
        value = str(getattr(obj, "value", ""))
        result["definition"] = f"{obj.name}{f': {annotation}' if annotation else ''} = {value}"
        aliased = resolve(package, getattr(getattr(obj, "value", None), "canonical_path", ""))
        if aliased is not None:
            result["aliasOf"] = aliased.path
    elif obj.is_module:
        result["definition"] = f"import {obj.path}"
    return result


def extract(root: Path, names: list[str]) -> list[dict[str, Any]]:
    package = griffe.load(
        "relflow",
        search_paths=[root / "python"],
        allow_inspection=False,
        resolve_aliases=True,
        resolve_external=False,
        resolve_implicit=True,
    )
    return [reference(package, name, root) for name in names]


if __name__ == "__main__":
    print(json.dumps(extract(Path(__file__).resolve().parent.parent, json.load(sys.stdin))))
