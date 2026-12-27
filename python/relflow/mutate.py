"""Changing a model, trained or not: pick nodes of its record, then change, add, remove or reset them.

Nodes are picked by address, or with predicates on their attributes, which compose with ``&``, ``|`` and ``~``::

    model.update(rf.get("/b"), active=False)                 # stop reading b, keep what it learned
    model.extend(rf.get("/"), w=rf.Number(predict=True))
    model.delete(rf.get("/b"))
    model.reset(rf.get("/u"))                                # learn u again from scratch
    with model.override(rf.get("type") == "category", unknown=0.0):
        model.predict(rows)

Nodes that stay keep their weights, matched by name and shape, and their statistics, matched by
address. New and reset nodes start as at the start of training: their weights are drawn from the
generator that ``rf.seed`` sets, and the data is measured for them when training next begins. An inactive
leaf keeps its statistics and input weights unread, so that it can be turned on again as it was.
"""

from __future__ import annotations

import copy
import dataclasses
import difflib
import json
import re
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from relflow.fields import SHAPE, SHARED, check_fields, check_shape, held
from relflow.given import check, written
from relflow.presets import Shape
from relflow.seeds import draw
from relflow.tasks import POLICY, policy
from relflow.tasks import read as policies

if TYPE_CHECKING:
    from relflow.model import Model

__all__ = [
    "Node",
    "NodeAttribute",
    "NodePredicate",
    "NodeSelector",
    "delete",
    "extend",
    "get",
    "override",
    "predicate",
    "reset",
    "select",
    "update",
]

BUILTINS = frozenset({"address", "parent", "children", "ancestors", "descendants", "reconstruct"})
"""Attributes worked out from where a node sits rather than declared on it."""

MISSING = object()


class Node:
    """One node of a model's record, as a selection sees it: a leaf, a branch, an index or the root.

    ``name``, ``type``, ``address``, ``parent`` and ``children`` say where it sits. Its declared
    settings are attributes too: ``predict``, ``source``, ``active``, ``nullable``, ``description`` and
    its type's options on a leaf; ``length``, ``overflow``, ``layers``, ``outputs``, ``heads``, ``expand``,
    ``dropout``, ``mixer``, ``reducer``, ``fieldwise``, ``causal`` and ``description`` on a branch; and ``hide``, ``ablate``,
    ``task`` and ``embed`` on both. A node is a picture of the declaration when it was selected.
    Changing the model does not change it.
    """

    def __init__(self, data: dict[str, Any], parent: Node | None, settings: dict[str, Any]) -> None:
        self.data = data
        self.parent = parent
        self.children: tuple[Node, ...] = ()
        self.settings = settings
        # Whether a task reconstructs it, as the model's roles say.
        self.reconstructed = False
        self.name: str | None = settings.get("name")
        self.type: str = settings["type"]
        if parent is None:
            self.address = "/"
        else:
            self.address = f"{'' if parent.parent is None else parent.address}/{self.name}"

    def __getattr__(self, name: str) -> Any:
        settings = self.__dict__.get("settings", {})
        if name in settings:
            return settings[name]
        raise AttributeError(f"node '{self.__dict__.get('address')}' has no attribute '{name}'")

    def __getitem__(self, name: str) -> Node:
        """The child of this name, such as ``model["orders"]["amount"]``."""
        found = next((child for child in self.children if child.name == name), None)
        if found is None:
            raise KeyError(unknown(f"{self.address.rstrip('/')}/{name}", [child.address for child in self.children]))
        return found

    # Children are found by name, so a node is no sequence: `in` and `for` say so rather than ask for number 0.
    __iter__ = None

    def __repr__(self) -> str:
        return f"Node({self.address!r}, type={self.type!r})"

    @property
    def ancestors(self) -> tuple[Node, ...]:
        """Nodes above it, the root first."""
        found: list[Node] = []
        above = self.parent
        while above is not None:
            found.append(above)
            above = above.parent
        return tuple(reversed(found))

    @property
    def descendants(self) -> tuple[Node, ...]:
        """Nodes below it, in declaration order, each before its own children."""
        return tuple(node for child in self.children for node in (child, *child.descendants))


def unknown(address: str, known: Sequence[str]) -> str:
    """What is wrong with an address that no node of ``known`` has."""
    if near := difflib.get_close_matches(address, known, n=1):
        return f"there is no field at {address!r}. Did you mean {near[0]!r}?"
    listed = ", ".join(known[:12]) + (", ..." if len(known) > 12 else "")
    return f"there is no field at {address!r}. There is: {listed or 'nothing'}"


def has_attribute(node: Node, name: str) -> bool:
    """Whether a node can be asked about ``name``: a built-in, or one of its settings."""
    return name in BUILTINS or name in node.settings


class NodePredicate:
    """A test of a node that picks it. Combine them with ``&``, ``|`` and ``~``.

    ``addresses`` are those the test names, each of which has to be a node's.
    """

    def __init__(self, func: Callable[[Node], bool], addresses: Sequence[str] = ()) -> None:
        self.func, self.addresses = func, tuple(addresses)

    @classmethod
    def from_selector(cls, value: NodeSelector) -> NodePredicate:
        """A predicate from anything that selects: a predicate, ``get(...)`` alone, or a function."""
        if isinstance(value, cls):
            return value
        if isinstance(value, NodeAttribute):
            return cls(value.flag, value.named())
        if not callable(value):
            raise TypeError("node predicates must be rf.get(...) expressions or callables")
        return cls(value)

    def __call__(self, node: Node) -> bool:
        return self.func(node)

    def __and__(self, other: NodeSelector) -> NodePredicate:
        right = NodePredicate.from_selector(other)
        return NodePredicate(lambda node: self(node) and right(node), self.addresses + right.addresses)

    def __or__(self, other: NodeSelector) -> NodePredicate:
        right = NodePredicate.from_selector(other)
        return NodePredicate(lambda node: self(node) or right(node), self.addresses + right.addresses)

    def __invert__(self) -> NodePredicate:
        return NodePredicate(lambda node: not self(node), self.addresses)


def predicate(func: Callable[[Node], bool]) -> NodePredicate:
    """A function of a node, ready to combine with ``get(...)``."""
    return NodePredicate(func)


class NodeAttribute:
    """An attribute of nodes to test, as ``get(name)`` gives it.

    ``get("predict")`` alone picks the nodes where a boolean attribute is true, and ``~get("predict")``
    those where it is not. Other attributes are compared: ``==``, ``!=``, ``is_in``, ``matches``,
    ``contains``, ``is_null``, ``is_not_null`` and ``exists``. An address, ``get("/plan")``, picks its node.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    def get(self, node: Node, default: Any = None) -> Any:
        """The attribute's value at ``node``. Built-ins that name other nodes give their addresses."""
        if self.name.startswith("/"):
            raise TypeError(f"get({self.name!r}) picks the node at that address, so there is nothing to compare")
        match self.name:
            case "address":
                return node.address
            case "parent":
                return None if node.parent is None else node.parent.address
            case "children":
                return tuple(child.address for child in node.children)
            case "ancestors":
                return tuple(above.address for above in node.ancestors)
            case "descendants":
                return tuple(below.address for below in node.descendants)
            case "reconstruct":
                return node.reconstructed
        return node.settings.get(self.name, default)

    def flag(self, node: Node) -> bool:
        """What bare ``get(...)`` and ``~get(...)`` pick on: a boolean attribute, or the node's address."""
        if self.name.startswith("/"):
            return node.address == self.name
        if not has_attribute(node, self.name):
            return False
        value = self.get(node)
        if value is None or isinstance(value, bool):
            return bool(value)
        raise TypeError(
            f"get({self.name!r}) selects boolean attributes, but node '{node.address}' has "
            f"{type(value).__name__} {value!r}; compare it with ==, is_in(...), contains(...), or is_not_null()"
        )

    def exists(self) -> NodePredicate:
        """Nodes that have the attribute, whatever its value."""
        return NodePredicate(lambda node: has_attribute(node, self.name))

    def __and__(self, other: NodeSelector) -> NodePredicate:
        return NodePredicate.from_selector(self) & other

    def __or__(self, other: NodeSelector) -> NodePredicate:
        return NodePredicate.from_selector(self) | other

    def __invert__(self) -> NodePredicate:
        return ~NodePredicate.from_selector(self)

    def __bool__(self) -> bool:
        raise TypeError("Use ~rf.get(...) for negated predicates; Python 'not rf.get(...)' cannot build a predicate")

    def named(self, *values: Any) -> tuple[str, ...]:
        """The addresses that this names, alone or compared with ``values``."""
        if self.name.startswith("/"):
            return (self.name,)
        return tuple(value for value in values if isinstance(value, str)) if self.name == "address" else ()

    def is_in(self, values: Iterable[Any]) -> NodePredicate:
        """Nodes whose attribute is one of ``values``."""
        candidates = tuple(values)
        return NodePredicate(lambda node: self.get(node) in candidates, self.named(*candidates))

    def matches(self, pattern: str | re.Pattern[str]) -> NodePredicate:
        """Nodes whose attribute, as text, has a match for the regular expression ``pattern``."""
        regex = re.compile(pattern) if isinstance(pattern, str) else pattern
        return NodePredicate(lambda node: regex.search(str(self.get(node, ""))) is not None)

    def contains(self, value: Any) -> NodePredicate:
        """Nodes whose attribute, a collection such as ``children`` or ``source``, holds ``value``."""
        return NodePredicate(lambda node: value in (self.get(node) or ()))

    def is_null(self) -> NodePredicate:
        """Nodes whose attribute is None or missing."""
        return NodePredicate(lambda node: self.get(node) is None)

    def is_not_null(self) -> NodePredicate:
        """Nodes whose attribute has a value."""
        return NodePredicate(lambda node: self.get(node) is not None)

    def __eq__(self, other: object) -> NodePredicate:  # type: ignore[override]
        return NodePredicate(lambda node: self.get(node) == other, self.named(other))

    def __ne__(self, other: object) -> NodePredicate:  # type: ignore[override]
        return NodePredicate(lambda node: self.get(node) != other, self.named(other))

    __hash__ = None  # type: ignore[assignment]


def get(name: str, /) -> NodeAttribute:
    """Pick nodes: the one at an address, as ``rf.get("/orders/amount")`` does, or those an attribute picks, such as
    ``rf.get("type") == "number"`` and ``rf.get("predict")``.

    An address starts with ``/``, which alone is the root's. ``rf.get("/plan")`` is ``rf.get("address") == "/plan"``.
    """
    return NodeAttribute(name)


type NodeSelector = NodePredicate | NodeAttribute | Callable[[Node], bool]


def options(field: Mapping[str, Any]) -> dict[str, Any]:
    """A leaf's type options: those it was declared with, and the defaults of any its type describes."""
    from relflow.leaves import DESCRIPTIONS

    described = DESCRIPTIONS.get(field["type"], {}).get("properties", {})
    found = {name: schema["default"] for name, schema in described.items() if "default" in schema}
    return {name: held(value) for name, value in {**found, **field.get("options", {})}.items()}


def settings(data: Mapping[str, Any], root: bool = False) -> dict[str, Any]:
    """What a selection sees of a declared node."""
    if root:
        return {
            "name": None,
            "type": "branch",
            "source": data.get("source"),
            "length": 1,
            "overflow": "error",
            **data["shape"],
            **policies(data.get("policy")),
        }
    match data["node"]:
        case "leaf":
            return {
                **options(data),
                "name": data["name"],
                "type": data["type"],
                "predict": data.get("predict", False),
                "source": tuple(data.get("source", ())),
                "active": data.get("active", True),
                "nullable": data.get("nullable", True),
                "description": data.get("description"),
                **policies(data.get("policy")),
            }
        case "branch":
            return {
                "name": data["name"],
                "type": "branch",
                "source": data.get("source"),
                "length": data.get("length"),
                "overflow": data.get("overflow", "tail"),
                **data["shape"],
                "description": data.get("description"),
                **policies(data.get("policy")),
            }
        case _:
            return {
                "name": data["name"],
                "type": "index",
                "source": data.get("source"),
                "granularity": data.get("granularity"),
                "description": data.get("description"),
            }


class Tree:
    """A model's declaration as nodes, ready to pick from and to change."""

    def __init__(self, model: Model) -> None:
        self.declaration: dict[str, Any] = json.loads(model.native.declaration)
        fields = {address for address, *_ in model.native.leaves()}
        self.reconstructed = fields.intersection(model.objectives) - set(model.targets)
        self.root = Node(self.declaration, None, settings(self.declaration, root=True))
        self.root.children = self.grow(self.declaration["fields"], self.root)

    def grow(self, fields: list[dict[str, Any]], parent: Node) -> tuple[Node, ...]:
        nodes = []
        for field in fields:
            node = Node(field, parent, settings(field))
            node.reconstructed = node.address in self.reconstructed
            if field["node"] == "branch":
                node.children = self.grow(field["fields"], node)
            nodes.append(node)
        return tuple(nodes)

    def nodes(self) -> list[Node]:
        """Every node, the root first, each before its children."""
        return [self.root, *self.root.descendants]

    def at(self, address: str) -> Node:
        """The node at an address, whose first ``/`` may be left out."""
        if not isinstance(address, str):
            raise TypeError(f"a field is found by its name or address, such as '/orders/amount', got {address!r}")
        full = address if address.startswith("/") else f"/{address}"
        found = {node.address: node for node in self.nodes()}
        if full not in found:
            raise KeyError(unknown(full, list(found)[1:]))
        return found[full]

    def select(self, predicates: Sequence[NodeSelector], include_root: bool) -> list[Node]:
        """The nodes that pass every predicate. An address that a predicate names has to be a node's."""
        tests = [NodePredicate.from_selector(item) for item in predicates]
        for address in (address for test in tests for address in test.addresses):
            self.at(address)
        return [
            node
            for node in self.nodes()
            if (include_root or node is not self.root) and all(test(node) for test in tests)
        ]

    def find(self, path: tuple[int, ...]) -> Node | None:
        """The node at positions ``path`` among each level's children, if it is still there."""
        node = self.root
        for at in path:
            if at >= len(node.children):
                return None
            node = node.children[at]
        return node

    def put(self, node: Node, values: Mapping[str, Any]) -> None:
        """Change settings of a node in the declaration. Those of its shape change together, as one may need
        another."""
        shape = {name: value for name, value in values.items() if name in SHAPE and node.type == "branch"}
        if shape:
            node.data["shape"] = dataclasses.asdict(Shape(**node.data["shape"]).override(shape, node.address))
            node.settings |= node.data["shape"]
        for name, value in values.items():
            if name not in shape:
                self.set(node, name, value)

    def set(self, node: Node, name: str, value: Any) -> None:
        """Change one setting of a node in the declaration, other than one of its shape."""
        data, now = node.data, node.settings.get(name, MISSING)
        if name in BUILTINS:
            raise AttributeError(f"{name} follows from where '{node.address}' sits, so it cannot be set")
        if name in POLICY and name in node.settings:
            # Where it may sit is checked with the whole model.
            now = {key: node.settings[key] for key in POLICY if key in node.settings}
            declared = policy(node.address, **{**now, name: value})
            if declared is None:
                data.pop("policy", None)
            else:
                data["policy"] = declared
            node.settings[name] = value
            return
        if node.type == "branch" and name in ("source", "length", "overflow"):
            check_shape(node.address, **{name: value})
        elif node.type == "index" and name in ("granularity", "source"):
            check("index", node.address, **{name: value})
        elif name in SHARED and not (name == "source" and value is None):
            check("leaf", node.address, **{name: value})
        if node.type == "branch" and name == "source":
            data.pop("source", None)
            data |= {} if value is None else {"source": value}
            node.settings["source"] = value
            return
        if node.parent is None:
            if value != now:
                if name == "name":
                    raise ValueError(f"model root must be anonymous, got name {value!r}")
                raise ValueError("model root must remain a singleton with length=1 and overflow='error'")
            return
        if name == "type":
            if value != now:
                raise ValueError(
                    f"'{node.address}' is a {now} field, and a field's type cannot change. "
                    "Delete it and extend the model with a field of the new type"
                )
            return
        if data["node"] == "leaf" and name == "source":
            data["source"] = [] if value is None else [value] if isinstance(value, str) else list(value)
        elif data["node"] == "leaf" and name not in ("name", "predict", "active", "nullable", "description"):
            data.setdefault("options", {})[name] = written(value, name)
        else:
            data[name] = value
        node.settings[name] = value

    def fields(self, node: Node) -> list[dict[str, Any]]:
        """The declared fields of a branch or the root."""
        return node.data["fields"]


def path(node: Node) -> tuple[int, ...]:
    """Positions of a node among each level's children, from the root."""
    found = []
    while node.parent is not None:
        found.append(node.parent.children.index(node))
        node = node.parent
    return tuple(reversed(found))


def allowed(model: Model, action: str) -> None:
    """Refuse to change a model while it trains, evaluates or predicts."""
    active = tuple(name for name, count in getattr(model, "loops", {}).items() if count > 0)
    if active:
        raise RuntimeError(f"model.{action}(...) cannot run while the model is in an active loop: {', '.join(active)}")


@contextmanager
def loop(model: Model, name: str) -> Generator[None, None, None]:
    """Hold off changes to the model while it runs a loop: train, validate, test or predict."""
    loops = vars(model).setdefault("loops", {})
    loops[name] = loops.get(name, 0) + 1
    try:
        yield
    finally:
        loops[name] -= 1
        if not loops[name]:
            del loops[name]


def apply(model: Model, tree: Tree, reset: Iterable[str] = (), seed: int = 0) -> None:
    """Hand the changed declaration to the model. Nothing changes if it is refused."""
    model.native.change(json.dumps(tree.declaration), sorted(reset), seed)
    model._warn_unbounded()
    model.predictors.clear()


def select(model: Model, *predicates: NodeSelector, include_root: bool = True) -> list[Node]:
    """The nodes that pass every predicate, the root first, each before its children."""
    return Tree(model).select(predicates, include_root)


def update(
    model: Model, *predicates: NodeSelector, strict: bool = True, include_root: bool = True, **values: Any
) -> None:
    """Change settings of the selected nodes. See ``Model.update``."""
    allowed(model, "update")
    if not values:
        raise ValueError("update requires at least one field value")
    tree = Tree(model)
    nodes = tree.select(predicates, include_root)
    if not nodes:
        raise ValueError("update matched no nodes")
    if not strict:
        missing = [name for name in values if not any(has_attribute(node, name) for node in nodes)]
        if missing:
            raise AttributeError(
                f"selected schema nodes have no attribute(s): {missing}; "
                "declare options explicitly and use description for notes"
            )
    for node in nodes:
        missing = [name for name in values if not has_attribute(node, name)]
        if missing and strict:
            raise AttributeError(f"{node.address} has no attribute(s): {missing}")
        tree.put(node, {name: value for name, value in values.items() if has_attribute(node, name)})
    apply(model, tree)


def extend(
    model: Model,
    *predicates: NodeSelector,
    fields: Mapping[str, Any] | None = None,
    include_root: bool = True,
    **children: Any,
) -> None:
    """Add fields to the one selected branch. See ``Model.extend``."""
    allowed(model, "extend")
    if fields is None:
        fields = {}
    if not isinstance(fields, Mapping):
        raise TypeError("fields must be a mapping from child names to definitions")
    duplicates = fields.keys() & children.keys()
    if duplicates:
        raise ValueError(f"duplicate field name(s): {sorted(duplicates)}")
    added = check_fields({**fields, **children}, "extend")
    if not added:
        raise ValueError("extend requires at least one schema field")
    tree = Tree(model)
    candidates = [node for node in tree.select(predicates, include_root) if node.type == "branch"]
    if len(candidates) != 1:
        raise ValueError(f"extend requires exactly one matching branch node, found {len(candidates)}")
    parent = candidates[0]
    duplicates = sorted(name for name in added if name in {child.name for child in parent.children})
    if duplicates:
        raise ValueError(f"duplicate field name(s): {duplicates}")
    tree.fields(parent).extend(node.describe(name, model.preset) for name, node in added.items())
    apply(model, tree, seed=draw())


def delete(model: Model, *predicates: NodeSelector, include_root: bool = False) -> None:
    """Remove the selected nodes and everything below them. See ``Model.delete``."""
    allowed(model, "delete")
    if not predicates:
        raise ValueError("delete requires at least one predicate")
    tree = Tree(model)
    selected = tree.select(predicates, include_root)
    if not selected:
        raise ValueError("delete matched no nodes")
    if tree.root in selected:
        raise ValueError("delete cannot remove the root branch")
    chosen = {id(node) for node in selected}
    tops = [node for node in selected if not any(id(above) in chosen for above in node.ancestors)]
    removed = {id(node) for top in tops for node in (top, *top.descendants)}
    leaves = [node for node in tree.nodes() if node.data.get("node") == "leaf" and id(node) not in removed]
    if not leaves:
        raise ValueError("delete would remove every request")
    for branch in tree.nodes():
        if branch.type != "branch" or id(branch) in removed:
            continue
        if not any(id(below) not in removed and below.data.get("node") == "leaf" for below in branch.descendants):
            raise ValueError(f"delete would leave branch '{branch.address}' without request descendants")
    for top in tops:
        siblings = tree.fields(top.parent)  # type: ignore[arg-type]
        siblings.remove(top.data)
    apply(model, tree)


def reset(model: Model, *predicates: NodeSelector, include_root: bool = True, descendants: bool = False) -> None:
    """Learn the selected nodes again from scratch. See ``Model.reset``."""
    allowed(model, "reset")
    tree = Tree(model)
    selected = tree.select(predicates, include_root)
    if not selected:
        raise ValueError("reset matched no nodes")
    nodes = [below for node in selected for below in (node, *(node.descendants if descendants else ()))]
    addresses = {node.address for node in nodes if node.type != "index"}
    if not addresses:
        raise ValueError("reset matched no runtime nodes")
    apply(model, tree, reset=addresses, seed=draw())


@contextmanager
def override(
    model: Model, *predicates: NodeSelector, strict: bool = True, include_root: bool = True, **values: Any
) -> Generator[None, None, None]:
    """Change settings of the selected nodes for the length of a ``with`` block. See ``Model.override``."""
    allowed(model, "override")
    tree = Tree(model)
    before = []
    for node in tree.select(predicates, include_root):
        names = {name for name in values if name in node.settings}
        # Another kind of mixer or reducer changes a number beside it, so a shape is put back whole.
        names |= {name for name in SHAPE if names & set(SHAPE) and name in node.settings}
        before.append((path(node), {name: copy.deepcopy(node.settings[name]) for name in sorted(names)}))
    update(model, *predicates, strict=strict, include_root=include_root, **values)
    try:
        yield
    finally:
        tree = Tree(model)
        for place, kept in before:
            if (node := tree.find(place)) is not None:
                tree.put(node, kept)
        apply(model, tree)
