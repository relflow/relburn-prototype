"""Leaves and branches: how a record is declared."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal, Self, dataclass_transform

import rich.repr

from relflow import native
from relflow.described import Label, Moment, annotation, explained, held
from relflow.given import check, dumps, written
from relflow.tasks import Hide, Task, policy

__all__ = [
    "Branch",
    "Index",
    "Label",
    "Leaf",
    "Moment",
    "leaf_class",
]

Granularity = Literal["seconds", "minutes", "hours", "days", "weeks"]


@dataclass_transform(kw_only_default=True)
@rich.repr.auto
@dataclasses.dataclass(kw_only=True, eq=False, repr=False)
class Leaf:
    """One typed value of a record: what ``rf.Number``, ``rf.Category`` and every other type share.

    Each type has a class of its own, built from the description it gives in Rust, and Rust checks its
    options. Call a class to set them, ``rf.Number(predict=True)``. For the same settings on many leaves,
    bind them once::

        Money = functools.partial(rf.Number, objective="huber")
    """

    kind: ClassVar[str]
    positional: ClassVar[str | None] = None

    predict: bool = False
    """Make it a target: hidden from the model and predicted."""
    source: str | Sequence[str] | None = None
    """What to read instead of the column named like the field, as a path from its record: ``billing.total`` enters a
    struct, ``../signup`` climbs to the parent record, and a bracket reads an element, ``scores[-1]``, a slice,
    ``scores[-5:]``, every element, ``labels[*].name``, or a map's key, ``metrics["risk score"]``. A name that is no
    plain word goes in one too: ``["job code"]``. Types that read several columns take a sequence.
    """
    active: bool = True
    """Whether the model reads or predicts it. An inactive field keeps what it learned, unread."""
    nullable: bool = True
    """Whether a value may be missing. ``False`` makes a null a mistake, as a wrong value is: it fails training,
    and only its own row when predicting or serving."""
    description: str | None = None
    """Notes for people. The model never reads them."""
    hide: Hide = ()
    """Inputs to hide while training: a share of records, a Boolean column that marks them, or several."""
    ablate: float = 0.0
    """The chance that a record goes without this field while training, as input and as answer."""
    task: Task | tuple[Task, ...] | None = None
    """What the model learns about this field besides targets: ``rf.reconstruct(...)``."""

    def __init_subclass__(cls, kind: str | None = None, positional: str | None = None) -> None:
        if kind is None:
            base = next(base.__name__ for base in cls.__mro__[1:] if issubclass(base, Leaf))
            raise TypeError(
                f"'{cls.__name__}' cannot subclass rf.{base}: a type of one's own is not supported. For other "
                f"defaults, use functools.partial(rf.{base}, ...)"
            )
        dataclasses.dataclass(kw_only=True, eq=False, repr=False)(cls)
        cls.kind = kind
        if positional is not None:
            cls.positional = positional
            cls.__init__ = in_order(cls, cls.__init__, positional)  # type: ignore[method-assign]

    def __post_init__(self) -> None:
        who = type(self).__name__
        shared = {name: getattr(self, name) for name in ("predict", "source", "active", "nullable", "description")}
        check("leaf", who, **{name: value for name, value in shared.items() if name != "source" or value is not None})
        policy(who, self.hide, self.ablate, self.task)
        own = {item.name: getattr(self, item.name) for item in dataclasses.fields(self) if item.name not in SHARED}
        native.check(self.kind, who, dumps(own, who), self.sources())

    def __rich_repr__(self) -> rich.repr.Result:
        """What was declared: every setting that is not its default."""
        for item in dataclasses.fields(self):
            yield item.name, getattr(self, item.name), item.default

    def sources(self) -> int:
        """How many columns the field reads."""
        return len(self.source) if isinstance(self.source, (list, tuple)) else 1

    def options(self) -> dict[str, Any]:
        """The type's own options, as JSON keeps them."""
        return {
            item.name: written(getattr(self, item.name), item.name)
            for item in dataclasses.fields(self)
            if item.name not in SHARED
        }

    def describe(self, name: str, preset: Any) -> dict[str, Any]:
        described = {
            "node": "leaf",
            "name": name,
            "type": self.kind,
            "predict": self.predict,
            "source": [self.source] if isinstance(self.source, str) else list(self.source or ()),
            "options": self.options(),
            "active": self.active,
            "nullable": self.nullable,
            "description": self.description,
        }
        if (declared := policy(name, self.hide, self.ablate, self.task)) is not None:
            described["policy"] = declared
        return described


SHARED = frozenset(item.name for item in dataclasses.fields(Leaf))
"""Settings that a field of any type takes."""


def in_order(cls: type, keywords: Any, positional: str) -> Any:
    """An ``__init__`` that also takes one option in order: one argument, or any number with ``*``."""
    many, name = positional.startswith("*"), positional.lstrip("*")

    def init(self: Leaf, *values: Any, **options: Any) -> None:
        if values and name in options or len(values) > 1 and not many:
            raise TypeError(f"{cls.__name__} takes {name} once: in order, or as {name}=")
        if values:
            options[name] = values if many else values[0]
        keywords(self, **options)

    init.__doc__, init.__wrapped__ = keywords.__doc__, keywords  # type: ignore[attr-defined]
    return init


def class_name(kind: str) -> str:
    """The class of a type's fields: ``"number"`` is ``Number``."""
    return "".join(word.capitalize() for word in kind.split("_"))


def leaf_class(kind: str, description: Mapping[str, Any], module: str, bases: tuple[type, ...] = ()) -> type[Leaf]:
    """The class of a type registered in Rust, built from its description. ``bases`` come before ``Leaf``, to
    give it methods besides its options."""
    name, options = class_name(kind), description.get("properties", {})
    namespace: dict[str, Any] = {"__module__": module, "__qualname__": name, "__doc__": explained(description)}
    namespace["__annotations__"] = {option: annotation(schema) for option, schema in options.items()}
    namespace |= {option: held(schema["default"]) for option, schema in options.items() if "default" in schema}
    positional = description.get("positional")
    if positional is not None and options[positional]["type"] == "array":
        positional = f"*{positional}"
    return type(name, (*bases, Leaf), namespace, kind=kind, positional=positional)


@rich.repr.auto
class Index:
    """Where the records of a list sit for its attention: at their value of a column, not their order.

    It reads one integer, date or timestamp per record. The list's attention then sees the
    time between two records instead of how many lie between them. Positions count from the first
    record of each list, so records need not be sorted. Dates and times count ``granularity`` units,
    days by default, and integers count their own. Every record needs one.

    It is never embedded or predicted. Declare the column as another field too if it is also a
    feature, with ``source=``. A branch takes at most one, and the model's own record none::

        class Order(rf.Branch):
            placed = rf.Index(granularity="hours")
            amount = rf.Number
    """

    def __init__(self, *, granularity: Granularity | None = None, source: str | None = None) -> None:
        """Declare the index.

        Args:
            granularity: The time one position stands for, for dates and timestamps.
            source: What to read instead of the column named like the field: a path in the same record.
                ``.`` enters a struct.
        """
        check("index", type(self).__name__, granularity=granularity, source=source)
        self.granularity, self.source = granularity, source

    def __rich_repr__(self) -> rich.repr.Result:
        yield "granularity", self.granularity, None
        yield "source", self.source, None

    def describe(self, name: str, preset: Any) -> dict[str, Any]:
        return {"node": "index", "name": name, "source": self.source, "granularity": self.granularity}


SHAPE = ("layers", "outputs", "heads", "expand", "dropout", "mixer", "reducer", "fieldwise", "causal")
"""The settings that say how a list, or a model's own record, computes."""


def chosen(**settings: Any) -> dict[str, Any]:
    """Those of a shape's settings that were given. ``None`` leaves one to the preset."""
    return {name: value for name, value in settings.items() if value is not None}


def check_shape(who: str, **given: Any) -> None:
    """Check settings of a list or of a model's own record, by name."""
    for name, value in given.items():
        if settle(value) is not None:
            raise TypeError(f"{who}: {name} is a setting. Declare a field of that name as fields={{{name!r}: ...}}")
    check("shape", who, **{name: value for name, value in given.items() if name in SHAPE})
    check("branch", who, **{name: value for name, value in given.items() if name not in SHAPE})


def lift(cls: type) -> None:
    """Take the nodes a class body declares out of the class and keep them in ``cls._declared``, so that a field
    named like a method, such as ``test``, does not replace it. A name that a class gives another value, as in
    ``plan = None``, drops the node it inherits."""
    given = [(name, value) for name, value in vars(cls).items() if not name.startswith("__")]
    declared: dict[str, Any] = {name: settle(value) for name, value in given}
    for name, node in declared.items():
        if node is not None:
            delattr(cls, name)
    cls._declared = declared


def members(cls: type) -> dict[str, Leaf | Branch | Index]:
    """The nodes declared on a class and its parents, in order."""
    found: dict[str, Any] = {}
    for owner in reversed(cls.__mro__):
        found.update(vars(owner).get("_declared", {}))
    return {name: node for name, node in found.items() if node is not None}


def settle(value: Any) -> Leaf | Branch | Index | None:
    """A declared node. ``rf.Number`` means ``rf.Number()``, and so does a partial of it."""
    made = value.func if isinstance(value, functools.partial) else value
    if isinstance(made, type) and issubclass(made, Leaf | Branch | Index) and value is not Branch:
        value = value()
    return value if isinstance(value, Leaf | Branch | Index) else None


def check_fields(fields: Mapping[str, Any], place: str) -> dict[str, Leaf | Branch | Index]:
    """Settle fields given by keyword, naming the first that is none."""
    settled = {name: settle(value) for name, value in fields.items()}
    for name, node in settled.items():
        if node is None:
            raise TypeError(
                f"'{name}' in {place} is not a field: {fields[name]!r}. Use rf.Number, rf.Branch(...) or the like"
            )
    return settled


@rich.repr.auto
class Branch:
    """A list of records inside a record.

    Declare one as a class and place it with its settings, or pass its fields directly::

        class Order(rf.Branch):
            amount = rf.Number
            channel = rf.Category

        orders = Order(length=32)
        visits = rf.Branch(page=rf.Category, length=8)

    Settings left out come from the model's preset.

    While serving, a list with no ``length`` lets untrusted rows decide how many records a batch holds, which can
    exhaust memory or compute. Give each list a finite ``length``, and limit the size of requests, before serving
    publicly: the batch size alone does not bound nested lists. A model warns of such lists when it is made, changed
    or loaded.
    """

    def __init__(
        self,
        *,
        source: str | None = None,
        length: int | None = None,
        overflow: Literal["tail", "head", "error", "random"] = "tail",
        layers: int | None = None,
        outputs: int | None = None,
        heads: int | None = None,
        expand: int | None = None,
        dropout: float | None = None,
        mixer: str | None = None,
        reducer: str | None = None,
        fieldwise: bool | None = None,
        causal: bool | None = None,
        hide: Hide = (),
        ablate: float = 0.0,
        task: Task | tuple[Task, ...] | None = None,
        fields: Mapping[str, Any] | None = None,
        **more: Any,
    ) -> None:
        """Place the branch in a record. ``None`` leaves a setting to the preset, from ``layers`` to ``causal``.

        Args:
            source: The list to read instead of the one named like the branch: a path in the parent's record, such as
                ``data.events`` or ``events[-32:]``. The fields beneath read the records it selects.
            length: Most records to keep. ``None`` keeps all, which a model warns of: see the class.
            overflow: Which records to keep of a longer list: the last, the first, or fail. ``"random"``
                keeps a full window at a place drawn for each list while training, and the last otherwise.
            layers: How many times the records of a list read each other. 0 is no mixer: they stay apart. A
                convolution takes as many as see the whole list, unless told.
            outputs: How many tokens a list becomes, for its parent to read.
            heads: Heads of the attention that does either.
            expand: Hidden width of the feed-forward, as a multiple of the model's width.
            dropout: Share of values zeroed while training, in what each layer of the branch adds.
            mixer: How records read each other: ``"transformer"``, attention over the whole list;
                ``"convolution"``, dilated convolutions over records in their order, one token each, whose cost grows
                with the list's length and not its square; or a mixer that Rust registers by name.
            reducer: How a list becomes tokens: ``"attention"``, learned queries that read it, one for each
                output, or ``"mean"``, the mean of it, which is one output.
            fieldwise: Whether every field of every record is a token of its own that the others read. ``False`` pools
                each record into one token first, which makes long lists of many fields far cheaper to read. A target in
                the list is then read from its own record's token.
            causal: Whether a record reads only those before it in its list, never a later one, for targets in the
                list that are to be told from the past alone. Each record is then one token.
            hide: Inputs to hide while training, in every field beneath it: a share of records, a
                Boolean column of its records that marks them, or several.
            ablate: The chance that a record goes without its whole list while training.
            task: What the model learns of its records: ``rf.reconstruct(...)`` of the fields beneath it,
                ``rf.forecast(...)`` of its last ones, ``rf.contrast(...)`` between them, or several.
            fields: Fields whose names clash with these settings.
            more: Fields, in addition to those of the class.
        """
        place = f"branch {type(self).__name__}"
        self.fields = members(type(self)) | check_fields({**(fields or {}), **more}, place)
        self.source, self.length, self.overflow = source, length, overflow
        self.shape = chosen(
            layers=layers,
            outputs=outputs,
            heads=heads,
            expand=expand,
            dropout=dropout,
            mixer=mixer,
            reducer=reducer,
            fieldwise=fieldwise,
            causal=causal,
        )
        who = type(self).__name__
        check_shape(who, **self.shape, source=source, length=length, overflow=overflow)
        self.policy = policy(who, hide, ablate, task)
        self.masks = {"hide": hide, "ablate": ablate, "task": task}

    @classmethod
    def series(cls, *, length: int | None = None, **settings: Any) -> Self:
        """A list whose records are steps in time, the oldest first, such as the readings of a sensor::

            readings = Reading.series(length=336)

        Each record is one token, and a convolution mixes them, each reading only itself and those before it:
        ``fieldwise=False, mixer="convolution", causal=True``, unless ``settings`` say otherwise. They are those of any
        branch. It sorts nothing: the data brings the records in their order.
        """
        return cls(length=length, **({"fieldwise": False, "mixer": "convolution", "causal": True} | settings))

    def __init_subclass__(cls, **options: Any) -> None:
        super().__init_subclass__(**options)
        lift(cls)

    def __rich_repr__(self) -> rich.repr.Result:
        """What was declared: its fields, and every setting that is not its default."""
        yield from self.fields.items()
        yield "source", self.source, None
        yield "length", self.length, None
        yield "overflow", self.overflow, "tail"
        yield from self.shape.items()
        for name, value in self.masks.items():
            yield name, value, {"hide": (), "ablate": 0.0, "task": None}[name]

    def describe(self, name: str, preset: Any) -> dict[str, Any]:
        described = {
            "node": "branch",
            "name": name,
            "fields": [node.describe(name, preset) for name, node in self.fields.items()],
            "length": self.length,
            "overflow": self.overflow,
            "shape": dataclasses.asdict(preset.branch.override(self.shape, type(self).__name__)),
        }
        if self.source is not None:
            described["source"] = self.source
        if self.policy is not None:
            described["policy"] = self.policy
        return described
