"""The class of every data type.

Written by ``python -m relflow.generate`` from each type's description. Do not edit.
"""

from collections.abc import Sequence
from typing import Literal, overload

from relflow.fields import Label, Leaf, Moment
from relflow.tasks import Hide, Task
from relflow.groups import Grouping

__all__ = [
    "Boolean",
    "Category",
    "Coordinates",
    "Duration",
    "Enum",
    "Group",
    "Hash",
    "Number",
    "Ordinal",
    "Period",
    "Set",
    "Text",
    "Vector",
]


class Boolean(Leaf):
    """True or false, also given as 1 and 0. Predicts a ``value`` and the ``probability`` of true.

    ``threshold`` affects the decision metrics alone: accuracy, precision, recall and
    specificity count a probability of true above it as true. The prediction stays the probability.
    """

    threshold: float | tuple[float, ...]
    """Where a probability of true counts as true for the decision metrics: one value in [0, 1], or a list of
    them, each measured, repeats left out.
    """

    def __init__(
        self,
        *,
        threshold: float | Sequence[float] = (0.5,),
        predict: bool = False,
        source: str | Sequence[str] | None = None,
        active: bool = True,
        nullable: bool = True,
        description: str | None = None,
        hide: Hide = (),
        ablate: float = 0.0,
        task: Task | tuple[Task, ...] | None = None,
    ) -> None: ...


class Category(Leaf):
    """Labels learned from the data: booleans, integers, floats, text or bytes. Predicts a ``value``,
    of the type its column has, and its ``probability``.

    Labels are learned when the model profiles its data, and while training for those the profile
    did not read, in the order they come. A label is found as Python's ``==`` finds it, so ``1.0`` is
    the label ``1``; one never learned reads as unknown. NaN reads as ``other``. What is learned of a
    label is one for every Category and Set of the model that holds it.
    """

    unknown: float
    """Share of known labels read as unknown while training, to learn what an unknown one means."""
    top: int
    """Also predict this many of the likeliest labels, as ``top``."""

    def __init__(
        self,
        *,
        unknown: float = 0.01,
        top: int = 0,
        predict: bool = False,
        source: str | Sequence[str] | None = None,
        active: bool = True,
        nullable: bool = True,
        description: str | None = None,
        hide: Hide = (),
        ablate: float = 0.0,
        task: Task | tuple[Task, ...] | None = None,
    ) -> None: ...


class Coordinates(Leaf):
    """A place on Earth: a latitude within ±90 degrees and a longitude within ±180. Predicts a
    ``value``, ``[latitude, longitude]``.

    It reads one column of ``[latitude, longitude]`` pairs, or ``source=(latitude, longitude)``. A
    pair with a missing half is missing, and one with a NaN or an infinity is not a measurement.
    Predictions are scored by the angle between them and the truth, so the date line is no edge.
    """

    def __init__(
        self,
        *,
        predict: bool = False,
        source: str | Sequence[str] | None = None,
        active: bool = True,
        nullable: bool = True,
        description: str | None = None,
        hide: Hide = (),
        ablate: float = 0.0,
        task: Task | tuple[Task, ...] | None = None,
    ) -> None: ...


class Duration(Leaf):
    """Time from a start to an end, in fixed units, read and predicted as a number. Predicts a ``value``.

    It reads dates, timestamps or ISO text: two columns, ``source=(start, end)``, or one column and a
    declared ``start`` or ``end``. One column defaults to the one named like the field. The duration is
    ``end - start`` in ``granularity`` units, negative when the end comes first. Two columns of timestamps
    both have a timezone, or neither does. Text is read as a period reads it: an offset turns it to UTC, and
    without one it counts as UTC. With ``delta=True``, a field in a branch reads one column, and each moment
    ends a duration that starts at the moment of the record before it in its list:

    ```python
    tenure = rf.Duration(source="signup", end=datetime.date(2027, 1, 1))
    wait = rf.Duration(source=("placed", "shipped"), granularity="hours")
    since = rf.Duration(source=("../signup", "placed"))
    gap = rf.Duration(source="placed", delta=True, granularity="hours")
    ```
    """

    start: Moment | None
    """A moment every record starts at, when only the end is read."""
    end: Moment | None
    """A moment every record ends at, when only the start is read."""
    granularity: Literal["seconds", "minutes", "hours", "days", "weeks"]
    """The unit a duration counts."""
    delta: bool
    """Measure each moment from the one in the record before it in its list, as the data holds the
    list, before it is cropped to its length. A record first in its list, or after a null record or
    moment, has no duration.
    """
    objective: Literal["mae", "mse", "huber"]
    """The error a predicted duration is trained on. ``mae`` is absolute error on a signed log scale,
    with the absolute error in units beside it, and predicts a median. ``mse`` and ``huber`` are
    squared and Huber's error in units, and ``mse`` predicts a mean.
    """

    def __init__(
        self,
        *,
        start: Moment | None = None,
        end: Moment | None = None,
        granularity: Literal["seconds", "minutes", "hours", "days", "weeks"] = "days",
        delta: bool = False,
        objective: Literal["mae", "mse", "huber"] = "mae",
        predict: bool = False,
        source: str | Sequence[str] | None = None,
        active: bool = True,
        nullable: bool = True,
        description: str | None = None,
        hide: Hide = (),
        ablate: float = 0.0,
        task: Task | tuple[Task, ...] | None = None,
    ) -> None: ...


class Enum(Leaf):
    """One of a declared list of labels. Predicts a ``value``, one of them, and its ``probability``.

    Give the labels in order, ``rf.Enum("low", "high")``, or as ``values=``. A value is found as Python's
    ``==`` finds it, so ``1`` is not ``"1"``, and one that is not declared is refused.
    """

    values: tuple[Label, ...]
    """The labels, in order."""
    unknown: float
    """Share of labels read as unknown while training, to learn what an unknown one means."""
    top: int
    """Also predict this many of the likeliest labels, as ``top``."""

    @overload
    def __init__(
        self,
        *values: Label,
        unknown: float = 0.01,
        top: int = 0,
        predict: bool = False,
        source: str | Sequence[str] | None = None,
        active: bool = True,
        nullable: bool = True,
        description: str | None = None,
        hide: Hide = (),
        ablate: float = 0.0,
        task: Task | tuple[Task, ...] | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self,
        *,
        values: Sequence[Label],
        unknown: float = 0.01,
        top: int = 0,
        predict: bool = False,
        source: str | Sequence[str] | None = None,
        active: bool = True,
        nullable: bool = True,
        description: str | None = None,
        hide: Hide = (),
        ablate: float = 0.0,
        task: Task | tuple[Task, ...] | None = None,
    ) -> None: ...


class Group(Grouping, Leaf):
    """Labels read through a few groups learned while training, so that labels too many or too rare to
    learn one by one share what is learned of their group.

    Name how many groups there are, ``rf.Group(8)``. A column holds booleans, integers, floats, text or
    bytes. Labels are learned when the model profiles its data, and while training for those the
    profile did not read, in the order they come. Every label learned leans to each group, and reads as
    the group it leans to most. A label is found as Python's ``==`` finds it, so
    ``1.0`` is the label ``1``; one never learned reads as unknown. NaN reads as ``other``.

    A label takes one parameter for each group, where a Category's takes as many as the model is wide: use a
    Group where there are very many labels. A group cannot be predicted.
    """

    groups: int
    """How many groups there are: at least 2."""
    unknown: float
    """Share of known labels read as unknown while training, to learn what an unknown one means."""

    def __init__(
        self,
        groups: int,
        *,
        unknown: float = 0.01,
        predict: bool = False,
        source: str | Sequence[str] | None = None,
        active: bool = True,
        nullable: bool = True,
        description: str | None = None,
        hide: Hide = (),
        ablate: float = 0.0,
        task: Task | tuple[Task, ...] | None = None,
    ) -> None: ...


class Hash(Leaf):
    """An identity, such as a user id, told apart from others only by being equal or not.

    It reads integers, text or bytes through fixed hashes, so it learns nothing of any one value
    and new values need no room. While training, every batch hashes afresh, so no value is learned
    by heart. A hash cannot be predicted.
    """

    def __init__(
        self,
        *,
        predict: bool = False,
        source: str | Sequence[str] | None = None,
        active: bool = True,
        nullable: bool = True,
        description: str | None = None,
        hide: Hide = (),
        ablate: float = 0.0,
        task: Task | tuple[Task, ...] | None = None,
    ) -> None: ...


class Number(Leaf):
    """Integers, floats and decimals. Predicts a ``value``, and with a ``hurdle`` the chance that it is ``cleared``."""

    objective: Literal["mae", "mse", "huber"]
    """The error a predicted number is trained on. ``mae`` is absolute error on a signed log scale,
    with the absolute error in the original units beside it, and predicts a median. ``mse`` and
    ``huber`` are squared and Huber's error in the original units, and ``mse`` predicts a mean.
    """
    hurdle: float | tuple[float, ...] | None
    """A value that many cells hold exactly, or several of them: ``hurdle=0`` for a refund, which most orders have
    none of, or ``hurdle=(0, 1)`` for a share of none or of all. The prediction then also says how likely the
    number is to be ``cleared`` of them all. Under ``mae`` its ``value`` is one of them where that is at least as
    likely as not; ``mse`` and ``huber`` predict means, which lie between. A profile counts such cells as a state of
    their own, ``hurdle``. The others alone scale the number and teach it, and it answers for them all.
    """

    def __init__(
        self,
        *,
        objective: Literal["mae", "mse", "huber"] = "mae",
        hurdle: float | Sequence[float] | None = None,
        predict: bool = False,
        source: str | Sequence[str] | None = None,
        active: bool = True,
        nullable: bool = True,
        description: str | None = None,
        hide: Hide = (),
        ablate: float = 0.0,
        task: Task | tuple[Task, ...] | None = None,
    ) -> None: ...


class Ordinal(Leaf):
    """Ranks, whose gaps count: integers, or labels declared in order. Predicts a ``value``, the nearest
    rank, ties to even, or its label, and with a ``hurdle`` the chance that it is ``cleared``.

    Without ``values``, a column holds integer ranks within ±2**53. With
    ``values=("low", "mid", "high")``, a label's rank is its place.
    """

    values: tuple[Label, ...] | None
    """Labels in rank order."""
    objective: Literal["mae", "mse", "huber"]
    """The error a predicted rank is trained on, before it is rounded. ``mae`` is absolute error on a
    signed log scale, with the absolute error in ranks beside it. ``mse`` and ``huber`` are squared
    and Huber's error in ranks.
    """
    hurdle: Label | tuple[Label, ...] | None
    """A rank that many cells hold, or its label, or several of them: ``hurdle=0`` for the events a user attends,
    which is mostly none. The prediction then also says how likely the rank is to be ``cleared`` of them all.
    Under ``mae`` its ``value`` is one of them where that is at least as likely as not, and another rank
    elsewhere; ``mse`` and ``huber`` predict means, which lie between. A profile counts such cells as a state of
    their own, ``hurdle``. The others alone scale the rank and teach it, and it answers for them all.
    """

    def __init__(
        self,
        *,
        values: Sequence[Label] | None = None,
        objective: Literal["mae", "mse", "huber"] = "mae",
        hurdle: Label | Sequence[Label] | None = None,
        predict: bool = False,
        source: str | Sequence[str] | None = None,
        active: bool = True,
        nullable: bool = True,
        description: str | None = None,
        hide: Hide = (),
        ablate: float = 0.0,
        task: Task | tuple[Task, ...] | None = None,
    ) -> None: ...


class Period(Leaf):
    """Where a moment falls in the calendar: each part a point on a circle, such as the hour of the day.
    It cannot be predicted.

    Name the parts in order, ``rf.Period("day_of_week", "hour_of_day")``, or as ``parts=``. A column holds
    dates, timestamps or text. Text is ISO 8601, read as a duration reads it, such as ``2026-01-31``,
    ``2026-01-31 09:30`` or ``2026-01-31T09:30:00.5+02:00``, and an offset turns it to UTC. A zoned
    timestamp is read on its own wall clock.
    """

    parts: tuple[Literal["day_of_year", "week_of_year", "month_of_year", "day_of_month", "week_of_month", "day_of_week", "hour_of_day", "minute_of_hour", "second_of_minute"], ...]
    """The calendar parts, from ``day_of_year`` down to ``second_of_minute``."""

    @overload
    def __init__(
        self,
        *parts: Literal["day_of_year", "week_of_year", "month_of_year", "day_of_month", "week_of_month", "day_of_week", "hour_of_day", "minute_of_hour", "second_of_minute"],
        predict: bool = False,
        source: str | Sequence[str] | None = None,
        active: bool = True,
        nullable: bool = True,
        description: str | None = None,
        hide: Hide = (),
        ablate: float = 0.0,
        task: Task | tuple[Task, ...] | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self,
        *,
        parts: Sequence[Literal["day_of_year", "week_of_year", "month_of_year", "day_of_month", "week_of_month", "day_of_week", "hour_of_day", "minute_of_hour", "second_of_minute"]],
        predict: bool = False,
        source: str | Sequence[str] | None = None,
        active: bool = True,
        nullable: bool = True,
        description: str | None = None,
        hide: Hide = (),
        ablate: float = 0.0,
        task: Task | tuple[Task, ...] | None = None,
    ) -> None: ...


class Set(Leaf):
    """Any number of labels, in no order, such as tags. Predicts ``members``: each label learned, with
    the probability that it is one.

    A column holds lists of booleans, integers, floats, text or bytes, or one of them per value.
    Labels are learned when the model profiles its data, and while training for those the profile did
    not read, in the order they come. A member is found as Python's ``==`` finds it, so ``1.0`` is the
    label ``1``. A member never learned reads as unknown. What is learned of a label is one for every
    Category and Set of the model that holds it.
    Nulls and NaN in a list are no members, and an empty list is a value.
    """

    unknown: float
    """Share of known members read as unknown while training, to learn what an unknown one means."""
    threshold: float | None
    """Predict only the labels at least this likely. ``None`` predicts every label."""

    def __init__(
        self,
        *,
        unknown: float = 0.01,
        threshold: float | None = None,
        predict: bool = False,
        source: str | Sequence[str] | None = None,
        active: bool = True,
        nullable: bool = True,
        description: str | None = None,
        hide: Hide = (),
        ablate: float = 0.0,
        task: Task | tuple[Task, ...] | None = None,
    ) -> None: ...


class Text(Leaf):
    """Text, read through bert-base-uncased's WordPieces, in one table that every Text field shares.

    A text splits into the 30,522 WordPieces that all-MiniLM-L6-v2 reads: in lower case, without
    accents, at spaces and punctuation, then into the longest pieces the vocabulary holds. Each
    distinct token weighs its count in the text times ``ln((1 + texts) / (1 + texts holding it)) + 1``
    over the field's training texts, and a text's weights are scaled to unit length. Tokens no
    training text of the field held are left out, and a text without any other reads as a learned
    vector of its own. A text is the weighted sum of its tokens' rows, through a linear layer of the
    field's own. Blank text, empty or only spaces, is missing, as a null is. Text cannot be predicted.
    """

    def __init__(
        self,
        *,
        predict: bool = False,
        source: str | Sequence[str] | None = None,
        active: bool = True,
        nullable: bool = True,
        description: str | None = None,
        hide: Hide = (),
        ablate: float = 0.0,
        task: Task | tuple[Task, ...] | None = None,
    ) -> None: ...


class Vector(Leaf):
    """A fixed number of numbers, such as a precomputed embedding. Predicts a ``value`` of as many.

    It reads lists of numbers, every one ``size`` long and without a missing number. A vector with a
    NaN or an infinity reads as a value that is not a measurement.
    """

    size: int
    """The number of coordinates."""
    objective: Literal["l1", "l2"]
    """How a predicted vector is scored: mean absolute or mean squared error over its coordinates."""

    def __init__(
        self,
        *,
        size: int,
        objective: Literal["l1", "l2"] = "l2",
        predict: bool = False,
        source: str | Sequence[str] | None = None,
        active: bool = True,
        nullable: bool = True,
        description: str | None = None,
        hide: Hide = (),
        ablate: float = 0.0,
        task: Task | tuple[Task, ...] | None = None,
    ) -> None: ...
