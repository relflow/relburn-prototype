"""The settings that Rust declares: of tasks, training, checkpoints and shapes, each group as a class.

Written by ``python -m relflow.generate`` from each group's description. Do not edit.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from typing import Literal

__all__ = [
    "AdamW",
    "Checkpoint",
    "Contrast",
    "Decoder",
    "Forecast",
    "Reconstruct",
    "Shape",
    "Training",
]


@dataclass(frozen=True)
class AdamW:
    """AdamW's settings, and which weights decay: ``Model.fit(optimizer=...)``. ``fit`` also takes them directly.

    Linear weight matrices decay. Biases follow ``decay_bias`` and other weights of one dimension
    follow ``decay_1d``. Embedding tables, queries and gains never decay, nor do weights whose names
    hold one of ``no_decay`` outside the addresses of fields.
    """

    learning_rate: float
    """Step size of AdamW."""
    weight_decay: float
    """Decay of linear weights."""
    betas: tuple[float, ...]
    """How slowly AdamW's two moments forget."""
    eps: float
    """What AdamW adds to the root of its second moment."""
    decay_bias: bool
    """Decay biases too."""
    decay_1d: bool
    """Decay other weights of one dimension, such as gains, too."""
    no_decay: tuple[str, ...]
    """Weights whose names hold any of these never decay."""

    def __init__(
        self,
        learning_rate: float,
        *,
        weight_decay: float = 0.01,
        betas: Sequence[float] = (0.9, 0.95,),
        eps: float = 1e-08,
        decay_bias: bool = False,
        decay_1d: bool = False,
        no_decay: Sequence[str] = ("norm",),
    ) -> None: ...


@dataclass(frozen=True)
class Checkpoint:
    """What a run saves, which weights it ends with, and when it stops: ``Model.fit(checkpoint=...)``.

    ```python
    model.fit(train, valid, checkpoint=rf.Checkpoint(keep="best", patience=3))
    model.fit(train, checkpoint=rf.Checkpoint(path="runs/churn", every=500, resume=True))
    ```

    The second carries on from its last save when it is run again, so one command starts a run and restarts it.
    """

    path: str | PathLike[str] | None
    """A folder to save the run in: ``last.rf`` after every epoch, and ``best.rf`` at each better one. Each opens
    with ``rf.load`` as the model its run would predict with.
    """
    every: int | None
    """Also save ``last.rf`` every this many steps."""
    resume: bool
    """Carry on from ``last.rf`` when the folder has one, as if the run had never stopped, and start afresh when it
    has none. The other settings have to be those of the run that saved it.
    """
    keep: Literal["last", "best"]
    """The weights the run ends with: those of its last step, or of its best epoch."""
    monitor: str
    """What makes an epoch better: the ``validation`` loss, the training ``loss``, or a metric that the validation
    pass measures of a target, by its name in ``model.history``, such as ``.churn/validate.auc.content``.
    """
    mode: Literal["min", "max"] | None
    """Whether ``monitor`` should go down or up. ``None`` is up for accuracy, AUROC, precision, recall, specificity,
    F1 and coverage, and down for anything else.
    """
    patience: int | None
    """Stop after this many epochs without a better one. ``None`` runs every epoch."""
    min_delta: float
    """The least change of ``monitor`` that counts as better."""

    def __init__(
        self,
        *,
        path: str | PathLike[str] | None = None,
        every: int | None = None,
        resume: bool = False,
        keep: Literal["last", "best"] = "last",
        monitor: str = "validation",
        mode: Literal["min", "max"] | None = None,
        patience: int | None = None,
        min_delta: float = 0.0,
    ) -> None: ...


@dataclass(frozen=True)
class Contrast:
    """Ask the model to tell the records of a branch's lists apart: a task that needs no answers, for lists that have
    few or none:

    ```python
    visits = Visit.series(length=200, task=rf.contrast())
    ```

    In every batch it learns from, the branch cuts two overlapping windows out of each list and reads each by itself.
    What it makes of a record in one window should be nearer to what it makes of the same record in the other than to
    other records of the list, and than to the other lists of the batch. It compares the windows again with every two
    neighbours pooled into one, and so on, so that it learns to tell long stretches apart as well as single records.

    Give it as ``task=`` to a branch, whose records are then read as one token each (``fieldwise=False``). The branch
    reads its lists whole for everything else, and predictions cut no windows. Lists are compared with those trained
    at once on the same device: where ``fit`` splits its batches to fit the card's memory, with fewer.
    """

    width: int | None
    """Records in a window. Two windows of the most records a list can hold, 128 each at most, if left out. A
    shorter list is read whole in both.
    """
    overlap: float
    """The least share of a window that the other one overlaps."""
    mask: float
    """The chance that a window hides a record, drawn for each window by itself, so that the same record cannot
    be found by what it holds alone.
    """

    def __init__(
        self,
        *,
        width: int | None = None,
        overlap: float = 0.5,
        mask: float = 0.5,
    ) -> None: ...


@dataclass(frozen=True)
class Decoder:
    """How the decoders of targets compute."""

    heads: int
    """Heads of the attention that asks for a target."""
    expand: int
    """Hidden width of its feed-forward, as a multiple of the model's width."""

    def __init__(
        self,
        *,
        heads: int = 4,
        expand: int = 8,
    ) -> None: ...


@dataclass(frozen=True)
class Forecast:
    """Ask the model to tell the last ``horizon`` records of a list from those before them:

    ```python
    class Day(rf.Branch):
        sold = rf.Number
        price = rf.Number
        weekday = rf.Enum(*range(7))

    days = Day.series(length=90, task=rf.forecast(horizon=7, targets="sold", known="weekday"))
    ```

    Give it as ``task=`` to a branch with a ``length`` and ``overflow="tail"`` or ``"random"``, whose records come in
    their order, the oldest first. Training, validation and tests read ``length + horizon`` records of a list. In the
    last ``horizon`` of them, but never in all of a shorter list, every field is hidden except those ``known`` ahead,
    and the ``targets`` are asked for.

    A prediction tells the records at the end of each list whose targets are all null, ``horizon`` of them at most, from
    up to ``length`` records before them. Give those records with what is known of them, a calendar or a plan; the
    targets may be left out of the data altogether. Each answer says in ``inferred`` whether it was asked for.
    """

    horizon: int
    """How many records to tell."""
    targets: str | tuple[str, ...]
    """The branch's own fields to tell, by name."""
    known: str | tuple[str, ...]
    """Its fields that stay to be read in the records it tells. Each needs a value there."""

    def __init__(
        self,
        *,
        horizon: int,
        targets: str | Sequence[str],
        known: str | Sequence[str] = (),
    ) -> None: ...


@dataclass(frozen=True)
class Reconstruct:
    """Ask the model to recover chosen input values from the rest: a task that needs no answers beside the data.

    Give it as ``task=`` to a field, a branch or the model. With no selector every value is chosen.
    A Boolean column (``query``) marks values to choose, and ``rate`` draws a share of them again in
    every batch. Chosen values read as masked, or with ``ablate=True`` leave the encoder entirely, and
    the model learns to say what they were. Validation and tests draw the same values in every epoch.
    Predictions answer only tasks that do not draw at random, at the values their query marks, and
    say so in an ``inferred`` flag.
    """

    rate: float | None
    """Share of records to choose, drawn again for every batch. ``1.0`` chooses all of them, and
    ``0.0`` turns the task off.
    """
    query: str | None
    """The path of a Boolean in the declaring record that marks the records to choose. ``.`` enters
    a struct.
    """
    span: int | None
    """On a branch: choose runs of this many neighbouring records rather than single ones. Needs
    ``rate``.
    """
    ignore: str | tuple[str, ...]
    """On a branch or the model: direct children to leave alone."""
    ablate: bool
    """Take the chosen values out of the encoder instead of reading them as masked."""
    fields: int | None
    """On a branch or the model: in every batch, choose this many of the leaves beneath it at
    random, and reconstruct only those.
    """

    def __init__(
        self,
        *,
        rate: float | None = None,
        query: str | None = None,
        span: int | None = None,
        ignore: str | Sequence[str] = (),
        ablate: bool = False,
        fields: int | None = None,
    ) -> None: ...


@dataclass(frozen=True)
class Shape:
    """How a model's own record or a branch computes: the settings of an ``rf.Branch``, each with a value."""

    layers: int | None
    """How many times the records of a list read each other. 0 is no mixer: they stay apart, and ``None`` the mixer's
    own number: one of a transformer, and of a convolution as many as see the whole list.
    """
    outputs: int
    """How many tokens a list becomes, for its parent to read."""
    heads: int
    """Heads of the attention that does either."""
    expand: int
    """Hidden width of the feed-forward, as a multiple of the model's width."""
    dropout: float
    """Share of values zeroed while training, in what each layer of the branch adds."""
    mixer: Literal["transformer", "convolution"]
    """How records read each other: ``"transformer"``, attention over the whole list, or ``"convolution"``, dilated
    convolutions over records in their order.
    """
    reducer: Literal["attention", "mean"]
    """How a list becomes tokens: ``"attention"``, learned queries that read it, one for each output, or ``"mean"``,
    the mean of it, which is one output.
    """
    fieldwise: bool | None
    """Whether every field of every record is a token of its own that the others read. ``False`` pools each record into
    one token first. ``None`` is ``True``, unless another setting reads the records of a list as steps.
    """
    causal: bool
    """Whether a record reads only those before it in its list, never a later one."""

    def __init__(
        self,
        *,
        layers: int | None = 1,
        outputs: int = 1,
        heads: int = 4,
        expand: int = 8,
        dropout: float = 0.0,
        mixer: Literal["transformer", "convolution"] = "transformer",
        reducer: Literal["attention", "mean"] = "attention",
        fieldwise: bool | None = None,
        causal: bool = False,
    ) -> None: ...


@dataclass(frozen=True)
class Training:
    """How a model trains."""

    epochs: int
    """Passes over the training data."""
    batch_size: int
    """Rows per step."""
    learning_rate: float
    """Step size of AdamW."""
    weight_decay: float
    """Decay of linear weights."""
    clip: float
    """Largest norm of all gradients together. 0 leaves them as they are."""
    average: float
    """How slowly the running average of the weights forgets. Predictions use the average."""
    shuffle: int
    """Rows each training row is shuffled among. 0 keeps the source's order."""

    def __init__(
        self,
        *,
        epochs: int = 8,
        batch_size: int = 64,
        learning_rate: float = 0.00015,
        weight_decay: float = 0.01,
        clip: float = 0.25,
        average: float = 0.995,
        shuffle: int = 16384,
    ) -> None: ...
