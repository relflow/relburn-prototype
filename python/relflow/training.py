"""What a run of training can be told beyond plain settings: its optimizer, what it saves and when it stops,
and who hears of its steps."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from relflow import native, settings, show, vocabulary

if TYPE_CHECKING:
    from relflow.model import Model

__all__ = ["AdamW", "Callback", "Checkpoint", "Run", "adamw"]

logger = logging.getLogger("relflow")

BUNDLED = Path(__file__).parent / "cuda"
"""CUDA's math functions, where a released wheel for cards holds them (scripts/wheels.sh)."""


AdamW = adamw = settings.AdamW


class Checkpoint(settings.Checkpoint):
    __doc__ = settings.Checkpoint.__doc__

    def resumes(self) -> bool:
        """Whether there is a run to carry on."""
        return self.resume and self.path is not None and (Path(self.path) / "last.rf").exists()


class Callback:
    """Hooks into training. Override any of them, or pass any object that has some of them.

    ``on_step`` is called after every optimizer step, so it costs a little time; it is only called
    when some callback overrides it. ``on_step`` and ``on_epoch`` stop training by returning False.
    """

    def on_start(self, settings: dict[str, Any]) -> None:
        """Before training, with the settings it uses."""

    def on_step(self, update: dict[str, Any]) -> bool | None:
        """After every step: ``step``, ``epoch``, ``batches``, ``rows``, ``loss`` and ``learning_rate``."""

    def on_epoch(self, report: dict[str, Any]) -> bool | None:
        """After every epoch, with its report."""

    def on_checkpoint(self, path: Path) -> None:
        """After a checkpoint is written."""

    def on_end(self, reports: list[dict[str, Any]]) -> None:
        """After training, with every epoch's report."""


type Listen = Callable[[dict[str, Any]], bool | None]
"""A function that gets a step's metrics or an epoch's report, and stops the training by returning False."""


class Run:
    """One ``fit`` while it trains. Rust calls its methods, and it tells everybody who listens: ``on_step`` and
    ``on_epoch``, the callbacks, the log, the logger and the line that shows how far the run is."""

    def __init__(
        self,
        model: Model,
        settings: Mapping[str, Any],
        devices: Sequence[str],
        *,
        on_step: Listen | None = None,
        on_epoch: Listen | None = None,
        callbacks: Sequence[Any] = (),
        snapshots: Iterable[int] = (),
        log: str | Path | None = None,
    ) -> None:
        self.model, self.settings, self.on_step, self.on_epoch = model, settings, on_step, on_epoch
        self.callbacks = list(callbacks)
        self.snapshots = sorted({int(step) for step in snapshots})
        self.line = show.Progress(settings["epochs"], settings.get("steps"), ", ".join(devices))
        self.file = None if log is None else Path(log).open("a", encoding="utf-8")  # noqa: SIM115 - closed by going()
        self.metrics: dict[str, Any] | None = None
        """Those of the step that ``on_step`` hears of now, to which ``Model.track`` adds."""
        self.means: dict[str, tuple[float, float]] = {}
        """What ``Model.track`` recorded for the epoch: each metric's weighted sum, and the weight."""

    @property
    def measured(self) -> bool:
        """Whether anybody wants what each step measured, for which a card has to finish the step."""
        return self.on_step is not None or self.file is not None or bool(self.snapshots or self.hooks("on_step"))

    @contextmanager
    def going(self) -> Iterator[None]:
        """The time during which Rust trains."""
        self.model._run = self
        try:
            with show.progress(self.line, quiet=logger.level > logging.INFO):
                yield
        finally:
            self.model._run = None
            if self.file is not None:
                self.file.close()

    def hooks(self, name: str) -> list[Callable[..., Any]]:
        """What the callbacks do on a hook. One that ``Callback`` leaves empty does nothing."""
        empty = (None, getattr(Callback, name))
        return [
            getattr(callback, name) for callback in self.callbacks if getattr(type(callback), name, None) not in empty
        ]

    def call(self, name: str, *told: Any) -> bool:
        """Call a hook of every callback that has it. False if any said to stop."""
        answers = [hook(*told) for hook in self.hooks(name)]
        return all(answer is not False for answer in answers)

    def begin(self, predictor: native.Predictor) -> None:
        """The weights that training starts from, as step 0."""
        self.hear({"step": 0, "epoch": 0}, predictor)

    def step(self, told: dict[str, Any], metrics: dict[str, float], predictor: native.Predictor | None) -> bool:
        """A step is done: where the run is, what the step measured, and the weights so far if this is a snapshot."""
        self.line.step(told)
        go = self.hear({name: told[name] for name in ("step", "epoch", "rows")} | metrics, predictor)
        return go and self.call("on_step", told | {"loss": metrics.get("loss/train")})

    def hear(self, metrics: dict[str, Any], predictor: native.Predictor | None) -> bool:
        """Tell ``on_step`` of a step, during which the model predicts with ``predictor``, and log its metrics."""
        self.metrics, self.model._snapshot = metrics, predictor
        try:
            go = self.on_step is None or self.on_step(metrics) is not False
        finally:
            self.metrics = self.model._snapshot = None
        self.write(metrics)
        return go

    def epoch(self, report: dict[str, Any]) -> bool:
        """An epoch is done."""
        losses = {"loss/train_epoch": report["loss"], "loss/validate": report["validation"]}
        tracked = {name: total / weight for name, (total, weight) in self.means.items() if weight}
        self.means = {}
        report["metrics"] = (
            {name: loss for name, loss in losses.items() if loss is not None} | report["metrics"] | tracked
        )
        self.write({"epoch": report["epoch"], "steps": report["steps"], **report["metrics"]})
        self.model.history.append(report)
        self.line.epoch(report)
        logger.info(show.epoch(report, self.settings["epochs"]), extra={"component": "fit", "report": report})
        go = self.call("on_epoch", report)
        return (self.on_epoch is None or self.on_epoch(report) is not False) and go

    def saved(self, path: Path) -> None:
        """A checkpoint was written."""
        self.call("on_checkpoint", path)

    def sparse(self, *found: Any) -> None:
        """A field's labels were read too little, before a pass over the validation data."""
        vocabulary.warn(*found)

    def probed(self, rows: int, accumulate: int, tried: list[tuple[int, float | None]]) -> None:
        """How many rows a card trains at once was found."""
        probed(rows, accumulate, tried)

    def track(self, name: str, value: float, *, on_step: bool, on_epoch: bool, rows: int | None) -> None:
        """Add a metric to the step being told, to the epoch's means, or to both."""
        if on_step and self.metrics is not None:
            self.metrics[name] = value
        if on_epoch:
            weight = self.settings["batch_size"] if rows is None else rows
            total, weights = self.means.get(name, (0.0, 0.0))
            self.means[name] = (total + value * weight, weights + weight)

    def write(self, line: Mapping[str, Any]) -> None:
        """Add a line to the log."""
        if self.file is not None:
            self.file.write(json.dumps(line, allow_nan=True) + "\n")
            self.file.flush()


def probed(rows: int, accumulate: int, tried: list[tuple[int, float | None]]) -> None:
    """Log how many rows a fit trains at once on a card, as it found them: each size it tried from the batch down,
    with the share of the card's memory that two steps on the heaviest of its first batches of that size took, or
    ``None`` where the card ran out. The record's ``component`` is ``"fit"``, and its ``rows``, ``accumulate`` and
    ``tried`` are these."""
    whole = f"its batch of {rows} rows at once"
    how = whole if accumulate == 1 else f"{rows} rows at once, adding up {accumulate} batches a step"
    took = ", ".join(f"{'ran out' if share is None else f'took {share:.0%}'} at {size} rows" for size, share in tried)
    said = f"fit trains {how}. Of the card's memory, two steps on the heaviest of its first batches {took}."
    context = {"component": "fit", "rows": rows, "accumulate": accumulate, "tried": tuple(tried)}
    logger.info(said, extra=context)


def settle(device: str) -> str:
    """The name of the device that ``device`` means: for ``auto`` a card, if this build and machine have one."""
    return ready([native.device(device)])[0]


def ready(names: list[str]) -> list[str]:
    """These devices, once CubeCL can compile for them. It takes CUDA's math functions from the toolkit that CUDA_PATH
    names: the wheel's own copy, unless the user named another."""
    if any(name != "cpu" for name in names) and BUNDLED.is_dir():
        os.environ.setdefault("CUDA_PATH", str(BUNDLED))
    return names


def devices(device: str, count: int | Sequence[str] | None) -> list[str]:
    """Names of the devices that share each step. The first one runs the optimizer."""
    if count is None:
        return [device]
    if isinstance(count, int) and not isinstance(count, bool):
        if count < 1:
            raise ValueError(f"devices must be positive, got {count}")
        if device == "cpu":
            return ["cpu"] * count
        kind, _, at = device.partition(":")
        first = int(at or 0)
        return [f"{kind}:{first + offset}" for offset in range(count)]
    names = list(count)
    if not names or not all(isinstance(name, str) for name in names):
        raise TypeError("devices must be a count or a list of device names, such as ['cuda:0', 'cuda:1']")
    return ready(names)
