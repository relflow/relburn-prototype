"""How a model prints, and what ``fit`` shows while it runs: with rich, in a terminal and in a notebook."""

from __future__ import annotations

import io
import time
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from rich.console import Console, ConsoleOptions, RenderResult
from rich.live import Live
from rich.text import Text
from rich.tree import Tree

__all__ = ["Progress", "epoch", "plain", "progress", "record"]

RECENT = 20.0
"""Seconds that the speed of a fit covers, so that it soon forgets what a card compiles at first."""


def record(declaration: Mapping[str, Any], untrained: bool) -> Tree:
    """A model's record as a tree: each field with its type and role, and each branch with what it holds."""

    def grow(branch: Tree, fields: list[dict[str, Any]]) -> None:
        for field in fields:
            line = Text.assemble((field["name"], "bold"), ": ")
            if field["node"] == "leaf":
                line.append(field["type"], "cyan")
                line.append(", predicted" if field["predict"] else "", "green")
                line.append("" if field.get("active", True) else ", inactive", "dim")
                branch.add(line)
            elif field["node"] == "index":
                line.append("index", "cyan")
                branch.add(line)
            else:
                limit = "any number" if field["length"] is None else f"up to {field['length']}"
                line.append(f"{limit} of", "magenta")
                grow(branch.add(line), field["fields"])

    state = ", untrained" if untrained else ""
    root = Tree(Text.assemble((declaration["name"], "bold"), f"(width={declaration['width']}{state})"))
    grow(root, declaration["fields"])
    return root


def plain(shown: Any) -> str:
    """What rich would print, as text without colour."""
    console = Console(file=io.StringIO(), color_system=None, width=10_000, legacy_windows=False)
    console.print(shown, soft_wrap=True)
    return "\n".join(line.rstrip() for line in console.file.getvalue().rstrip("\n").split("\n"))  # type: ignore[attr-defined]


def spent(seconds: float) -> str:
    """A length of time in its two largest units, such as ``2 min 5 s``."""
    seconds = round(seconds)
    for size, unit, rest in ((3600, "h", 60), (60, "min", 1)):
        if seconds >= size:
            return f"{seconds // size} {unit} {seconds % size // rest} {'min' if rest == 60 else 's'}"
    return f"{seconds} s"


def epoch(report: Mapping[str, Any], epochs: int) -> str:
    """What an epoch did, in one line."""
    validation = "" if report["validation"] is None else f", validation {report['validation']:.4g}"
    did = f"{report['rows']:,} rows in {spent(report['seconds'])}"
    return f"epoch {report['epoch'] + 1} of {epochs}: loss {report['loss']:.4g}{validation}, {did}"


class Progress:
    """One line that says how far a run of ``fit`` is.

    Its losses come with each epoch's report, so that a card is never asked for one.
    """

    def __init__(self, epochs: int, steps: int | None, device: str) -> None:
        self.epochs, self.steps, self.device = epochs, steps, device
        self.report: Mapping[str, Any] | None = None
        # The epoch at hand, steps in all, steps and rows of this run, which may have resumed another, and the steps of
        # an epoch, once one has ended.
        self.now: tuple[int, int, int, int, int | None] = (0, 0, 0, 0, None)
        # The steps done when the epoch at hand began.
        self.began = 0
        # Times, each with the steps and rows of this run by then.
        self.marks = deque([(time.monotonic(), 0, 0)])

    def step(self, told: Mapping[str, Any]) -> None:
        """Take a step into account."""
        _, _, taken, rows, each = self.now
        if not taken:
            self.began = told["step"] - 1
        self.now = (told["epoch"], told["step"], taken + 1, rows + told["rows"], each)

    def epoch(self, report: Mapping[str, Any]) -> None:
        """Take an epoch's report into account."""
        _, _, taken, rows, each = self.now
        self.now = (report["epoch"] + 1, report["steps"], taken, rows, max(report["steps"] - self.began, each or 0))
        self.began, self.report = report["steps"], report

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        epoch, step, taken, rows, each = self.now
        now = time.monotonic()
        self.marks.append((now, taken, rows))
        # The speed is that of the last while, or of the last step where one takes longer.
        while now - self.marks[1][0] > RECENT and self.marks[1][1] < taken:
            self.marks.popleft()
        since, before, read = self.marks[0]
        whole = min(filter(None, (each and each * self.epochs, self.steps)), default=None)
        said = {
            "epoch": f"epoch {min(epoch + 1, self.epochs)} of {self.epochs}",
            "step": f"step {step:,}" + (f" of {whole:,}" if whole else ""),
        }
        if taken:
            said["speed"] = f"{(rows - read) / (now - since):,.0f} rows a second"
        if self.report is not None:
            said["loss"] = f"loss {self.report['loss']:.4g}"
            if self.report["validation"] is not None:
                said["validation"] = f"validation {self.report['validation']:.4g}"
        if not taken:
            said["left"] = "starting"
        elif whole:
            said["left"] = f"{spent((now - since) / (taken - before) * max(whole - step, 0))} left"
        said["device"] = self.device
        # A narrow terminal goes without the least of it, so that the line stays one.
        for least in ("device", "speed"):
            if len("   ".join(said.values())) > options.max_width:
                said.pop(least, None)
        yield Text("   ".join(said.values()), no_wrap=True, overflow="ellipsis")


@contextmanager
def progress(line: Progress, quiet: bool) -> Iterator[None]:
    """Keep ``line`` up to date in a terminal or a notebook while the block runs. Elsewhere, and when ``quiet``,
    nothing is written."""
    console = Console(stderr=True)
    if quiet or not (console.is_terminal or console.is_jupyter):
        yield
        return
    with Live(line, console=console, refresh_per_second=4):
        yield
