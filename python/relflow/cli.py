"""The ``relflow`` command: show, predict with, and serve a saved model. ``python -m relflow`` runs the same."""

from __future__ import annotations

import argparse
import io
import signal
import sys
from collections.abc import Sequence
from typing import Any

from relflow.model import load
from relflow.native import __version__

__all__ = ["main"]


def inspect(model: str) -> None:
    """Show a model's fields, and what training measured of them."""
    found = load(model)
    print(repr(found))
    print(found.profiled.table() if found.profiled else "untrained")


def predict(model: str, data: list[str], **settings: Any) -> None:
    """Predict the rows of files, and write the predictions to a file."""
    load(model).predict(data, **settings)


def serve(model: str, **settings: Any) -> None:
    """Answer requests over HTTP until a signal comes."""
    server = load(model).serve(**settings)
    print(f"serving {model} on {server.url}", file=sys.stderr, flush=True)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    server.wait()


def parser() -> argparse.ArgumentParser:
    """The command line. A setting left out keeps the default of the model's method."""
    root = argparse.ArgumentParser(prog="relflow", description="Show, predict with, and serve saved models.")
    root.add_argument("--version", action="version", version=f"relflow {__version__}")
    commands = root.add_subparsers(required=True, metavar="COMMAND")

    def command(run: Any) -> argparse.ArgumentParser:
        made = commands.add_parser(
            run.__name__, help=run.__doc__, description=run.__doc__, argument_default=argparse.SUPPRESS
        )
        made.set_defaults(run=run)
        made.add_argument("model", help="File that Model.save wrote.")
        return made

    command(inspect)
    made = command(predict)
    made.add_argument("data", nargs="+", help="Files to predict: paths, globs or URLs.")
    made.add_argument("--into", required=True, help="File to write, or to add to: .parquet, .arrow, .jsonl or .csv.")
    made.add_argument("--retain", nargs="+", metavar="COLUMN", help="Columns to carry along.")
    made.add_argument("--batch-size", type=int, help="Rows to predict at once (1024).")
    made.add_argument("--errors", choices=("raise", "column"), help="What to do about a value that cannot be read.")
    made.add_argument("--device", help="cpu or cuda:0. By default the card, where there is one.")
    made = command(serve)
    made.add_argument("--host", help="Address to listen on (127.0.0.1).")
    made.add_argument("--port", type=int, help="Port to listen on (8000). 0 takes any free one.")
    made.add_argument("--threads", type=int, help="Threads that run the model. One per core by default.")
    made.add_argument("--retain", nargs="+", metavar="COLUMN", help="Columns to carry along.")
    made.add_argument("--queue", type=int, help="Requests that may wait before new ones get 503 (1024).")
    made.add_argument("--strict", action="store_true", help="Refuse JSON names that are no columns.")
    return root


def main(arguments: Sequence[str] | None = None) -> int:
    """Run a command and return its exit status."""
    # Windows writes to files and pipes in a code page of old, which has no lines for tables.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    # Processors a model names are imported from where the command runs, as `python -m` does.
    sys.path.insert(0, "")
    given = vars(parser().parse_args(arguments))
    try:
        given.pop("run")(**given)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError, MemoryError) as error:
        print(f"relflow: {error}", file=sys.stderr)
        return 1
    return 0
