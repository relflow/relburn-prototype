"""Real-time predictions over HTTP."""

from __future__ import annotations

import time
from typing import Self

from relflow import native

__all__ = ["Server"]


class Server:
    """A running server. ``Model.serve`` starts one.

    ``POST /predict`` takes a JSON object, an array of them, or an Arrow IPC stream
    (``application/vnd.apache.arrow.stream``), and answers in kind. A JSON answer holds ``predictions``
    and ``error`` for every row, and an Arrow answer adds a column called ``error``. ``GET /health``
    says whether the server is up, and ``GET /schema`` which columns go in and out. Predictions carry
    the relflow version that saved the model in the header ``X-RelFlow-Model-Version``.

    Stop it with ``stop``, by leaving its ``with`` block, or by Ctrl-C during ``wait``.
    """

    def __init__(self, held: native.Server) -> None:
        self.native = held
        self.url = f"http://{held.address}"

    def __repr__(self) -> str:
        return f"Server({self.url}{'' if self.native.running else ', stopped'})"

    def wait(self) -> None:
        """Serve until Ctrl-C, or until something else stops the server."""
        try:
            while self.native.running:
                time.sleep(0.2)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        """Finish the requests at hand, then stop."""
        self.native.stop()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
