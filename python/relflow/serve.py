"""Real-time predictions over HTTP."""

from __future__ import annotations

import logging
import time
from typing import Self

from relflow import native

__all__ = ["Server"]

logger = logging.getLogger("relflow")


def report(error: BaseException) -> None:
    """Log what failed while a request was answered and is no fault of it, such as an exception in a postprocessor. The
    client only hears that the server failed."""
    logger.error("a request failed in the server", exc_info=error, extra={"component": "serve"})


class Server:
    """A running server. ``Model.serve`` starts one.

    ``POST /predict`` takes a JSON object, an array of them, or an Arrow IPC stream
    (``application/vnd.apache.arrow.stream``), and answers in kind. A JSON answer holds ``predictions``
    and ``error`` for every row, and an Arrow answer adds a column called ``error``. ``GET /health``
    says whether the server is up, and ``GET /schema`` which columns go in and out. Predictions carry
    the relflow version that saved the model in the header ``X-RelFlow-Model-Version``.

    A request whose rows cannot be read gets status 422 and the reason, also where a preprocessor raises it. What fails
    after that, in the model or in a postprocessor, is status 500 to the client, and an error with its traceback in the
    ``relflow`` logger.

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
