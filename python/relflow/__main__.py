"""The command line, as ``relflow`` runs it: ``python -m relflow serve churn.rf --port 8000``."""

from relflow.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
