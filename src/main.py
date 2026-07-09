"""Entry point for the BOC Monitor pipeline.

Invoked by GitHub Actions as::

    python -m src.main

or directly as a module::

    python src/main.py

Environment variable validation is delegated to ``pydantic-settings`` inside
``run_pipeline()``.  Any uncaught top-level exception (e.g. import errors or
asyncio runtime failures) is caught here and causes exit code 1.
"""

from __future__ import annotations

import asyncio
import logging
import sys

logger = logging.getLogger(__name__)


def main() -> None:
    """Synchronous entry point: runs the async pipeline and exits."""
    try:
        from src.services.monitor import run_pipeline

        exit_code = asyncio.run(run_pipeline())
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user (KeyboardInterrupt)")
        sys.exit(1)
    except Exception:  # noqa: BLE001
        logger.critical(
            "Unhandled exception at top level — pipeline aborted",
            exc_info=True,
        )
        sys.exit(1)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
