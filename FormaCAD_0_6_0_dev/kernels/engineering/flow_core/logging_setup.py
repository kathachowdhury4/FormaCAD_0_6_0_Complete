"""Single logging configuration (structured, timestamped) shared by all entry points."""

from __future__ import annotations

import logging
import os

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_configured = False


def configure(level: str | int | None = None) -> None:
    """Configure the root logger once; level from argument or CFD_LOG_LEVEL (default INFO)."""
    global _configured
    if _configured:
        return
    lvl = level if level is not None else os.environ.get("CFD_LOG_LEVEL", "INFO")
    logging.basicConfig(level=lvl, format=_FORMAT)
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a module logger; configuration is applied lazily on first use."""
    configure()
    return logging.getLogger(name)
