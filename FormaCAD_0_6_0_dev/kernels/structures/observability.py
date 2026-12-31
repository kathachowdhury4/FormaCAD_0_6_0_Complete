"""Structured, bounded local logs without model payloads or design parameters.

Every event uses a fixed event name and allowlisted fields. Raw exceptions,
input data, paths, client names, URLs and model outputs are not logged.
The operator may choose a log directory through FORMA_LOG_DIR.
"""

from __future__ import annotations

import typing as _sl_typing

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, TypeVar
import uuid

LOG = logging.getLogger("forma")
_REQUEST_ID = ContextVar("forma_request_id", default=None)
_INIT_LOCK = threading.Lock()
_FIELD_NAMES = frozenset(
    {
        "operation",
        "route",
        "method",
        "status",
        "duration_ms",
        "exception_type",
        "job_id",
        "revision",
        "state",
        "reason",
        "attempt",
        "runtime",
    }
)
_TOKEN = re.compile(r"[A-Za-z0-9_./{}:\-]{1,160}\Z")
T = TypeVar("T")


def safe_fields(fields: dict[str, Any]) -> dict[str, str | int | float | bool | None]:
    """Keep bounded scalar metadata only; drop arbitrary strings and objects."""
    result = {}
    for key, value in fields.items():
        if key not in _FIELD_NAMES:
            continue
        if type(value) in (int, bool) or value is None:
            result[key] = value
        elif isinstance(value, float) and 0 <= value <= 1e12:
            result[key] = round(value, 3)
        elif isinstance(value, str) and _TOKEN.fullmatch(value):
            result[key] = value
    return result


class JsonEventFormatter(logging.Formatter):
    """Encode event metadata as one JSON record per line."""

    def format(self, record: logging.LogRecord) -> str:
        # Do not serialize record.msg, args or traceback for legacy log calls:
        # they could contain project identifiers or confidential solver values.
        event_name = getattr(record, "event_name", "legacy_log")
        return json.dumps(
            {
                "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
                "severity": record.levelname,
                "event": event_name,
                "request_id": getattr(record, "request_id", None),
                "process": record.process,
                **safe_fields(getattr(record, "event_fields", {})),
            },
            allow_nan=False,
            separators=(",", ":"),
        )


class PrivateRotatingHandler(RotatingFileHandler):
    """Create every rotated file with private permissions on supported OSes."""

    def _open(self) -> "_sl_typing.Any":
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self.baseFilename, flags, 0o600)
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        return os.fdopen(fd, "a", encoding="utf-8")


def configure_logging(directory: Path | None = None) -> Path | None:
    """Configure per-process rotation (4 MiB × 3 backups), with stderr fallback."""
    with _INIT_LOCK:
        for handler in LOG.handlers:
            if getattr(handler, "_forma_managed", False):
                path = getattr(handler, "baseFilename", None)
                return Path(path) if path else None
        destination = Path(directory or os.environ.get("FORMA_LOG_DIR", Path.home() / ".forma" / "logs"))
        try:
            destination.mkdir(parents=True, exist_ok=True, mode=0o700)
            path = destination / f"forma-{os.getpid()}.jsonl"
            # Create with private permission. Never follow an existing symlink.
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(path, flags, 0o600)
            os.close(fd)
            if path.is_symlink():
                raise OSError("Log path must not be a symlink")
            handler = PrivateRotatingHandler(path, maxBytes=4 * 1024 * 1024, backupCount=3, encoding="utf-8")
        except OSError:
            handler = logging.StreamHandler()
            path = None
        handler.setFormatter(JsonEventFormatter())
        handler._forma_managed = True
        LOG.addHandler(handler)
        LOG.setLevel(logging.INFO)
        # A parent logger must not duplicate or reformat sensitive legacy messages.
        LOG.propagate = False
        event(
            "logging_ready" if path else "logging_file_unavailable",
            level=logging.INFO if path else logging.WARNING,
        )
        return path


def event(name: str, *, level: int = logging.INFO, **fields: Any) -> None:
    """Record an allowlisted structured event; callers never send raw input."""
    LOG.log(
        level,
        name,
        extra={
            "event_name": name if _TOKEN.fullmatch(name) else "invalid_event_name",
            "request_id": _REQUEST_ID.get(),
            "event_fields": safe_fields(fields),
        },
    )


@contextmanager
def request_context(request_id: str | None = None) -> Iterator[str]:
    """Correlate request, solver and persistence events across worker threads."""
    identifier = request_id or uuid.uuid4().hex
    token = _REQUEST_ID.set(identifier)
    try:
        yield identifier
    finally:
        _REQUEST_ID.reset(token)


@contextmanager
def timed_operation(operation: str) -> Iterator[None]:
    """Observe duration and errors, preserving original exception semantics."""
    start = time.monotonic()
    event("operation_started", operation=operation)
    try:
        yield
    except Exception as exc:  # noqa: BLE001 -- observation boundary; always reraises.
        event(
            "operation_failed",
            level=logging.WARNING,
            operation=operation,
            exception_type=type(exc).__name__,
            duration_ms=(time.monotonic() - start) * 1000,
        )
        raise
    else:
        event("operation_completed", operation=operation, duration_ms=(time.monotonic() - start) * 1000)


def observed(operation: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorate direct numerical entry points without changing their signature."""

    def decorate(function: Callable[..., T]) -> Callable[..., T]:
        @wraps(function)
        def wrapped(*args: Any, **kwargs: Any) -> T:
            with timed_operation(operation):
                return function(*args, **kwargs)

        return wrapped

    return decorate
