"""Platform-wide logging (single configuration point).

get_logger(name)    module logger under the 'platform' hierarchy (no handlers attached at import: library-friendly)
configure(level)    configure once for applications / CLIs; level from the argument or env PLATFORM_LOG_LEVEL (default INFO);
                    PLATFORM_LOG_JSON=1 switches to one-JSON-object-per-line output for log shippers
log_duration(...)   context manager that logs how long a block took, and logs + re-raises on failure
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import time

ROOT_NAME = "platform"
_CONFIGURED = False


class _JsonFormatter(logging.Formatter):
    def format(self, record):
        d = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            d["exc"] = self.formatException(record.exc_info)
        return json.dumps(d, default=str)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name if name.startswith(ROOT_NAME) else f"{ROOT_NAME}.{name}")


def configure(level: str | int | None = None, json_lines: bool | None = None, force: bool = False) -> logging.Logger:
    global _CONFIGURED
    root = logging.getLogger(ROOT_NAME)
    if _CONFIGURED and not force:
        return root
    lvl = level or os.environ.get("PLATFORM_LOG_LEVEL", "INFO")
    root.setLevel(lvl)
    h = logging.StreamHandler()
    use_json = json_lines if json_lines is not None else os.environ.get("PLATFORM_LOG_JSON") == "1"
    h.setFormatter(
        _JsonFormatter() if use_json else logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    )
    root.handlers[:] = [h]
    root.propagate = False
    _CONFIGURED = True
    return root


@contextlib.contextmanager
def log_duration(logger: logging.Logger, what: str, level: int = logging.DEBUG):
    t = time.perf_counter()
    try:
        yield
    except Exception:
        logger.exception("%s failed after %.3f s", what, time.perf_counter() - t)
        raise
    else:
        logger.log(level, "%s took %.3f s", what, time.perf_counter() - t)
