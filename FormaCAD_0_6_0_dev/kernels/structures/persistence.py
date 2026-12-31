"""Transaction and connection ownership for local SQLite repositories."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from kernels.structures.platform_runtime import InfrastructureError


@contextmanager
def transaction(path: Path, *, foreign_keys: bool = False) -> Iterator[sqlite3.Connection]:
    """Commit on success, rollback on error, and always close the connection."""
    try:
        connection = sqlite3.connect(path, timeout=10)
    except sqlite3.Error as exc:
        raise InfrastructureError("Local database unavailable") from exc
    try:
        with connection:
            if foreign_keys:
                connection.execute("PRAGMA foreign_keys=ON")
            yield connection
    except sqlite3.OperationalError as exc:
        raise InfrastructureError("Local database operation unavailable") from exc
    finally:
        connection.close()
