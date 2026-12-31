"""Shared validation, audit and immutable project storage."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import hashlib
import json
import logging
import math
import sqlite3
import time
import uuid

log = logging.getLogger("workbench")


class InputError(ValueError):
    """A rejected user input or unsatisfied engineering precondition."""


class ConflictError(InputError):
    """Optimistic concurrency or revision conflict."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise InputError(message)


def number(value: Any, label: str, lo: float = -1e7, hi: float = 1e7) -> float:
    require(
        type(value) in (int, float) and math.isfinite(value) and lo <= value <= hi,
        f"Invalid {label}: expected {lo}..{hi}",
    )
    return float(value)


def integer(value: Any, label: str, lo: int, hi: int) -> int:
    require(type(value) is int and lo <= value <= hi, f"Invalid {label}: expected integer {lo}..{hi}")
    return value


def vector(value: Any, n: int, label: str, lo=-1e7, hi=1e7) -> tuple:
    require(isinstance(value, (list, tuple)) and len(value) == n, f"{label}: expected {n} entries")
    return tuple(number(v, label, lo, hi) for v in value)


def canonical(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise InputError("Invalid JSON data") from exc


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def clean(value: Any) -> Any:
    import numpy as np

    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if type(value) is complex:
        return {"real": value.real, "imag": value.imag}
    if type(value) is float:
        require(math.isfinite(value), "Nonfinite solver result")
    if value is None or type(value) in (str, bool, int, float):
        return value
    raise InputError(f"Unsupported solver result {type(value).__name__}")


@dataclass(frozen=True)
class Revision:
    id: str
    revision: int
    kind: str
    sha256: str
    data: dict


class Store:
    """SQLite append-only revision and audit ledger; no untrusted file paths."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS revisions(id TEXT NOT NULL, rev INTEGER NOT NULL, kind TEXT NOT NULL, sha TEXT NOT NULL, data BLOB NOT NULL, created REAL NOT NULL, PRIMARY KEY(id,rev));
            CREATE TABLE IF NOT EXISTS audit(event TEXT NOT NULL, id TEXT NOT NULL, rev INTEGER NOT NULL, sha TEXT NOT NULL, created REAL NOT NULL);
            """)

    def _db(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA journal_mode=WAL")
        return db

    def save(self, kind: str, data: dict, project_id: str | None = None, expected: int = 0) -> Revision:
        require(kind in ("cad", "cam"), "Unknown product kind")
        raw = canonical(data)
        require(len(raw) <= 8_000_000, "Project exceeds 8 MB")
        pid = project_id or str(uuid.uuid4())
        try:
            uuid.UUID(pid)
        except (ValueError, TypeError, AttributeError) as exc:
            raise InputError("Invalid project ID") from exc
        sha = hashlib.sha256(raw).hexdigest()
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            last = db.execute("SELECT rev,kind FROM revisions WHERE id=? ORDER BY rev DESC LIMIT 1", (pid,)).fetchone()
            current = last[0] if last else 0
            if current != expected or (last and last[1] != kind):
                raise ConflictError("Stale revision or different product")
            rev = current + 1
            db.execute("INSERT INTO revisions VALUES(?,?,?,?,?,?)", (pid, rev, kind, sha, raw, time.time()))
            db.execute("INSERT INTO audit VALUES(?,?,?,?,?)", ("save", pid, rev, sha, time.time()))
        log.info("revision saved kind=%s project=%s rev=%s sha=%s", kind, pid, rev, sha)
        return Revision(pid, rev, kind, sha, data)

    def load(self, kind: str, project_id: str, revision: int | None = None) -> Revision:
        with self._db() as db:
            row = db.execute(
                "SELECT id,rev,kind,sha,data FROM revisions WHERE id=? AND kind=? AND (? IS NULL OR rev=?) ORDER BY rev DESC LIMIT 1",
                (project_id, kind, revision, revision),
            ).fetchone()
        require(row is not None, "Revision not found")
        require(hashlib.sha256(row[4]).hexdigest() == row[3], "Revision integrity failure")
        return Revision(*row[:4], json.loads(row[4]))

    def list(self, kind: str) -> list[dict]:
        with self._db() as db:
            rows = db.execute(
                "SELECT id,MAX(rev),kind FROM revisions WHERE kind=? GROUP BY id ORDER BY MAX(created) DESC LIMIT 1000",
                (kind,),
            ).fetchall()
        return [{"id": r[0], "revision": r[1], "kind": r[2]} for r in rows]
