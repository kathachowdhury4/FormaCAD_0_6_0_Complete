"""Catalogue of every stored model of this product (Repository pattern).

One read-only SQLite file holds the description, the equations and the reference inputs.
The Python code that solves a model lives in the packages next to this file.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

CATALOGUE = Path(__file__).resolve().parent / "data" / "model_catalogue.sqlite3"
DISCIPLINES = ("engineering", "field", "quantitative", "biology")
MAX_PAGE = 100


class CatalogueError(Exception):
    """The catalogue cannot be read or a record is damaged."""


class ModelNotFound(CatalogueError, LookupError):
    """No model has this identifier."""


@dataclass(frozen=True, slots=True)
class ModelRecord:
    """Immutable description of one model."""

    discipline: str
    id: str
    title: str
    family: str
    method: str
    kind: str
    equation: str
    digest: str
    payload: dict[str, Any]

    @property
    def executable(self) -> bool:
        return self.kind != "description"

    def summary(self) -> dict[str, Any]:
        keys = ("discipline", "id", "title", "family", "method", "equation", "executable")
        return {k: getattr(self, k) for k in keys}


class ModelRepository:
    """Read-only access. One connection per thread; every record is checked against its digest."""

    def __init__(self, path: Path = CATALOGUE) -> None:
        self._path = path
        self._local = threading.local()

    def _db(self) -> sqlite3.Connection:
        db = getattr(self._local, "db", None)
        if db is None:
            if not self._path.is_file():
                raise CatalogueError(f"Model catalogue is missing: {self._path.name}")
            db = sqlite3.connect(self._path.as_uri() + "?mode=ro", uri=True)
            self._local.db = db
        return db

    def _query(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        try:
            return self._db().execute(sql, args)
        except sqlite3.DatabaseError as exc:
            raise CatalogueError("Model catalogue cannot be read") from exc

    @staticmethod
    def _record(row: tuple) -> ModelRecord:
        raw = zlib.decompress(row[8])
        if hashlib.sha256(raw).hexdigest() != row[7]:
            raise CatalogueError(f"Model record {row[1]} is damaged")
        return ModelRecord(*row[:8], json.loads(raw))

    def get(self, discipline: str, model_id: str) -> ModelRecord:
        row = self._query("SELECT * FROM models WHERE discipline=? AND id=?", (discipline, model_id)).fetchone()
        if row is None:
            raise ModelNotFound(f"No {discipline} model has the identifier {model_id!r}")
        return self._record(row)

    def find(self, model_id: str) -> ModelRecord:
        for discipline in DISCIPLINES:
            try:
                return self.get(discipline, model_id)
            except ModelNotFound:
                continue
        raise ModelNotFound(f"No model has the identifier {model_id!r}")

    def iterate(self, discipline: str, kind: str | None = None) -> Iterator[ModelRecord]:
        sql = "SELECT * FROM models WHERE discipline=?" + (" AND kind=?" if kind else "") + " ORDER BY id"
        for row in self._query(sql, (discipline, kind) if kind else (discipline,)):
            yield self._record(row)

    def search(
        self, words: str = "", discipline: str = "", family: str = "", offset: int = 0, limit: int = 25
    ) -> tuple[int, list[ModelRecord]]:
        """All words must appear in the title, family, method, equation or identifier."""
        where, args = ["1=1"], []
        for column, value in (("discipline", discipline), ("family", family)):
            if value:
                where.append(f"{column}=?")
                args.append(value)
        for word in words.split()[:12]:
            pattern = "%" + word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            where.append("(id||' '||title||' '||family||' '||method||' '||equation) LIKE ? ESCAPE '\\'")
            args.append(pattern)
        clause = " WHERE " + " AND ".join(where)
        total = self._query("SELECT count(*) FROM models" + clause, tuple(args)).fetchone()[0]
        rows = self._query(
            "SELECT * FROM models" + clause + " ORDER BY discipline,id LIMIT ? OFFSET ?",
            (*args, min(limit, MAX_PAGE), offset),
        )
        return total, [self._record(r) for r in rows]

    def counts(self) -> list[dict[str, Any]]:
        rows = self._query(
            "SELECT discipline,sum(kind!='description'),sum(kind='description'),count(DISTINCT method),"
            "count(DISTINCT family) FROM models GROUP BY discipline"
        )
        keys = ("discipline", "executable", "description_only", "methods", "families")
        return [dict(zip(keys, r, strict=True)) for r in rows]


@lru_cache(maxsize=1)
def repository() -> ModelRepository:
    return ModelRepository()
