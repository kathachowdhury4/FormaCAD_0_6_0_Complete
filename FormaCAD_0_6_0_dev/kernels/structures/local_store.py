"""Local single-user SQLite revision journal. No remote authentication claim."""

import typing as _sl_typing

import os
import json
from pathlib import Path
from datetime import datetime, timezone
from kernels.structures.schema import require, ident, index_hash, integer, RevisionConflict
from kernels.structures.advanced_frame import extended_model
from kernels.structures.persistence import transaction
from kernels.structures.observability import event
from contextlib import contextmanager


class ProjectJournal:
    def __init__(self, path: "_sl_typing.Any" = None) -> "None":
        self.path = Path(
            path or os.environ.get("FORMA_PROJECT_DB", str(Path.home() / ".forma/project-journal.sqlite3"))
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> "_sl_typing.Iterator[_sl_typing.Any]":
        with transaction(self.path, foreign_keys=True) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS revision(project TEXT, revision INTEGER, created TEXT, sha TEXT, payload TEXT, notes TEXT, PRIMARY KEY(project,revision))"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS event(event_id INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT, revision INTEGER, created TEXT, action TEXT, sha TEXT)"
            )
            yield db

    def save(
        self, project: "str", model: "_sl_typing.Any", expected_revision: "int" = 0, notes: "str" = ""
    ) -> "dict[_sl_typing.Any, _sl_typing.Any]":
        ident(project, "project")
        expected_revision = integer(expected_revision, "expected revision", 0, 10**9)
        require(isinstance(notes, str) and len(notes) <= 20000, "Notes length")
        m = extended_model(model)
        sha = index_hash(m)
        raw = json.dumps(m, allow_nan=False, separators=(",", ":"))
        require(len(raw) <= 40_000_000, "Project payload limit")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            latest = db.execute(
                "SELECT COALESCE(MAX(revision),0) FROM revision WHERE project=?", (project,)
            ).fetchone()[0]
            if latest != expected_revision:
                raise RevisionConflict("Revision conflict; reload the latest revision")
            rev = latest + 1
            ts = datetime.now(timezone.utc).isoformat()
            db.execute("INSERT INTO revision VALUES(?,?,?,?,?,?)", (project, rev, ts, sha, raw, notes))
            db.execute(
                "INSERT INTO event(project,revision,created,action,sha) VALUES(?,?,?,?,?)",
                (project, rev, ts, "save", sha),
            )
        event("project_revision_saved", revision=rev)
        return {"project": project, "revision": rev, "sha256": sha, "created": ts}

    def list(self) -> "list[_sl_typing.Any]":
        with self.connect() as db:
            r = db.execute("SELECT project,MAX(revision) FROM revision GROUP BY project ORDER BY project").fetchall()
        return [{"project": a, "latest_revision": b} for a, b in r]

    def history(self, project: "str") -> "list[_sl_typing.Any]":
        ident(project, "project")
        with self.connect() as db:
            r = db.execute(
                "SELECT revision,created,sha,notes FROM revision WHERE project=? ORDER BY revision DESC",
                (project,),
            ).fetchall()
        return [{"revision": a, "created": b, "sha256": c, "notes": d} for a, b, c, d in r]

    def load(self, project: "str", revision: "int" = None) -> "dict[_sl_typing.Any, _sl_typing.Any]":
        ident(project, "project")
        with self.connect() as db:
            if revision is None:
                r = db.execute(
                    "SELECT revision,created,sha,payload,notes FROM revision WHERE project=? ORDER BY revision DESC LIMIT 1",
                    (project,),
                ).fetchone()
            else:
                r = db.execute(
                    "SELECT revision,created,sha,payload,notes FROM revision WHERE project=? AND revision=?",
                    (project, integer(revision, "revision", 1, 10**9)),
                ).fetchone()
        require(r is not None, "Revision not found")
        m = json.loads(r[3])
        require(index_hash(m) == r[2], "Stored model digest mismatch")
        return {
            "project": project,
            "revision": r[0],
            "created": r[1],
            "sha256": r[2],
            "model": m,
            "notes": r[4],
        }

    def restore_revision(
        self,
        project: "_sl_typing.Any",
        target_revision: "_sl_typing.Any",
        expected_revision: "_sl_typing.Any",
    ) -> "_sl_typing.Any":
        """Restore as a new immutable revision. Never rewrite later history."""
        record = self.load(project, target_revision)
        return self.save(project, record["model"], expected_revision, "Restored revision " + str(record["revision"]))

    def export_project(self, project: "str") -> "dict[_sl_typing.Any, _sl_typing.Any]":
        ident(project, "project")
        history = self.history(project)
        require(history, "Unknown project")
        require(len(history) <= 100, "Portable backup revision count limit")
        revisions = [self.load(project, r["revision"]) for r in reversed(history)]
        payload = {
            "format": "forma-project-backup-v1",
            "source_project": project,
            "revisions": revisions,
        }
        encoded = json.dumps(payload, allow_nan=False, separators=(",", ":"))
        require(len(encoded) <= 1_800_000, "Backup too large for portable export")
        return {"backup": payload, "sha256": index_hash(payload)}

    def import_project(
        self, project: "str", backup: "_sl_typing.Any", sha256: "_sl_typing.Any"
    ) -> "dict[_sl_typing.Any, _sl_typing.Any]":
        ident(project, "new project")
        require(
            isinstance(backup, dict) and backup.get("format") == "forma-project-backup-v1",
            "Unknown backup format",
        )
        require(
            isinstance(sha256, str) and len(sha256) == 64 and index_hash(backup) == sha256,
            "Backup digest mismatch",
        )
        rows = backup.get("revisions")
        require(isinstance(rows, list) and 1 <= len(rows) <= 100, "Backup revision count")
        parsed = []
        for i, r in enumerate(rows, 1):
            require(r.get("revision") == i, "Backup revision order mismatch")
            m = extended_model(r["model"])
            sha = index_hash(m)
            require(sha == r["sha256"], "Stored model digest mismatch")
            notes = r.get("notes", "")
            require(isinstance(notes, str) and len(notes) <= 20000, "Invalid notes")
            raw = json.dumps(m, allow_nan=False, separators=(",", ":"))
            require(len(raw) <= 40_000_000, "Revision too large")
            parsed.append((i, sha, raw, notes))
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            require(
                db.execute("SELECT COUNT(*) FROM revision WHERE project=?", (project,)).fetchone()[0] == 0,
                "Destination project already exists",
            )
            ts = datetime.now(timezone.utc).isoformat()
            for i, sha, raw, notes in parsed:
                db.execute("INSERT INTO revision VALUES(?,?,?,?,?,?)", (project, i, ts, sha, raw, notes))
                db.execute(
                    "INSERT INTO event(project,revision,created,action,sha) VALUES(?,?,?,?,?)",
                    (project, i, ts, "import", sha),
                )
        return {
            "project": project,
            "revision": len(parsed),
            "source_backup_sha256": sha256,
            "scope": "New project only, verified immutable revisions; original event timestamps are not restored.",
        }

    def _issue_schema(self, db: "_sl_typing.Any") -> "None":
        db.execute(
            "CREATE TABLE IF NOT EXISTS issue(issue_id INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT, revision INTEGER, title TEXT, body TEXT, state TEXT, priority TEXT, updated TEXT, FOREIGN KEY(project,revision) REFERENCES revision(project,revision))"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS issue_event(event_id INTEGER PRIMARY KEY AUTOINCREMENT,issue_id INTEGER,old_state TEXT,new_state TEXT,updated TEXT, FOREIGN KEY(issue_id) REFERENCES issue(issue_id))"
        )

    def create_issue(
        self,
        project: "str",
        revision: "int",
        title: "_sl_typing.Any",
        body: "_sl_typing.Any",
        priority: "str" = "normal",
    ) -> "dict[_sl_typing.Any, _sl_typing.Any]":
        ident(project, "project")
        revision = integer(revision, "revision", 1, 10**9)
        require(
            isinstance(title, str) and 1 <= len(title) <= 160 and isinstance(body, str) and len(body) <= 20000,
            "Invalid issue text",
        )
        require(priority in ("low", "normal", "high", "critical"), "Invalid priority")
        with self.connect() as db:
            self._issue_schema(db)
            require(
                db.execute("SELECT 1 FROM revision WHERE project=? AND revision=?", (project, revision)).fetchone()
                is not None,
                "Unknown project revision",
            )
            ts = datetime.now(timezone.utc).isoformat()
            c = db.execute(
                "INSERT INTO issue(project,revision,title,body,state,priority,updated) VALUES(?,?,?,?,?,?,?)",
                (project, revision, title, body, "open", priority, ts),
            )
            i = c.lastrowid
            db.execute(
                "INSERT INTO issue_event(issue_id,old_state,new_state,updated) VALUES(?,?,?,?)",
                (i, None, "open", ts),
            )
        return {"issue_id": i, "state": "open", "revision": revision}

    def list_issues(self, project: "str") -> "list[_sl_typing.Any]":
        ident(project, "project")
        with self.connect() as db:
            self._issue_schema(db)
            rows = db.execute(
                "SELECT issue_id,revision,title,body,state,priority,updated FROM issue WHERE project=? ORDER BY issue_id DESC",
                (project,),
            ).fetchall()
        return [
            dict(zip(("issue_id", "revision", "title", "body", "state", "priority", "updated"), r, strict=False))
            for r in rows
        ]

    def transition_issue(
        self, project: "str", issue_id: "int", expected_state: "_sl_typing.Any", new_state: "_sl_typing.Any"
    ) -> "dict[_sl_typing.Any, _sl_typing.Any]":
        ident(project, "project")
        i = integer(issue_id, "issue ID", 1, 10**9)
        allowed = {"open": {"in_review", "closed"}, "in_review": {"open", "closed"}, "closed": {"open"}}
        require(expected_state in allowed and new_state in allowed[expected_state], "Invalid issue transition")
        with self.connect() as db:
            self._issue_schema(db)
            db.execute("BEGIN IMMEDIATE")
            r = db.execute("SELECT state FROM issue WHERE project=? AND issue_id=?", (project, i)).fetchone()
            if r is None or r[0] != expected_state:
                raise RevisionConflict("Issue revision conflict; reload the latest state")
            ts = datetime.now(timezone.utc).isoformat()
            db.execute(
                "UPDATE issue SET state=?,updated=? WHERE project=? AND issue_id=?",
                (new_state, ts, project, i),
            )
            db.execute(
                "INSERT INTO issue_event(issue_id,old_state,new_state,updated) VALUES(?,?,?,?)",
                (i, expected_state, new_state, ts),
            )
        return {"issue_id": i, "state": new_state}
