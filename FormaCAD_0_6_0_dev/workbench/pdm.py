"""Local engineering PDM with immutable revisions, dependency snapshots and audit chain.

This module coordinates CAD/CAM handoff and engineering review, not industrial
equipment authorization. A configured reviewer token is needed for release.
"""

from __future__ import annotations
import hashlib, hmac, json, os, sqlite3, time, uuid
from pathlib import Path
from .core import require, canonical, integer, ConflictError

KINDS = {"cad", "cam", "drawing", "analysis", "inspection", "tool", "machine", "material", "process", "bom", "model"}
STATES = {"draft", "review", "released", "obsolete"}


class PDM:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.db() as d:
            d.executescript("""
            CREATE TABLE IF NOT EXISTS artifacts(id TEXT,revision INTEGER,kind TEXT,payload BLOB,sha TEXT,state TEXT,PRIMARY KEY(id,revision));
            CREATE TABLE IF NOT EXISTS dependencies(id TEXT,revision INT,depends_on TEXT,depends_rev INT,depends_sha TEXT,PRIMARY KEY(id,revision,depends_on),FOREIGN KEY(id,revision) REFERENCES artifacts(id,revision),FOREIGN KEY(depends_on,depends_rev) REFERENCES artifacts(id,revision));
            CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT, event BLOB NOT NULL,prev_sha TEXT NOT NULL,event_sha TEXT NOT NULL);
            """)

    def db(self):
        d = sqlite3.connect(self.path, timeout=10)
        d.row_factory = sqlite3.Row
        d.execute("PRAGMA foreign_keys=ON")
        d.execute("PRAGMA journal_mode=WAL")
        return d

    @staticmethod
    def _record(row):
        require(row is not None, "Artifact revision not found")
        raw = row["payload"]
        require(hashlib.sha256(raw).hexdigest() == row["sha"], "Artifact integrity failure")
        return {
            "id": row["id"],
            "revision": row["revision"],
            "kind": row["kind"],
            "data": json.loads(raw),
            "sha256": row["sha"],
            "state": row["state"],
        }

    def _audit(self, d, event):
        row = d.execute("SELECT event_sha FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        prev = row[0] if row else "0" * 64
        raw = canonical({**event, "time": time.time()})
        sha = hashlib.sha256(prev.encode() + raw).hexdigest()
        d.execute("INSERT INTO events(event,prev_sha,event_sha) VALUES(?,?,?)", (raw, prev, sha))

    def _latest(self, d, artifact_id):
        return d.execute("SELECT * FROM artifacts WHERE id=? ORDER BY revision DESC LIMIT 1", (artifact_id,)).fetchone()

    def new_revision(self, kind, data, dependencies=None, artifact_id=None, expected=0):
        require(isinstance(kind, str) and kind in KINDS, "Unsupported artifact kind")
        require(isinstance(data, dict), "Artifact data must be a JSON object")
        expected = integer(expected, "expected revision", 0, 2**31 - 1)
        raw = canonical(data)
        require(len(raw) <= 8_000_000, "Artifact too large")
        aid = artifact_id or str(uuid.uuid4())
        require(isinstance(aid, str) and len(aid) <= 80, "Artifact ID")
        deps = dependencies or []
        require(isinstance(deps, list) and len(deps) <= 300, "Dependency budget")
        with self.db() as d:
            d.execute("BEGIN IMMEDIATE")
            latest = self._latest(d, aid)
            current = latest["revision"] if latest else 0
            if current != expected or (latest and latest["kind"] != kind):
                raise ConflictError("Revision changed or wrong artifact type")
            revision = current + 1
            sha = hashlib.sha256(raw).hexdigest()
            d.execute("INSERT INTO artifacts VALUES(?,?,?,?,?,?)", (aid, revision, kind, raw, sha, "draft"))
            seen = set()
            for dep in deps:
                require(
                    isinstance(dep, dict) and set(dep) == {"id", "revision", "sha256"},
                    "Dependency identity, revision and digest required",
                )
                pid = dep["id"]
                pr = integer(dep["revision"], "dependency revision", 1, 2**31 - 1)
                require(isinstance(pid, str) and len(pid) <= 80, "Dependency ID")
                require(pid != aid and pid not in seen, "Self or duplicate dependency")
                seen.add(pid)
                target = d.execute("SELECT * FROM artifacts WHERE id=? AND revision=?", (pid, pr)).fetchone()
                target = self._record(target)
                require(dep.get("sha256") == target["sha256"], "Dependency digest mismatch")
                # Reject dependency across revision lineage that would introduce a cycle.
                cycle = d.execute(
                    """WITH RECURSIVE ancestors(id,rev) AS (
                SELECT ?,? UNION SELECT x.depends_on,x.depends_rev FROM dependencies x JOIN ancestors a ON x.id=a.id AND x.revision=a.rev)
                SELECT 1 FROM ancestors WHERE id=? LIMIT 1""",
                    (pid, pr, aid),
                ).fetchone()
                require(cycle is None, "Artifact dependency cycle")
                d.execute("INSERT INTO dependencies VALUES(?,?,?,?,?)", (aid, revision, pid, pr, target["sha256"]))
            self._audit(d, {"action": "new_revision", "id": aid, "revision": revision, "sha": sha})
        return self.get(aid, revision)

    def get(self, aid, revision=None):
        with self.db() as d:
            row = (
                self._latest(d, aid)
                if revision is None
                else d.execute("SELECT * FROM artifacts WHERE id=? AND revision=?", (aid, revision)).fetchone()
            )
            r = self._record(row)
            deps = d.execute(
                "SELECT depends_on,depends_rev,depends_sha FROM dependencies WHERE id=? AND revision=?",
                (aid, r["revision"]),
            ).fetchall()
            r["dependencies"] = [{"id": a, "revision": b, "sha256": c} for a, b, c in deps]
            return r

    def list(self, kind=None):
        require(kind is None or kind in KINDS, "Unknown artifact kind")
        with self.db() as d:
            return [
                dict(r)
                for r in d.execute(
                    """SELECT a.id,a.revision,a.kind,a.sha,a.state FROM artifacts a
            JOIN (SELECT id,MAX(revision) AS r FROM artifacts GROUP BY id) latest ON a.id=latest.id AND a.revision=latest.r
            WHERE (? IS NULL OR a.kind=?) ORDER BY a.id LIMIT 1000""",
                    (kind, kind),
                )
            ]

    def impact(self, aid, revision):
        """Transitive reverse dependency graph; identify documents impacted by a revision change."""
        with self.db() as d:
            rows = d.execute(
                """WITH RECURSIVE affected(id,rev) AS (
            SELECT ?,? UNION SELECT x.id,x.revision FROM dependencies x JOIN affected a ON x.depends_on=a.id AND x.depends_rev=a.rev)
            SELECT a.id,a.revision,a.kind,a.state FROM affected f JOIN artifacts a ON a.id=f.id AND a.revision=f.rev
            WHERE NOT(a.id=? AND a.revision=?)""",
                (aid, revision, aid, revision),
            ).fetchall()
            return [dict(r) for r in rows]

    def _stale(self, d, aid, revision):
        rows = d.execute(
            """WITH RECURSIVE deps(id,rev,sha) AS (
        SELECT depends_on,depends_rev,depends_sha FROM dependencies WHERE id=? AND revision=?
        UNION SELECT x.depends_on,x.depends_rev,x.depends_sha FROM dependencies x JOIN deps p ON x.id=p.id AND x.revision=p.rev)
        SELECT p.id,p.rev,p.sha FROM deps p""",
            (aid, revision),
        ).fetchall()
        stale = []
        for r in rows:
            t = self._latest(d, r["id"])
            if t is None or t["revision"] != r["rev"] or t["sha"] != r["sha"] or t["state"] != "released":
                stale.append(
                    {
                        "id": r["id"],
                        "bound_revision": r["rev"],
                        "latest_revision": t["revision"] if t else None,
                        "state": t["state"] if t else None,
                    }
                )
        return stale

    def transition(self, aid, revision, new_state, reviewer_token=None, evidence=None):
        require(isinstance(new_state, str) and new_state in STATES, "Unknown lifecycle state")
        revision = integer(revision, "revision", 1, 2**31 - 1)
        with self.db() as d:
            d.execute("BEGIN IMMEDIATE")
            row = self._latest(d, aid)
            require(row is not None and row["revision"] == revision, "Only latest revision may transition")
            require(
                (row["state"], new_state)
                in {("draft", "review"), ("review", "draft"), ("review", "released"), ("released", "obsolete")},
                "Illegal state transition",
            )
            if new_state in ("released", "obsolete"):
                expected = os.environ.get("CADCAM_REVIEW_TOKEN")
                require(
                    bool(
                        expected
                        and isinstance(reviewer_token, str)
                        and hmac.compare_digest(expected.encode(), reviewer_token.encode())
                    ),
                    "Authorized review token required",
                )
                require(
                    isinstance(evidence, str)
                    and len(evidence) == 64
                    and all(c in "0123456789abcdef" for c in evidence),
                    "SHA-256 review evidence required",
                )
                if new_state == "released":
                    require(not self._stale(d, aid, revision), "Stale or unreleased dependency")
            d.execute("UPDATE artifacts SET state=? WHERE id=? AND revision=?", (new_state, aid, revision))
            self._audit(
                d,
                {
                    "action": "transition",
                    "id": aid,
                    "revision": revision,
                    "state": new_state,
                    "evidence_sha256": evidence,
                },
            )
        return self.get(aid, revision)

    def audit_check(self):
        prev = "0" * 64
        count = 0
        with self.db() as d:
            for row in d.execute("SELECT * FROM events ORDER BY seq"):
                require(
                    row["prev_sha"] == prev
                    and hashlib.sha256(prev.encode() + row["event"]).hexdigest() == row["event_sha"],
                    "PDM audit integrity failure",
                )
                prev = row["event_sha"]
                count += 1
        return {
            "events": count,
            "chain_sha256": prev,
            "valid": True,
            "scope": "local tamper-evident chain; external anchoring recommended",
        }
