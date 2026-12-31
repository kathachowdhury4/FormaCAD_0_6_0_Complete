"""Multi-user design data: tenants, roles, branches, three-way merge, approvals, backup, PLM packages.

Stored in SQLite with one transaction per action. Every denied or accepted
action enters a hash-chained access log. Passwords are kept as scrypt hashes.
"""

from __future__ import annotations
import base64, hashlib, hmac, io, json, secrets, sqlite3, time, zipfile
from pathlib import Path
from .core import require, canonical, digest, integer, InputError, ConflictError

ROLES = {
    "viewer": {"read"},
    "designer": {"read", "write", "branch"},
    "manufacturing": {"read", "write"},
    "reviewer": {"read", "approve"},
    "admin": {"read", "write", "branch", "approve", "manage"},
    "operator": {"read"},
    "inspector": {"read"},
    "quality": {"read", "approve"},
}


class AccessDenied(InputError):
    """Known user without the needed right."""


def _hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)


def _ident(v, label):
    require(isinstance(v, str) and 1 <= len(v) <= 64 and all(c.isalnum() or c in "-_.@" for c in v), f"Invalid {label}")
    return v


def merge(base, ours, theirs, path=""):
    """Three-way merge of JSON documents. Feature lists are matched by their id."""
    if ours == theirs or theirs == base:
        return ours, []
    if ours == base:
        return theirs, []
    if isinstance(ours, dict) and isinstance(theirs, dict) and isinstance(base, dict):
        out = {}
        bad = []
        gone = object()
        for k in list(ours) + [k for k in theirs if k not in ours]:
            a, b, c = base.get(k, gone), ours.get(k, gone), theirs.get(k, gone)
            if b is gone or c is gone:
                other = c if b is gone else b
                if a is gone:
                    out[k] = other
                elif other != a:
                    bad.append({"path": f"{path}/{k}", "reason": "deleted in one version, changed in the other"})
                    out[k] = other
                continue
            v, e = merge(None if a is gone else a, b, c, f"{path}/{k}")
            out[k] = v
            bad += e
        return out, bad
    keyed = lambda v: (
        isinstance(v, list)
        and v
        and all(isinstance(q, dict) and isinstance(q.get("id"), str) for q in v)
        and len({q["id"] for q in v}) == len(v)
    )
    if keyed(ours) and keyed(theirs) and (keyed(base) or base in (None, [])):
        A = {q["id"]: q for q in base or []}
        B = {q["id"]: q for q in ours}
        C = {q["id"]: q for q in theirs}
        m, bad = merge(A, B, C, path)
        common = [k for k in A if k in B and k in C]
        order_b = [k for k in B if k in common]
        order_c = [k for k in C if k in common]
        order_a = common
        if order_b != order_a and order_c != order_a and order_b != order_c:
            bad.append({"path": path, "reason": "both versions changed the order"})
        lead = B if order_c == order_a else C
        tail = C if lead is B else B
        ids = [k for k in lead if k in m]
        for k in tail:
            if k in m and k not in ids:
                prev = [q for q in list(tail)[: list(tail).index(k)] if q in ids]
                ids.insert(ids.index(prev[-1]) + 1 if prev else 0, k)
        return [m[k] for k in ids], bad
    return ours, [
        {
            "path": path or "/",
            "reason": "changed differently in both versions",
            "base": base,
            "ours": ours,
            "theirs": theirs,
        }
    ]


def merge_documents(base, ours, theirs):
    v, bad = merge(base, ours, theirs)
    checked = False
    if not bad and isinstance(v, dict) and "features" in v:
        from .cad import build

        build(v["features"], v.get("parameters"))
        checked = True
    return {
        "merged": v if not bad else None,
        "conflicts": bad,
        "clean": not bad,
        "regeneration_checked": checked,
        "base_sha256": digest(base),
        "ours_sha256": digest(ours),
        "theirs_sha256": digest(theirs),
    }


class Collaboration:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as d:
            d.executescript("""
CREATE TABLE IF NOT EXISTS users(name TEXT PRIMARY KEY,salt BLOB NOT NULL,hash BLOB NOT NULL,active INT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(token_sha TEXT PRIMARY KEY,name TEXT NOT NULL,expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS members(tenant TEXT,project TEXT,name TEXT,role TEXT NOT NULL,PRIMARY KEY(tenant,project,name));
CREATE TABLE IF NOT EXISTS commits(tenant TEXT,project TEXT,item TEXT,id TEXT,parent TEXT,parent2 TEXT,author TEXT,created REAL,kind TEXT,deps BLOB,data BLOB,sha TEXT,PRIMARY KEY(tenant,project,id));
CREATE TABLE IF NOT EXISTS branches(tenant TEXT,project TEXT,item TEXT,branch TEXT,head TEXT NOT NULL,PRIMARY KEY(tenant,project,item,branch));
CREATE TABLE IF NOT EXISTS approvals(tenant TEXT,project TEXT,id TEXT,name TEXT,decision TEXT,evidence TEXT,created REAL,PRIMARY KEY(tenant,project,id,name));
CREATE TABLE IF NOT EXISTS releases(tenant TEXT,project TEXT,item TEXT,number INT,id TEXT,created REAL,PRIMARY KEY(tenant,project,item,number));
CREATE TABLE IF NOT EXISTS access(seq INTEGER PRIMARY KEY AUTOINCREMENT,event BLOB,prev TEXT,sha TEXT);""")

    def _db(self):
        d = sqlite3.connect(self.path, timeout=10)
        d.row_factory = sqlite3.Row
        d.execute("PRAGMA journal_mode=WAL")
        return d

    def _log(self, d, **e):
        r = d.execute("SELECT sha FROM access ORDER BY seq DESC LIMIT 1").fetchone()
        prev = r[0] if r else "0" * 64
        raw = canonical({**e, "time": time.time()})
        d.execute(
            "INSERT INTO access(event,prev,sha) VALUES(?,?,?)",
            (raw, prev, hashlib.sha256(prev.encode() + raw).hexdigest()),
        )

    # -- identity
    def bootstrap(self, name, password):
        with self._db() as d:
            d.execute("BEGIN IMMEDIATE")
            require(d.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0, "First administrator already exists")
            self._add_user(d, name, password)
            d.execute("INSERT INTO members VALUES('*','*',?,'admin')", (name,))
            self._log(d, user=name, action="bootstrap", ok=True)
        return {"user": name, "role": "admin"}

    def _add_user(self, d, name, password):
        _ident(name, "user name")
        require(isinstance(password, str) and 10 <= len(password) <= 200, "Password needs 10 to 200 characters")
        salt = secrets.token_bytes(16)
        try:
            d.execute("INSERT INTO users VALUES(?,?,?,1)", (name, salt, _hash(password, salt)))
        except sqlite3.IntegrityError as exc:
            raise ConflictError("User exists") from exc

    def login(self, name, password, hours=8):
        with self._db() as d:
            u = d.execute("SELECT * FROM users WHERE name=?", (name,)).fetchone()
            ok = bool(
                isinstance(password, str)
                and hmac.compare_digest(_hash(password, u["salt"] if u else b"0" * 16), u["hash"] if u else b"0" * 64)
                and u
                and u["active"]
            )
            self._log(d, user=str(name)[:64], action="login", ok=ok)
            token = secrets.token_urlsafe(32) if ok else None
            if ok:
                d.execute(
                    "INSERT INTO sessions VALUES(?,?,?)",
                    (hashlib.sha256(token.encode()).hexdigest(), name, time.time() + 3600 * min(max(hours, 0), 24)),
                )
        require(ok, "Login failed")
        return {"token": token, "user": name}

    def _user(self, d, token):
        r = d.execute(
            "SELECT name,expires FROM sessions WHERE token_sha=?", (hashlib.sha256(str(token).encode()).hexdigest(),)
        ).fetchone()
        require(r is not None and r["expires"] > time.time(), "Login required")
        require(
            d.execute("SELECT active FROM users WHERE name=?", (r["name"],)).fetchone()["active"] == 1, "User is locked"
        )
        return r["name"]

    def _allow(self, token, right, tenant, project, action):
        """Separate transaction, so that a denial stays in the log although the action is refused."""
        with self._db() as d:
            u = self._user(d, token)
            rows = d.execute(
                "SELECT role FROM members WHERE name=? AND ((tenant=? AND project=?) OR (tenant=? AND project='*') OR tenant='*')",
                (u, tenant, project, tenant),
            ).fetchall()
            ok = any(right in ROLES[r["role"]] for r in rows)
            self._log(d, user=u, action=action, tenant=tenant, project=project, ok=ok)
        if not ok:
            raise AccessDenied("Access denied")
        return u

    def member(self, token, tenant, project):
        """name and roles of the logged-in user in one project"""
        self._allow(token, "read", tenant, project, "identify")
        with self._db() as d:
            u = self._user(d, token)
            return {
                "user": u,
                "roles": sorted(
                    {
                        r["role"]
                        for r in d.execute(
                            "SELECT role FROM members WHERE name=? AND ((tenant=? AND project=?) OR (tenant=? AND project='*') OR tenant='*')",
                            (u, tenant, project, tenant),
                        )
                    }
                ),
            }

    def logout(self, token):
        with self._db() as d:
            d.execute("DELETE FROM sessions WHERE token_sha=?", (hashlib.sha256(str(token).encode()).hexdigest(),))
        return {"logged_out": True}

    def add_user(self, token, name, password):
        self._allow(token, "manage", "*", "*", "add_user")
        with self._db() as d:
            self._add_user(d, name, password)
        return {"user": name}

    def lock_user(self, token, name):
        u = self._allow(token, "manage", "*", "*", "lock_user")
        require(u != name, "An administrator cannot lock the own account")
        with self._db() as d:
            d.execute("UPDATE users SET active=0 WHERE name=?", (name,))
            d.execute("DELETE FROM sessions WHERE name=?", (name,))
        return {"locked": name}

    def set_role(self, token, tenant, project, name, role):
        _ident(tenant, "tenant")
        _ident(project, "project")
        self._allow(token, "manage", tenant, project, "set_role")
        require(role in ROLES or role is None, "Unknown role")
        with self._db() as d:
            require(d.execute("SELECT 1 FROM users WHERE name=?", (name,)).fetchone() is not None, "Unknown user")
            d.execute("DELETE FROM members WHERE tenant=? AND project=? AND name=?", (tenant, project, name))
            if role:
                d.execute("INSERT INTO members VALUES(?,?,?,?)", (tenant, project, name, role))
        return {"user": name, "role": role, "tenant": tenant, "project": project}

    # -- versions
    def _commit(self, d, t, p, item, branch, expected, data, author, kind, deps, second=None):
        h = d.execute(
            "SELECT head FROM branches WHERE tenant=? AND project=? AND item=? AND branch=?", (t, p, item, branch)
        ).fetchone()
        head = h["head"] if h else None
        if head != expected:
            raise ConflictError("Branch has a newer version; load or merge it first")
        raw = canonical(data)
        require(len(raw) <= 20_000_000, "Version exceeds 20 MB")
        rows = []
        for q in deps:
            x = d.execute("SELECT id,sha,item FROM commits WHERE tenant=? AND project=? AND id=?", (t, p, q)).fetchone()
            require(x is not None, "Unknown dependency version")
            require(x["item"] != item, "An item cannot depend on itself")
            rows.append({"id": x["id"], "sha256": x["sha"], "item": x["item"]})
        seen = set()
        todo = [q["id"] for q in rows]
        while todo:
            q = todo.pop()
            if q in seen:
                continue
            seen.add(q)
            x = d.execute("SELECT item,deps FROM commits WHERE tenant=? AND project=? AND id=?", (t, p, q)).fetchone()
            require(x["item"] != item, "Dependency cycle")
            todo += [z["id"] for z in json.loads(x["deps"])]
        cid = digest(
            {
                "t": t,
                "p": p,
                "item": item,
                "parent": head,
                "second": second,
                "data": hashlib.sha256(raw).hexdigest(),
                "deps": rows,
                "author": author,
                "n": secrets.token_hex(8),
            }
        )[:40]
        d.execute(
            "INSERT INTO commits VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                t,
                p,
                item,
                cid,
                head,
                second,
                author,
                time.time(),
                kind,
                canonical(rows),
                raw,
                hashlib.sha256(raw).hexdigest(),
            ),
        )
        d.execute(
            "INSERT INTO branches VALUES(?,?,?,?,?) ON CONFLICT(tenant,project,item,branch) DO UPDATE SET head=excluded.head",
            (t, p, item, branch, cid),
        )
        return cid

    def save(self, token, tenant, project, item, data, branch="main", expected=None, kind="cad", dependencies=()):
        _ident(item, "item")
        _ident(branch, "branch")
        require(kind in ("cad", "cam", "bom", "drawing", "tool", "analysis"), "Item kind")
        require(isinstance(data, dict), "Data must be an object")
        u = self._allow(token, "write", tenant, project, "save")
        with self._db() as d:
            d.execute("BEGIN IMMEDIATE")
            cid = self._commit(d, tenant, project, item, branch, expected, data, u, kind, list(dependencies))
        return {"id": cid, "branch": branch}

    def _get(self, d, t, p, cid):
        r = d.execute("SELECT * FROM commits WHERE tenant=? AND project=? AND id=?", (t, p, cid)).fetchone()
        require(r is not None, "Version not found")
        require(
            isinstance(r["data"], bytes) and hashlib.sha256(r["data"]).hexdigest() == r["sha"],
            "Stored version is damaged",
        )
        return r

    def load(self, token, tenant, project, item, branch="main", version=None):
        self._allow(token, "read", tenant, project, "load")
        with self._db() as d:
            h = d.execute(
                "SELECT head FROM branches WHERE tenant=? AND project=? AND item=? AND branch=?",
                (tenant, project, item, branch),
            ).fetchone()
            require(version or h, "Branch not found")
            r = self._get(d, tenant, project, version or h["head"])
            return {
                "id": r["id"],
                "parent": r["parent"],
                "author": r["author"],
                "data": json.loads(r["data"]),
                "sha256": r["sha"],
                "dependencies": json.loads(r["deps"]),
                "kind": r["kind"],
            }

    def branch(self, token, tenant, project, item, new, source="main"):
        _ident(new, "branch")
        self._allow(token, "branch", tenant, project, "branch")
        with self._db() as d:
            h = d.execute(
                "SELECT head FROM branches WHERE tenant=? AND project=? AND item=? AND branch=?",
                (tenant, project, item, source),
            ).fetchone()
            require(h is not None, "Source branch not found")
            try:
                d.execute("INSERT INTO branches VALUES(?,?,?,?,?)", (tenant, project, item, new, h["head"]))
            except sqlite3.IntegrityError as exc:
                raise ConflictError("Branch exists") from exc
        return {"branch": new, "head": h["head"]}

    def _ancestors(self, d, t, p, cid):
        out = []
        todo = [cid]
        while todo:
            q = todo.pop(0)
            if q and q not in out:
                out.append(q)
                r = d.execute(
                    "SELECT parent,parent2 FROM commits WHERE tenant=? AND project=? AND id=?", (t, p, q)
                ).fetchone()
                todo += [r["parent"], r["parent2"]]
        return out

    def merge(self, token, tenant, project, item, source, target="main"):
        u = self._allow(token, "write", tenant, project, "merge")
        with self._db() as d:
            d.execute("BEGIN IMMEDIATE")
            heads = []
            for b in (target, source):
                h = d.execute(
                    "SELECT head FROM branches WHERE tenant=? AND project=? AND item=? AND branch=?",
                    (tenant, project, item, b),
                ).fetchone()
                require(h is not None, f"Branch {b} not found")
                heads.append(h["head"])
            A, B = (self._ancestors(d, tenant, project, h) for h in heads)
            common = next((q for q in A if q in B), None)
            require(common is not None, "Branches have no common version")
            if common == heads[1]:
                return {"status": "already_contained", "id": heads[0]}
            r = [self._get(d, tenant, project, q) for q in (common, *heads)]
            res = merge_documents(*[json.loads(q["data"]) for q in r])
            if not res["clean"]:
                return {"status": "conflict", "conflicts": res["conflicts"], "base": common}
            deps = list({q["id"] for x in r[1:] for q in json.loads(x["deps"])})
            by = {}
            for q in deps:
                it = self._get(d, tenant, project, q)["item"]
                require(it not in by, f"Both versions use different versions of {it}")
                by[it] = q
            return {
                "status": "merged",
                "id": self._commit(
                    d, tenant, project, item, target, heads[0], res["merged"], u, r[1]["kind"], deps, heads[1]
                ),
                "base": common,
            }

    # -- release
    def approve(self, token, tenant, project, version, decision, evidence_sha256):
        u = self._allow(token, "approve", tenant, project, "approve")
        require(decision in ("approve", "reject"), "Decision")
        require(
            isinstance(evidence_sha256, str)
            and len(evidence_sha256) == 64
            and all(c in "0123456789abcdef" for c in evidence_sha256),
            "Evidence fingerprint required",
        )
        with self._db() as d:
            r = self._get(d, tenant, project, version)
            require(r["author"] != u, "Authors cannot approve their own version")
            d.execute(
                "INSERT OR REPLACE INTO approvals VALUES(?,?,?,?,?,?,?)",
                (tenant, project, version, u, decision, evidence_sha256, time.time()),
            )
        return {"version": version, "reviewer": u, "decision": decision}

    def release(self, token, tenant, project, item, version, needed=2):
        self._allow(token, "approve", tenant, project, "release")
        needed = integer(needed, "approvals", 1, 10)
        with self._db() as d:
            d.execute("BEGIN IMMEDIATE")
            r = self._get(d, tenant, project, version)
            require(r["item"] == item, "Version belongs to another item")
            h = d.execute(
                "SELECT head FROM branches WHERE tenant=? AND project=? AND item=? AND branch='main'",
                (tenant, project, item),
            ).fetchone()
            require(h and h["head"] == version, "Only the newest version on main can be released")
            a = d.execute(
                "SELECT name,decision FROM approvals WHERE tenant=? AND project=? AND id=?", (tenant, project, version)
            ).fetchall()
            require(not any(q["decision"] == "reject" for q in a), "A reviewer rejected this version")
            require(len(a) >= needed, f"{needed} independent approvals required")
            for q in json.loads(r["deps"]):
                x = self._get(d, tenant, project, q["id"])
                require(x["sha"] == q["sha256"], "Dependency fingerprint differs")
                rel = d.execute(
                    "SELECT id FROM releases WHERE tenant=? AND project=? AND item=? ORDER BY number DESC LIMIT 1",
                    (tenant, project, x["item"]),
                ).fetchone()
                require(rel is not None and rel["id"] == q["id"], f"Dependency {x['item']} is not the released version")
            n = (
                d.execute(
                    "SELECT MAX(number) FROM releases WHERE tenant=? AND project=? AND item=?", (tenant, project, item)
                ).fetchone()[0]
                or 0
            ) + 1
            require(
                not d.execute(
                    "SELECT 1 FROM releases WHERE tenant=? AND project=? AND id=?", (tenant, project, version)
                ).fetchone(),
                "Version is already released",
            )
            d.execute("INSERT INTO releases VALUES(?,?,?,?,?,?)", (tenant, project, item, n, version, time.time()))
        return {
            "item": item,
            "release": n,
            "version": version,
            "sha256": r["sha"],
            "scope": "design data release; no machine authorization",
        }

    # -- safety
    def audit(self):
        prev = "0" * 64
        n = 0
        with self._db() as d:
            for r in d.execute("SELECT * FROM access ORDER BY seq"):
                require(
                    isinstance(r["event"], bytes)
                    and r["prev"] == prev
                    and hashlib.sha256(prev.encode() + r["event"]).hexdigest() == r["sha"],
                    "Access log was changed",
                )
                prev = r["sha"]
                n += 1
        return {"events": n, "chain_sha256": prev, "valid": True}

    def backup(self, token, target):
        self._allow(token, "manage", "*", "*", "backup")
        target = Path(target)
        require(not target.exists(), "Backup file exists")
        with self._db() as d, sqlite3.connect(target) as t:
            d.backup(t)
        return {"file": str(target), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}

    @classmethod
    def restore(cls, backup, sha256, target):
        raw = Path(backup).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == sha256, "Backup fingerprint differs")
        target = Path(target)
        require(not target.exists(), "Target exists")
        target.write_bytes(raw)
        c = cls(target)
        c.audit()
        return c

    def plm_package(self, token, tenant, project, item, version):
        """Neutral ZIP for a PLM system: data, dependencies, approvals and a manifest of fingerprints."""
        self._allow(token, "read", tenant, project, "export")
        with self._db() as d:
            todo = [version]
            seen = {}
            buf = io.BytesIO()
            man = {"schema": "forma-plm-1", "root": version, "items": []}
            while todo:
                q = todo.pop()
                if q not in seen:
                    r = self._get(d, tenant, project, q)
                    seen[q] = r
                    todo += [z["id"] for z in json.loads(r["deps"])]
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for q, r in sorted(seen.items()):
                    z.writestr(f"items/{q}.json", r["data"])
                    ap = [
                        dict(x)
                        for x in d.execute(
                            "SELECT name,decision,evidence FROM approvals WHERE tenant=? AND project=? AND id=?",
                            (tenant, project, q),
                        )
                    ]
                    man["items"].append(
                        {
                            "id": q,
                            "item": r["item"],
                            "kind": r["kind"],
                            "author": r["author"],
                            "sha256": r["sha"],
                            "dependencies": json.loads(r["deps"]),
                            "approvals": ap,
                        }
                    )
                z.writestr("manifest.json", canonical(man))
        raw = buf.getvalue()
        return {"base64": base64.b64encode(raw).decode(), "sha256": hashlib.sha256(raw).hexdigest(), "items": len(seen)}


def read_plm_package(base64_zip, sha256):
    raw = base64.b64decode(base64_zip, validate=True)
    require(len(raw) <= 100_000_000 and hashlib.sha256(raw).hexdigest() == sha256, "Package fingerprint differs")
    try:
        z = zipfile.ZipFile(io.BytesIO(raw))
        require(sum(i.file_size for i in z.infolist()) <= 300_000_000, "Package too large")
        man = json.loads(z.read("manifest.json"))
    except (zipfile.BadZipFile, KeyError, ValueError) as exc:
        raise InputError("Invalid package") from exc
    require(man.get("schema") == "forma-plm-1", "Unknown package schema")
    out = {}
    for r in man["items"]:
        q = z.read(f"items/{r['id']}.json")
        require(hashlib.sha256(q).hexdigest() == r["sha256"], "Package item was changed")
        out[r["id"]] = {**r, "data": json.loads(q)}
    for r in out.values():
        for e in r["dependencies"]:
            require(e["id"] in out and out[e["id"]]["sha256"] == e["sha256"], "Package dependency missing")
    return {"root": man["root"], "items": out}
