"""Shop-floor execution: versioned templates, gated steps, signed records and an MES message adapter."""

from __future__ import annotations
import hashlib, hmac, json, sqlite3, time
from pathlib import Path
from .core import require, canonical, digest, number, integer, InputError, ConflictError
from .design_rules import _rule, _eval


def check_template(template, known_operations=None):
    """Steps must form an executable order; every limit, role and data field is checked before use."""
    S = template["steps"]
    require(
        template.get("id") and integer(template["revision"], "revision", 1, 10**6) and 1 <= len(S) <= 500,
        "Template id, revision and steps",
    )
    ids = [s["id"] for s in S]
    require(len(set(ids)) == len(ids), "Step ids must differ")
    data = set(template.get("inputs", {}))
    order = []
    state = {}
    by = {s["id"]: s for s in S}

    def go(k, path):
        if state.get(k) == 2:
            return
        require(state.get(k) != 1, "Steps wait for each other: " + " > ".join(path + [k]))
        state[k] = 1
        for a in by[k].get("after", []):
            require(a in by, f"{k}: unknown earlier step {a}")
            go(a, path + [k])
        state[k] = 2
        order.append(k)

    for k in ids:
        go(k, [])
    names = {}
    for k in order:
        s = by[k]
        require(
            s["kind"] in ("machine", "manual", "inspect", "approve") and s.get("role"), f"{k}: kind and role needed"
        )
        allowed = set(data).union(*[names[a] for a in s.get("after", [])]) if s.get("after") else set(data)
        own = {m["name"] for m in s.get("measure", [])}
        require(not own & allowed, f"{k}: value is already defined")
        for m in s.get("measure", []):
            require(
                m.get("unit") and number(m["min"], "minimum", -1e12, 1e12) <= number(m["max"], "maximum", -1e12, 1e12),
                f"{k}: limits of {m['name']}",
            )
        if s.get("when"):
            u = set()
            _try(s["when"], allowed, u)
        if s["kind"] == "machine":
            require(
                isinstance(s.get("program_sha256"), str) and len(s["program_sha256"]) == 64,
                f"{k}: released program fingerprint needed",
            )
        if known_operations is not None and s.get("operation"):
            require(s["operation"] in known_operations, f"{k}: unknown operation")
        names[k] = allowed | own
    return {
        "valid": True,
        "order": order,
        "template_sha256": digest(template),
        "data": sorted(set().union(*names.values())),
    }


def _try(text, allowed, used):
    t = _rule(text)
    import ast

    n = {x.id for x in ast.walk(t) if isinstance(x, ast.Name)} - {"min", "max"}
    require(n <= set(allowed), f"Condition uses unknown data {sorted(n - set(allowed))}")


class ShopFloor:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as d:
            d.executescript("""CREATE TABLE IF NOT EXISTS templates(id TEXT,revision INT,body BLOB,sha TEXT,state TEXT,PRIMARY KEY(id,revision));
CREATE TABLE IF NOT EXISTS orders(id TEXT PRIMARY KEY,template TEXT,revision INT,serial TEXT,inputs BLOB,state TEXT);
CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT,order_id TEXT,body BLOB,prev TEXT,sha TEXT,mac TEXT);
CREATE TABLE IF NOT EXISTS seen(message TEXT PRIMARY KEY,result BLOB);""")

    def _db(self):
        d = sqlite3.connect(self.path, timeout=10)
        d.row_factory = sqlite3.Row
        return d

    def _event(self, d, o, body, key):
        r = d.execute("SELECT sha FROM events WHERE order_id=? ORDER BY seq DESC LIMIT 1", (o,)).fetchone()
        prev = r["sha"] if r else "0" * 64
        raw = canonical({**body, "order": o, "time": time.time()})
        sha = hashlib.sha256(prev.encode() + raw).hexdigest()
        d.execute(
            "INSERT INTO events(order_id,body,prev,sha,mac) VALUES(?,?,?,?,?)",
            (o, raw, prev, sha, hmac.new(key, sha.encode(), "sha256").hexdigest()),
        )
        return sha

    def publish(self, template):
        c = check_template(template)
        with self._db() as d:
            r = d.execute("SELECT MAX(revision) FROM templates WHERE id=?", (template["id"],)).fetchone()[0] or 0
            require(template["revision"] == r + 1, f"Next revision is {r + 1}")
            d.execute("UPDATE templates SET state='superseded' WHERE id=?", (template["id"],))
            d.execute(
                "INSERT INTO templates VALUES(?,?,?,?,'released')",
                (template["id"], template["revision"], canonical(template), c["template_sha256"]),
            )
        return c

    def start(self, order, template_id, serial, inputs, key):
        with self._db() as d:
            r = d.execute("SELECT * FROM templates WHERE id=? AND state='released'", (template_id,)).fetchone()
            require(r is not None, "No released template")
            t = json.loads(r["body"])
            need = t.get("inputs", {})
            require(set(inputs) == set(need), f"Inputs needed: {sorted(need)}")
            for k, q in need.items():
                if "min" in q:
                    number(inputs[k], k, q["min"], q["max"])
            try:
                d.execute(
                    "INSERT INTO orders VALUES(?,?,?,?,?,'open')",
                    (order, template_id, r["revision"], serial, canonical(inputs)),
                )
            except sqlite3.IntegrityError as exc:
                raise ConflictError("Order exists") from exc
            self._event(
                d, order, {"type": "start", "template_sha256": r["sha"], "serial": serial, "inputs": inputs}, key
            )
        return self.status(order)

    def _load(self, d, order):
        o = d.execute("SELECT * FROM orders WHERE id=?", (order,)).fetchone()
        require(o is not None, "Order not found")
        t = json.loads(
            d.execute(
                "SELECT body FROM templates WHERE id=? AND revision=?", (o["template"], o["revision"])
            ).fetchone()["body"]
        )
        data = dict(json.loads(o["inputs"]))
        st = {s["id"]: "waiting" for s in t["steps"]}
        for e in d.execute("SELECT body FROM events WHERE order_id=? ORDER BY seq", (order,)):
            b = json.loads(e["body"])
            if b["type"] == "begin":
                st[b["step"]] = "running"
            elif b["type"] == "finish":
                st[b["step"]] = b["result"]
                data.update(b["values"])
            elif b["type"] == "disposition":
                st[b["step"]] = {"rework": "waiting", "use_as_is": "done", "scrap": "scrapped"}[b["decision"]]
        by = {s["id"]: s for s in t["steps"]}
        for k in check_template(t)["order"]:
            s = by[k]
            if st[k] == "waiting" and all(st[a] in ("done", "skipped") for a in s.get("after", [])):
                st[k] = "skipped" if s.get("when") and not _known(s["when"], data) else "ready"
        return o, by, st, data

    def status(self, order):
        with self._db() as d:
            o, by, st, data = self._load(d, order)
        return {
            "order": order,
            "serial": o["serial"],
            "state": o["state"],
            "steps": st,
            "data": data,
            "next": [k for k, v in st.items() if v == "ready"],
        }

    def begin(self, order, step, user, roles, key, program_sha256=None):
        with self._db() as d:
            d.execute("BEGIN IMMEDIATE")
            o, by, st, _ = self._load(d, order)
            require(o["state"] == "open", "Order is closed")
            require(step in by and st[step] == "ready", f"Step is {st.get(step, 'unknown')}")
            s = by[step]
            require(s["role"] in roles, f"Role {s['role']} needed")
            if s["kind"] == "machine":
                require(program_sha256 == s["program_sha256"], "Loaded program is not the released program")
            self._event(d, order, {"type": "begin", "step": step, "user": user}, key)
        return self.status(order)

    def finish(self, order, step, user, roles, values, key, decision=None):
        with self._db() as d:
            d.execute("BEGIN IMMEDIATE")
            o, by, st, data = self._load(d, order)
            require(step in by and st[step] == "running", "Step is not running")
            s = by[step]
            require(s["role"] in roles, f"Role {s['role']} needed")
            M = {m["name"]: m for m in s.get("measure", [])}
            require(set(values) == set(M), f"Values needed: {sorted(M)}")
            out = [k for k, v in values.items() if not M[k]["min"] <= number(v, k, -1e12, 1e12) <= M[k]["max"]]
            if s["kind"] == "approve":
                require(decision in ("approve", "reject"), "Decision needed")
                {
                    json.loads(e["body"]).get("user")
                    for e in d.execute("SELECT body FROM events WHERE order_id=?", (order,))
                } - {None}
                first = [json.loads(e["body"]) for e in d.execute("SELECT body FROM events WHERE order_id=?", (order,))]
                require(
                    user not in {b.get("user") for b in first if b["type"] == "finish"},
                    "Approver took part in the work",
                )
            res = "hold" if out or decision == "reject" else "done"
            self._event(
                d,
                order,
                {
                    "type": "finish",
                    "step": step,
                    "user": user,
                    "values": values,
                    "out_of_limits": out,
                    "decision": decision,
                    "result": res,
                },
                key,
            )
            _, _, st, _ = self._load(d, order)
            if all(v in ("done", "skipped") for v in st.values()):
                d.execute("UPDATE orders SET state='complete' WHERE id=?", (order,))
                self._event(d, order, {"type": "complete"}, key)
        return self.status(order)

    def disposition(self, order, step, user, roles, decision, reason, key):
        with self._db() as d:
            d.execute("BEGIN IMMEDIATE")
            o, by, st, _ = self._load(d, order)
            require(st.get(step) == "hold", "Step is not on hold")
            require(
                "quality" in roles and decision in ("rework", "use_as_is", "scrap") and len(reason) >= 5,
                "Quality role, decision and reason needed",
            )
            self._event(
                d,
                order,
                {"type": "disposition", "step": step, "user": user, "decision": decision, "reason": reason},
                key,
            )
            if decision == "scrap":
                d.execute("UPDATE orders SET state='scrapped' WHERE id=?", (order,))
        return self.status(order)

    def history(self, order, key):
        """full record; any change to stored events is detected"""
        prev = "0" * 64
        out = []
        with self._db() as d:
            for e in d.execute("SELECT * FROM events WHERE order_id=? ORDER BY seq", (order,)):
                require(isinstance(e["body"], bytes), "Production record was changed")
                sha = hashlib.sha256(prev.encode() + e["body"]).hexdigest()
                require(
                    e["prev"] == prev
                    and e["sha"] == sha
                    and hmac.compare_digest(e["mac"], hmac.new(key, sha.encode(), "sha256").hexdigest()),
                    "Production record was changed",
                )
                prev = sha
                out.append(json.loads(e["body"]))
        return {"order": order, "events": out, "record_sha256": prev, "valid": True}

    def mes_message(self, message, key):
        """Idempotent adapter: {message_id, type: start|begin|finish|status, payload}; same id returns the stored answer."""
        i = message["message_id"]
        require(isinstance(i, str) and 8 <= len(i) <= 100, "Message id")
        h = digest(message)
        with self._db() as d:
            r = d.execute("SELECT result FROM seen WHERE message=?", (i,)).fetchone()
        if r:
            q = json.loads(r["result"])
            require(q["request"] == h, "Message id was used for another message")
            return {**q["answer"], "repeated": True}
        p = message["payload"]
        f = {
            "start": lambda: self.start(p["order"], p["template"], p["serial"], p["inputs"], key),
            "begin": lambda: self.begin(p["order"], p["step"], p["user"], p["roles"], key, p.get("program_sha256")),
            "finish": lambda: self.finish(
                p["order"], p["step"], p["user"], p["roles"], p.get("values", {}), key, p.get("decision")
            ),
            "status": lambda: self.status(p["order"]),
        }
        require(message["type"] in f, "Message type")
        try:
            a = {"accepted": True, "result": f[message["type"]]()}
        except (InputError, ConflictError) as exc:
            a = {"accepted": False, "error": str(exc)}
        with self._db() as d:
            d.execute("INSERT INTO seen VALUES(?,?)", (i, canonical({"request": h, "answer": a})))
        return a


def _known(text, data):
    return bool(_eval(_rule(text), data, set()))


def machine_observations(xml):
    """Read an MTConnect streams document: execution state, program, load, alarms."""
    import re
    from xml.etree import ElementTree as E

    require(
        isinstance(xml, str) and len(xml) <= 5_000_000 and "<!DOCTYPE" not in xml and "<!ENTITY" not in xml,
        "Document type declarations are not accepted",
    )
    try:
        r = E.fromstring(xml)
    except E.ParseError as exc:
        raise InputError("Invalid XML") from exc
    n = lambda t: re.sub(r"\{.*\}", "", t)
    require(n(r.tag) == "MTConnectStreams", "Not an MTConnect streams document")
    out = {}
    for dev in r.iter():
        if n(dev.tag) != "DeviceStream":
            continue
        q = out[dev.get("name")] = {"values": {}, "alarms": []}
        for e in dev.iter():
            if e.get("sequence") is None:
                continue
            if n(e.tag) in ("Fault", "Warning"):
                q["alarms"].append({"level": n(e.tag), "code": e.get("nativeCode"), "text": (e.text or "").strip()})
                continue
            k = n(e.tag)
            old = q["values"].get(k)
            if old is None or int(e.get("sequence")) > old["sequence"]:
                q["values"][k] = {
                    "value": (e.text or "").strip(),
                    "at": e.get("timestamp"),
                    "sequence": int(e.get("sequence")),
                }
        v = q["values"].get("Execution", {}).get("value")
        q["running"] = v == "ACTIVE"
        q["available"] = v not in (None, "UNAVAILABLE")
    return {"devices": out}
