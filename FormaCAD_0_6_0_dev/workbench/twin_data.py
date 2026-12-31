"""Readings of a real machine for the digital twin: JSON pushes, MTConnect documents and CSV files.

Data only come in. Nothing in this module can write to a machine. A reading has a time in seconds and any of:
axis positions, spindle load in percent, spindle speed, feed, state and program line.
"""

from __future__ import annotations

import csv
import io
import ipaddress
import json
import math
import re
import socket
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

from .core import InputError, number, require

AXES = ("X", "Y", "Z", "A", "B", "C")
VALUES = {"load": (0.0, 1000.0), "rpm": (0.0, 1e6), "feed": (0.0, 1e7), "line": (0.0, 1e9)}
STATES = ("running", "stopped", "ready", "alarm", "off")
PUSH_LIMIT, KEEP, FILE_ROWS = 2000, 200_000, 100_000
DOCUMENT_BYTES, FETCH_SECONDS = 2_000_000, 5.0
MACHINE = re.compile(r"[A-Za-z0-9 _.-]{1,60}")


def machine_name(name) -> str:
    require(
        isinstance(name, str) and bool(MACHINE.fullmatch(name)),
        "The machine name may have letters, digits, blanks, dot, dash and underscore",
    )
    return name


def read_time(value) -> float:
    """Seconds, or an ISO date and time."""
    if isinstance(value, str) and not re.fullmatch(r"\s*[+-]?\d+(\.\d+)?([eE][+-]?\d+)?\s*", value):
        try:
            return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).timestamp()
        except ValueError as exc:
            raise InputError(f"'{value[:40]}' is no time") from exc
    try:
        return number(float(value), "time", 0, 1e11)
    except (TypeError, ValueError) as exc:
        raise InputError("Every reading needs a time") from exc


def read_sample(row: dict) -> dict:
    """One checked reading."""
    require(isinstance(row, dict), "A reading must be an object")
    known = {"time", "axes", "state", "simulated", *VALUES}
    extra = set(row) - known
    require(not extra, f"Unknown value in a reading: {', '.join(sorted(map(str, extra)))[:80]}")
    require("time" in row, "Every reading needs a time")
    out: dict = {"time": read_time(row["time"])}
    axes = row.get("axes") or {}
    require(isinstance(axes, dict) and set(axes) <= set(AXES), f"Axes must be among {', '.join(AXES)}")
    out["axes"] = {k: number(float(v), f"axis {k}", -1e6, 1e6) for k, v in axes.items()}
    for k, (low, high) in VALUES.items():
        if row.get(k) is not None:
            out[k] = number(float(row[k]), k, low, high)
    state = str(row.get("state", "running")).lower()
    require(state in STATES, f"State must be one of {', '.join(STATES)}")
    out["state"] = state
    simulated = row.get("simulated", False)
    require(type(simulated) is bool, "simulated must be true or false")
    if simulated:
        out["simulated"] = True
    return out


def read_samples(rows, limit: int = PUSH_LIMIT) -> list[dict]:
    require(isinstance(rows, list) and 1 <= len(rows) <= limit, f"Send 1 to {limit} readings at once")
    try:
        return [read_sample(r) for r in rows]
    except (TypeError, ValueError) as exc:
        if isinstance(exc, InputError):
            raise
        raise InputError("A reading holds a value that is no number") from exc


# ---- CSV --------------------------------------------------------------------------------------------------

NAMES = {
    "time": ("time", "t", "timestamp", "seconds", "time_s"),
    "load": ("load", "spindle_load", "spindle load", "sload", "load_percent"),
    "rpm": ("rpm", "speed", "spindle_speed", "s"),
    "feed": ("feed", "feedrate", "f", "path_feed"),
    "state": ("state", "execution", "status"),
    "line": ("line", "block", "line_number"),
    "simulated": ("simulated",),
}


def read_csv(text: str) -> list[dict]:
    """Readings from a table with a header line; comma, semicolon or tab between the columns."""
    require(isinstance(text, str) and 1 <= len(text) <= 20_000_000, "The file is empty or larger than 20 MB")
    first = text.lstrip("\ufeff").split("\n", 1)[0]
    mark = max(";,\t", key=first.count)
    rows = csv.reader(io.StringIO(text.lstrip("\ufeff")), delimiter=mark)
    head = [h.strip().lower() for h in next(rows, [])]
    place = {k: next((head.index(n) for n in names if n in head), None) for k, names in NAMES.items()}
    axes = {
        a: next(
            (head.index(n) for n in (a.lower(), f"{a.lower()}_mm", f"{a.lower()}_deg", f"{a.lower()}pos") if n in head),
            None,
        )
        for a in AXES
    }
    require(place["time"] is not None, "The table needs a column named time")
    require(
        any(v is not None for v in axes.values()) or place["load"] is not None,
        "The table needs axis positions or a spindle load",
    )
    comma = mark == ";"
    value = lambda q: q.strip().replace(",", ".") if comma else q.strip()
    out = []
    for n, row in enumerate(rows, 2):
        if not any(c.strip() for c in row):
            continue
        require(len(out) < FILE_ROWS, f"The file has more than {FILE_ROWS:,} readings")
        cell = lambda k: value(row[k]) if k is not None and k < len(row) else ""
        sample = {"time": cell(place["time"]), "axes": {a: cell(k) for a, k in axes.items() if cell(k)}}
        sample.update({k: cell(place[k]) for k in VALUES if cell(place.get(k))})
        if cell(place["state"]):
            sample["state"] = state_of(cell(place["state"]))
        if cell(place["simulated"]).lower() in ("1", "true", "yes"):
            sample["simulated"] = True
        try:
            out.append(read_sample(sample))
        except (InputError, ValueError) as exc:
            raise InputError(f"Line {n}: {exc}") from exc
    require(bool(out), "The file holds no readings")
    return sorted(out, key=lambda q: q["time"])


def state_of(word: str) -> str:
    """Words of machines and of MTConnect in the five states of the twin."""
    w = word.strip().lower()
    if w in STATES:
        return w
    if w in ("active", "run", "start"):
        return "running"
    if w in ("interrupted", "feed_hold", "optional_stop", "program_stopped", "stop", "wait", "program_optional_stop"):
        return "stopped"
    if w in ("unavailable", "offline"):
        return "off"
    if w in ("fault", "error"):
        return "alarm"
    return "ready"


# ---- MTConnect --------------------------------------------------------------------------------------------------


def read_mtconnect(xml: str, device: str | None = None) -> list[dict]:
    """Readings of one device from a streams document. Values are joined by their time stamps."""
    require(isinstance(xml, str) and len(xml) <= DOCUMENT_BYTES, "The document is too large")
    require("<!DOCTYPE" not in xml and "<!ENTITY" not in xml, "Document type declarations are not accepted")
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as exc:
        raise InputError("The address did not give a readable XML document") from exc
    name = lambda t: re.sub(r"\{.*\}", "", t)
    require(name(root.tag) == "MTConnectStreams", "The address did not give an MTConnect streams document")
    streams = [d for d in root.iter() if name(d.tag) == "DeviceStream"]
    if device:
        streams = [d for d in streams if d.get("name") == device]
    require(bool(streams), "The document holds no such device")
    events = []
    for part in streams[0].iter():
        if name(part.tag) != "ComponentStream":
            continue
        for e in part.iter():
            if e.get("timestamp") and (e.text or "").strip() not in ("", "UNAVAILABLE"):
                found = _mt_value(name(e.tag), part, e)
                if found:
                    events.append((read_time(e.get("timestamp")), found))
            elif e.get("timestamp") and name(e.tag) == "Fault":
                events.append((read_time(e.get("timestamp")), ("state", "alarm")))
    require(bool(events), "The document holds no values that the twin can use")
    events.sort(key=lambda q: q[0])
    out: list[dict] = []
    now: dict = {"axes": {}, "state": "ready"}
    for at, (key, value) in events:
        now = {**now, "axes": dict(now["axes"])}
        if key in AXES:
            now["axes"][key] = value
        else:
            now[key] = value
        if out and out[-1]["time"] == at:
            out[-1] = {"time": at, **now}
        else:
            out.append({"time": at, **now})
    return [read_sample(q) for q in out[-FILE_ROWS:]]


def _mt_value(tag: str, part, e) -> tuple[str, float | str] | None:
    text = e.text.strip()
    if tag == "Execution":
        return "state", state_of(text)
    if tag == "Fault":
        return "state", "alarm"
    try:
        value = float(text.split()[0])
    except ValueError:
        return None
    if tag in ("Position", "Angle"):
        axis = (part.get("name") or "").upper()[:1]
        if axis in AXES and e.get("subType", "ACTUAL") == "ACTUAL":
            return axis, value
    if tag == "Load" and (
        part.get("component") in ("Rotary", "Spindle") or (part.get("name") or "").upper().startswith("S")
    ):
        return "load", max(value, 0.0)
    if tag in ("RotaryVelocity", "SpindleSpeed") and e.get("subType", "ACTUAL") == "ACTUAL":
        return "rpm", abs(value)
    if tag == "PathFeedrate" and e.get("subType", "ACTUAL") == "ACTUAL":
        # the standard unit is mm/s
        return "feed", abs(value) * 60
    if tag == "Line" or tag == "LineNumber":
        return "line", max(value, 0.0)
    return None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A machine answers itself; another place is not followed."""

    def redirect_request(self, *args, **kwargs):
        return None


def check_address(address: str) -> str:
    """Only plain http and https addresses, and never the service addresses of a cloud computer."""
    require(isinstance(address, str) and len(address) <= 500, "Enter the address of the machine")
    parts = urllib.parse.urlsplit(address.strip())
    require(parts.scheme in ("http", "https"), "The address must begin with http:// or https://")
    require(
        bool(parts.hostname) and not parts.username and not parts.password,
        "The address needs a computer name and must not hold a password",
    )
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
        found = {q[4][0] for q in socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)}
    except (ValueError, OSError) as exc:
        raise InputError(f"The computer {str(parts.hostname)[:80]} was not found") from exc
    for a in found:
        ip = ipaddress.ip_address(a.split("%")[0])
        require(
            not (ip.is_link_local or ip.is_multicast or ip.is_unspecified or ip.is_reserved),
            "This address is not a machine",
        )
    return parts.geturl()


def fetch(address: str, opener=None) -> str:
    """Read one document with limits for time and size. Nothing is sent but the request to read."""
    url = check_address(address)
    # a machine stands in the own network, so no proxy is asked
    use = opener or urllib.request.build_opener(_NoRedirect, urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        url, headers={"Accept": "application/xml,text/xml", "User-Agent": "machine-reader"}, method="GET"
    )
    started = time.monotonic()
    data = b""
    try:
        with use.open(request, timeout=FETCH_SECONDS) as answer:
            while chunk := answer.read(65536):
                data += chunk
                require(len(data) <= DOCUMENT_BYTES, "The document of the machine is larger than 2 MB")
                require(time.monotonic() - started <= 2 * FETCH_SECONDS, "The machine answers too slowly")
    except urllib.error.HTTPError as exc:
        word = (
            "sends to another address, which is not followed"
            if 300 <= exc.code < 400
            else f"answers with error {exc.code}"
        )
        raise InputError(f"The machine {word}") from exc
    except (OSError, ValueError) as exc:
        if isinstance(exc, InputError):
            raise
        raise InputError("The machine does not answer at this address") from exc
    return data.decode("utf-8", "replace")


# ---- store ----------------------------------------------------------------------------------------------------------


class TwinStore:
    """Readings by machine. Old ones are dropped when a machine has too many."""

    def __init__(self, path: Path):
        self.path = path
        with self._db() as d:
            d.execute(
                "CREATE TABLE IF NOT EXISTS readings(id INTEGER PRIMARY KEY, machine TEXT NOT NULL, time REAL NOT NULL, user TEXT NOT NULL, data TEXT NOT NULL)"
            )
            d.execute("CREATE INDEX IF NOT EXISTS by_machine ON readings(machine, id)")

    @contextmanager
    def _db(self):
        d = sqlite3.connect(self.path, timeout=10)
        try:
            yield d
            d.commit()
        finally:
            d.close()

    def add(self, machine: str, samples: list[dict], user: str) -> dict:
        name = machine_name(machine)
        with self._db() as d:
            d.executemany(
                "INSERT INTO readings(machine,time,user,data) VALUES(?,?,?,?)",
                [(name, q["time"], user, json.dumps(q)) for q in samples],
            )
            last = d.execute("SELECT MAX(id) FROM readings").fetchone()[0]
            count = d.execute("SELECT COUNT(*) FROM readings WHERE machine=?", (name,)).fetchone()[0]
            if count > KEEP:
                d.execute(
                    "DELETE FROM readings WHERE id IN (SELECT id FROM readings WHERE machine=? ORDER BY id LIMIT ?)",
                    (name, count - KEEP),
                )
        return {"machine": name, "stored": len(samples), "last": last}

    def read(self, machine: str, after: int = 0, limit: int = 20_000) -> dict:
        name = machine_name(machine)
        with self._db() as d:
            rows = d.execute(
                "SELECT id,data FROM readings WHERE machine=? AND id>? ORDER BY id LIMIT ?",
                (name, after, min(max(limit, 1), 20_000)),
            ).fetchall()
        return {"machine": name, "samples": [json.loads(r[1]) for r in rows], "last": rows[-1][0] if rows else after}


def finite(value: float) -> bool:
    return math.isfinite(value)


__all__ = ["TwinStore", "check_address", "fetch", "read_csv", "read_mtconnect", "read_samples", "state_of"]
