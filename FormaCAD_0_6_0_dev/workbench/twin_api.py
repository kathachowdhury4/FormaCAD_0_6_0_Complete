"""Routes of the digital twin. Readings come in after a login; there is no route that sends anything to a machine."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI, Request

from .core import require
from .twin_data import TwinStore, fetch, machine_name, read_mtconnect, read_samples

PLACE = ("workshop", "machines")
WRITERS = {"admin", "manufacturing", "operator", "designer"}


def add_twin_routes(app: FastAPI, team, token_of: Callable[[Request], str], folder: Path) -> None:
    store = TwinStore(folder / "machine_twin.sqlite3")

    def person(request: Request, write: bool) -> str:
        who = team.member(token_of(request), *PLACE)
        require(not write or bool(WRITERS & set(who["roles"])), "This user may read the twin but not store readings")
        return who["user"]

    @app.post("/api/twin/push")
    def push(body: dict, request: Request):
        """Readings as JSON, at most 2000 at once."""
        user = person(request, True)
        require(set(body) == {"machine", "samples"}, "Send machine and samples")
        return store.add(machine_name(body["machine"]), read_samples(body["samples"]), user)

    @app.post("/api/twin/address")
    def address(body: dict, request: Request):
        """Read one MTConnect document from an address that the user has entered, and store its readings."""
        user = person(request, True)
        require({"machine", "address"} <= set(body) <= {"machine", "address", "device"}, "Send machine and address")
        name = machine_name(body["machine"])
        rows = read_mtconnect(fetch(body["address"]), body.get("device"))
        known = store.read(name)["samples"]
        last = known[-1]["time"] if known else -1.0
        fresh = [r for r in rows if r["time"] > last]
        return store.add(name, fresh, user) if fresh else {"machine": name, "stored": 0}

    @app.get("/api/twin/{machine}")
    def readings(machine: str, request: Request, after: int = 0):
        person(request, False)
        return store.read(machine, max(after, 0))


__all__ = ["add_twin_routes"]
