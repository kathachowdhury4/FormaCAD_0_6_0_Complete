"""Local single-process dispatcher, durable SQLite jobs and separated child
execution. Explicit capacity, timeout and cancellation. No multi-tenant claim."""

import typing as _sl_typing

import os
import sys
import json
import subprocess
import threading
import time
import uuid
from pathlib import Path
from kernels.structures.schema import require, integer
from kernels.structures.persistence import transaction
from kernels.structures.platform_runtime import CapacityError, RetryPolicy, transient_launch_failure
import logging
from kernels.structures.observability import event

LOGGER = logging.getLogger("forma.jobs")


class LocalJobs:
    def __init__(self, root: "_sl_typing.Any" = None) -> "None":
        self.root = Path(root or os.environ.get("FORMA_JOB_DIR", Path.home() / ".forma/jobs")).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db = self.root / "queue.sqlite3"
        self.lock = threading.RLock()
        self.processes = {}
        self.wake = threading.Event()
        self.thread = None
        self.stop_event = threading.Event()
        with self.connect() as d:
            d.execute(
                "CREATE TABLE IF NOT EXISTS job(id TEXT PRIMARY KEY,operation TEXT,status TEXT,created REAL,updated REAL,error TEXT)"
            )
            # This queue is for one server process. Running jobs from previous process cannot be adopted safely.
            d.execute(
                "UPDATE job SET status='interrupted', updated=?,error='server restarted' WHERE status='running'",
                (time.time(),),
            )

    def connect(self) -> "_sl_typing.Any":
        return transaction(self.db)

    def _folder(self, id: "_sl_typing.Any") -> "_sl_typing.Any":
        require(
            isinstance(id, str) and len(id) == 32 and all(c in "0123456789abcdef" for c in id),
            "Invalid job ID",
        )
        return self.root / id

    def start(self) -> "None":
        with self.lock:
            if self.thread is None or not self.thread.is_alive():
                self.stop_event.clear()
                self.thread = threading.Thread(target=self.dispatch, daemon=True)
                self.thread.start()

    def submit(self, operation: "_sl_typing.Any", payload: "_sl_typing.Any") -> "_sl_typing.Any":
        from kernels.structures.industry import OPS

        require(
            isinstance(operation, str) and operation in OPS and isinstance(payload, dict),
            "Unknown operation or payload",
        )
        data = json.dumps({"operation": operation, "payload": payload}, allow_nan=False)
        require(len(data.encode()) <= 2_000_000, "Job input bound")
        id = uuid.uuid4().hex
        folder = self._folder(id)
        created = False
        try:
            with self.lock, self.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                active = db.execute("SELECT count(*) FROM job WHERE status IN ('queued','running')").fetchone()[0]
                if active >= 20:
                    raise CapacityError("Job queue full")
                folder.mkdir(mode=0o700)
                created = True
                (folder / "input.json").write_text(data, encoding="utf-8")
                ts = time.time()
                db.execute("INSERT INTO job VALUES(?,?,?,?,?,?)", (id, operation, "queued", ts, ts, None))
        except BaseException:  # noqa: BLE001 -- cleanup partially created journal directory, then reraise.
            if created:
                import shutil

                shutil.rmtree(folder, ignore_errors=True)
            raise
        event("job_submitted", job_id=id, operation=operation, state="queued")
        self.start()
        self.wake.set()
        return self.status(id)

    def status(self, id: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
        self._folder(id)
        with self.connect() as d:
            r = d.execute("SELECT id,operation,status,created,updated,error FROM job WHERE id=?", (id,)).fetchone()
        require(r is not None, "Unknown job")
        return dict(zip(("id", "operation", "status", "created_unix", "updated_unix", "error"), r, strict=False))

    def result(self, id: "_sl_typing.Any") -> "_sl_typing.Any":
        r = self.status(id)
        require(r["status"] == "complete", "Job is not complete")
        f = self._folder(id) / "result.json"
        require(f.is_file() and f.stat().st_size < 32_000_000, "Result missing or too large")
        return json.loads(f.read_text(encoding="utf-8"))["result"]

    def update(
        self, id: "_sl_typing.Any", status: "_sl_typing.Any", error: "_sl_typing.Any" = None
    ) -> "_sl_typing.Any":
        allowed = {
            "running": ("queued",),
            "complete": ("running",),
            "error": ("running",),
            "timeout": ("running",),
            "interrupted": ("running",),
            "cancelled": ("queued", "running"),
        }
        previous = allowed[status]
        placeholders = ",".join("?" for _ in previous)
        with self.connect() as d:
            cursor = d.execute(
                f"UPDATE job SET status=?,updated=?,error=? WHERE id=? AND status IN ({placeholders})",
                (status, time.time(), error, id, *previous),
            )
            changed = cursor.rowcount == 1
        if changed:
            event("job_state_changed", job_id=id, state=status)
        return changed

    def cancel(self, id: "_sl_typing.Any") -> "_sl_typing.Any":
        self._folder(id)
        with self.lock:
            r = self.status(id)
            if r["status"] == "queued":
                self.update(id, "cancelled")
            elif r["status"] == "running":
                p = self.processes.get(id)
                if p is not None and p.poll() is None:
                    p.kill()
                self.update(id, "cancelled")
        return self.status(id)

    def dispatch(self) -> "None":
        while not self.stop_event.is_set():
            with self.lock:
                with self.connect() as d:
                    r = d.execute("SELECT id FROM job WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
                if r:
                    id = r[0]
                    folder = self._folder(id)
                    if not self.update(id, "running"):
                        continue
                    env = {
                        **os.environ,
                        "OPENBLAS_NUM_THREADS": "1",
                        "OMP_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1",
                    }
                    try:
                        p = RetryPolicy().run(
                            lambda *, env=env, folder=folder: subprocess.Popen(
                                [
                                    sys.executable,
                                    "-m",
                                    "kernels.structures.job_worker",
                                    str(folder / "input.json"),
                                    str(folder / "result.json"),
                                ],
                                cwd=str(Path(__file__).resolve().parents[1]),
                                env=env,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                            ),
                            transient_launch_failure,
                        )
                        self.processes[id] = p
                    except OSError:
                        LOGGER.exception("Job launch failed id=%s", id)
                        self.update(id, "error", "Job worker launch failed")
                        r = None
            if not r:
                self.wake.wait(0.5)
                self.wake.clear()
                continue
            try:
                p.wait(timeout=180)
                with self.lock:
                    if self.status(id)["status"] != "cancelled":
                        f = folder / "result.json"
                        if p.returncode == 0 and f.is_file():
                            j = json.loads(f.read_text(encoding="utf-8"))
                            self.update(id, "complete" if j["status"] == "complete" else "error", j.get("error"))
                        else:
                            self.update(id, "error", "Child operation failed with exit code " + str(p.returncode))
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                if self.status(id)["status"] != "cancelled":
                    self.update(id, "timeout", "Operation wall-clock limit")
            except Exception:
                LOGGER.exception("Job dispatch failed id=%s", id)
                self.update(id, "error", "Job worker failure")
            finally:
                with self.lock:
                    self.processes.pop(id, None)

    def close(self) -> "None":
        self.stop_event.set()
        self.wake.set()
        with self.lock:
            for id, p in self.processes.items():
                if p.poll() is None:
                    p.kill()
                self.update(id, "interrupted", "Server stopped")
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=3)

    def purge(self, older_than_seconds: "int") -> "dict[_sl_typing.Any, _sl_typing.Any]":
        import shutil

        cutoff = time.time() - integer(older_than_seconds, "retention seconds", 60, 10**9)
        count = 0
        with self.lock, self.connect() as d:
            rows = d.execute(
                "SELECT id FROM job WHERE updated<? AND status NOT IN ('queued','running')", (cutoff,)
            ).fetchall()
            for (id,) in rows:
                folder = self._folder(id)
                if folder.is_dir():
                    shutil.rmtree(folder)
                d.execute("DELETE FROM job WHERE id=?", (id,))
                count += 1
        return {"deleted": count}
