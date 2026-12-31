"""Process adapter: injected launcher, bounded files, no retry after launch."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kernels.structures.observability import event
from kernels.structures.platform_runtime import (
    Bulkhead,
    CircuitBreaker,
    InfrastructureError,
    RetryPolicy,
    transient_launch_failure,
)


class RuntimeTimeout(InfrastructureError):
    code = "runtime_timeout"


class InvalidRuntimeResponse(InfrastructureError):
    code = "invalid_runtime_response"


class ProcessAdapter:
    """Owns process and temporary-file lifecycle, separate from solver logic."""

    def __init__(
        self,
        worker: Path,
        *,
        timeout: float = 75,
        max_output: int = 4_000_000,
        launcher: Callable[..., subprocess.Popen] = subprocess.Popen,
    ) -> None:
        self._worker = worker
        self._timeout = timeout
        self._max_output = max_output
        self._launcher = launcher
        self._retry = RetryPolicy()
        self._breaker = CircuitBreaker()
        self._bulkhead = Bulkhead(2)

    def run(self, envelope: dict[str, Any]) -> dict[str, Any]:
        import sys

        data = json.dumps(envelope, allow_nan=False).encode()
        if len(data) > 2_000_000:
            raise ValueError("Runtime input exceeds size limit")
        env = {
            key: os.environ[key]
            for key in ("PATH", "SYSTEMROOT", "WINDIR", "TMP", "TEMP", "TMPDIR", "LANG", "LC_ALL", "HOME")
            if key in os.environ
        }
        env.update(
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            MPLBACKEND="Agg",
            PYTHONDONTWRITEBYTECODE="1",
        )
        with (
            self._bulkhead.slot(),
            self._breaker.attempt(),
            tempfile.TemporaryDirectory(prefix="forma-runtime-") as directory,
        ):
            env["MPLCONFIGDIR"] = directory
            stdin = Path(directory) / "input.json"
            stdout = Path(directory) / "output.json"
            stdin.write_bytes(data)
            with stdin.open("rb") as inp, stdout.open("wb") as out:
                try:
                    proc = self._retry.run(
                        lambda: self._launcher(
                            [sys.executable, "-I", str(self._worker)],
                            stdin=inp,
                            stdout=out,
                            stderr=subprocess.DEVNULL,
                            cwd=directory,
                            env=env,
                        ),
                        transient_launch_failure,
                    )
                except OSError as exc:
                    event("runtime_launch_failed", runtime="cfd_worker", exception_type=type(exc).__name__)
                    raise InfrastructureError("Unable to launch solver runtime") from exc
                try:
                    proc.wait(timeout=self._timeout)
                except subprocess.TimeoutExpired as exc:
                    proc.kill()
                    proc.wait()
                    event("runtime_timeout", runtime="cfd_worker")
                    raise RuntimeTimeout("Solver exceeded wall-clock limit") from exc
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
                if proc.returncode != 0:
                    raise InfrastructureError("Solver runtime exited unsuccessfully")
            if stdout.stat().st_size > self._max_output + 1024:
                raise InvalidRuntimeResponse("Solver output exceeds size limit")
            try:
                from kernels.structures.platform_runtime import strict_json

                response = strict_json(stdout.read_bytes(), max_values=800_000)
                if not isinstance(response, dict) or type(response.get("ok")) is not bool:
                    raise ValueError("Response envelope")
                if response["ok"] and "result" not in response:
                    raise ValueError("Missing result")
                if not response["ok"] and not isinstance(response.get("error"), str):
                    raise ValueError("Missing error")
            except (ValueError, UnicodeError, RecursionError) as exc:
                raise InvalidRuntimeResponse("Invalid solver runtime response") from exc
            return response
