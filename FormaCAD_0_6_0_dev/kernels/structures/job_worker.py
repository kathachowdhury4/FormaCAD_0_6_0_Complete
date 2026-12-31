"""Isolated child entrypoint for bounded operation execution.
Resource limits available on Unix; no network or OS sandbox guarantee."""

import json
import sys
import os
from pathlib import Path


def main() -> "None":
    inp, out = map(Path, sys.argv[1:3])
    try:
        import resource

        cpu = int(os.environ.get("FORMA_JOB_CPU", "120"))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 5))
        resource.setrlimit(resource.RLIMIT_FSIZE, (32_000_000, 32_000_000))
    except ImportError:
        pass
    try:
        from kernels.structures.industry import execute_operation

        p = json.loads(inp.read_text(encoding="utf-8"))
        r = execute_operation(p["operation"], p["payload"])
        s = json.dumps({"status": "complete", "result": r}, allow_nan=False)
        if len(s.encode()) > 24_000_000:
            raise ValueError("Job result exceeds output limit")
    except Exception as exc:  # noqa: BLE001 -- worker protocol boundary serializes failure to the parent.
        from kernels.structures.schema import ModelError
        from kernels.structures.platform_runtime import PlatformError

        if isinstance(exc, (ModelError, PlatformError)):
            message = str(exc)[:600]
        else:
            message = "Worker execution failed"
        s = json.dumps({"status": "error", "error": message})
    tmp = out.with_suffix(".tmp")
    tmp.write_text(s, encoding="utf-8")
    os.replace(tmp, out)


if __name__ == "__main__":
    main()
