"""Independent-reference benchmark executor for explicitly registered workflows.

The reference pack must be signed by a configured third party. Results are
local benchmark observations, not independent execution or certification.
"""

from __future__ import annotations
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
from threading import BoundedSemaphore
import numpy as np
from .core import canonical, digest, require, number, InputError
from .operations import BY_ID, execute
from .sector_upgrade import profile

POLICY = "cadcam-reference-benchmark-v1"
_SLOTS = BoundedSemaphore(1)


def _sha(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) is not None


def _pack(envelope, product, industry):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    path = os.environ.get("CADCAM_BENCHMARK_TRUST_FILE")
    require(bool(path) and isinstance(envelope, dict), "Independent benchmark pack or trust configuration missing")
    try:
        body = envelope["pack"]
        trust = json.loads(Path(path).read_text())
        author = trust[body["author"]]
        require(
            body["policy"] == POLICY
            and body["product"] == product
            and body["industry"] == industry
            and body["profile_sha256"] == profile(industry, product)["profile_sha256"],
            "Reference pack outside selected scope",
        )
        require(
            product in author["products"]
            and industry in author["industries"]
            and author["independent_reference_provider"] is True,
            "Reference provider outside trust scope",
        )
        require(
            _sha(body["reference_manifest_sha256"])
            and isinstance(body["reference_provenance"], str)
            and body["reference_provenance"].strip(),
            "Missing reference provenance",
        )
        require(
            datetime.fromisoformat(body["expires"].replace("Z", "+00:00")) > datetime.now(timezone.utc),
            "Reference pack expired",
        )
        Ed25519PublicKey.from_public_bytes(base64.b64decode(author["public_key"], validate=True)).verify(
            base64.b64decode(envelope["signature"], validate=True), canonical(body)
        )
        return body
    except InputError:
        raise
    except Exception as exc:
        raise InputError("Invalid independent reference pack") from exc


def _value(out, path):
    require(isinstance(path, list) and 1 <= len(path) <= 20, "Reference output path")
    for key in path:
        if isinstance(out, dict):
            require(isinstance(key, str) and key in out, "Missing benchmark result key")
        elif isinstance(out, list):
            require(type(key) is int and 0 <= key < len(out), "Invalid benchmark list index")
        else:
            raise InputError("Invalid benchmark output path")
        out = out[key]
    return out


def _metric(out, metric):
    value = _value(out, metric["path"])
    ref = metric["reference"]

    def arr(x):
        if type(x) in (int, float):
            return np.array(number(x, "benchmark scalar", -1e20, 1e20))
        require(isinstance(x, list) and 1 <= len(x) <= 5000, "Reference vector size")
        return np.array([number(y, "benchmark vector value", -1e20, 1e20) for y in x])

    a, b = arr(value), arr(ref)
    require(a.shape == b.shape, "Reference/result shape mismatch")
    atol = number(metric["atol"], "absolute tolerance", 0, 1e20)
    rtol = number(metric["rtol"], "relative tolerance", 0, 1)
    unc = number(metric["expanded_reference_uncertainty"], "reference uncertainty", 0, 1e20)
    threshold = atol + rtol * np.abs(b)
    error = np.abs(a - b)
    # Guard-band the independent reference uncertainty, never widen tolerance
    # by treating uncertainty as permission for worse performance.
    passed = bool(np.all(error + unc <= threshold))
    return {
        "path": metric["path"],
        "pass": passed,
        "max_absolute_error": float(np.max(error)),
        "max_error_plus_uncertainty": float(np.max(error + unc)),
        "min_tolerance": float(np.min(threshold)),
    }


def run(product, industry, envelope):
    body = _pack(envelope, product, industry)
    cases = body.get("cases")
    require(isinstance(cases, list) and 1 <= len(cases) <= 25, "Benchmark case budget")
    require(_SLOTS.acquire(blocking=False), "Benchmark capacity busy")
    out = []
    seen = set()
    try:
        # All executable benchmark routes are fixed by the registered operation
        # table; no arbitrary source execution or downloaded code.
        from .upgrade import _source_hash

        source = _source_hash()
        for case in cases:
            cid = case["id"]
            require(isinstance(cid, str) and 1 <= len(cid) <= 100 and cid not in seen, "Duplicate benchmark case")
            seen.add(cid)
            op = case["operation"]
            require(
                op in BY_ID and product in BY_ID[op].products and not op.startswith("ai.") and op != "or.design_space",
                "Unsupported benchmark workflow",
            )
            params = case["params"]
            require(digest(params) == case["input_sha256"], "Reference input digest mismatch")
            require(_sha(case["reference_artifact_sha256"]), "Missing reference artifact hash")
            metrics = case["metrics"]
            require(isinstance(metrics, list) and 1 <= len(metrics) <= 100, "Benchmark metric count")
            rows = []
            start = time.monotonic()
            try:
                observed = execute(product, op, params)
                rows = [_metric(observed, m) for m in metrics]
                out.append(
                    {
                        "id": cid,
                        "operation": op,
                        "input_sha256": case["input_sha256"],
                        "observed_sha256": digest(observed),
                        "reference_artifact_sha256": case["reference_artifact_sha256"],
                        "metrics": rows,
                        "pass": all(m["pass"] for m in rows),
                        "runtime_s": time.monotonic() - start,
                    }
                )
            except (InputError, ValueError, TypeError, KeyError, RuntimeError):
                out.append(
                    {
                        "id": cid,
                        "operation": op,
                        "pass": False,
                        "reason": "execution or reference metric validation failed",
                    }
                )
        current = _source_hash()
        require(source == current, "Source changed during benchmark execution")
        return {
            "product": product,
            "industry": industry,
            "source_sha256": source,
            "pack_sha256": digest(body),
            "cases": out,
            "all_cases_pass": all(c["pass"] for c in out),
            "independently_executed": False,
            "certified": False,
            "scope": "locally executed workflow benchmarks against independently signed supplied reference values",
        }
    finally:
        _SLOTS.release()
