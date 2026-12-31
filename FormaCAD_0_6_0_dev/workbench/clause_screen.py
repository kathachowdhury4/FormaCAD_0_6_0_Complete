"""Executable clause-rule packs supplied by independent domain reviewers.

No official standards text, statutory thresholds or real jurisdiction coverage
is bundled. Submitted measurement values are unverified; this diagnostic
cannot replace the existing signed jurisdiction approval gate.
"""

from __future__ import annotations
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from .compliance import COUNTRIES
from .core import canonical, digest, require, number, InputError
from .sector_upgrade import profile

POLICY = "cadcam-clause-rules-v1"


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _verify(envelope, country, sector):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    path = os.environ.get("CADCAM_RULE_TRUST_FILE")
    require(path, "No trusted clause-pack authors configured")
    require(isinstance(envelope, dict), "Signed rule pack missing")
    try:
        body = envelope["pack"]
        trust = json.loads(Path(path).read_text())
        author = trust[body["author"]]
        require(
            body["policy"] == POLICY
            and body["country"] == country
            and body["product"] == sector["product"]
            and body["industry"] == sector["industry"]
            and body["profile_sha256"] == sector["profile_sha256"],
            "Invalid rule-pack scope",
        )
        require(
            country in author["countries"]
            and sector["product"] in author["products"]
            and sector["industry"] in author["industries"],
            "Rule author outside trust scope",
        )
        require(
            body["complete_for_declared_scope"] is True and _sha(body["source_manifest_sha256"]),
            "Rule pack incomplete or lacks source provenance",
        )
        require(
            datetime.fromisoformat(body["expires"].replace("Z", "+00:00")) > datetime.now(timezone.utc),
            "Rule pack expired",
        )
        key = Ed25519PublicKey.from_public_bytes(base64.b64decode(author["public_key"], validate=True))
        key.verify(base64.b64decode(envelope["signature"], validate=True), canonical(body))
        return body
    except InputError:
        raise
    except Exception as exc:
        raise InputError("Untrusted or invalid clause pack") from exc


def _text(v, label):
    require(isinstance(v, str) and 1 <= len(v.strip()) <= 200, f"Invalid {label}")
    return v.strip()


def evaluate(product, industry, metrics, packs, candidate_binding):
    """Evaluate exact, signed inequality rule catalogues with uncertainty.

    Each pack must cover every registered sector obligation. All 26 countries
    must be represented. Missing data, unit mismatches, uncertainty overlap,
    equality uncertainty and unsupported rules never pass. Even an all-pass
    calculation is not signed approval, statutory certification or adoption.
    """
    sector = profile(industry, product)
    require(_sha(candidate_binding), "Exact candidate binding required")
    require(isinstance(metrics, dict) and len(metrics) <= 10000, "Measurement map")
    require(isinstance(packs, dict) and set(packs) <= set(COUNTRIES), "Country rule-pack map")
    data_hash = digest(metrics)
    out = {}
    required = {o["id"] for o in sector["obligations"]}
    for country in COUNTRIES:
        if country not in packs:
            out[country] = {"status": "missing_pack"}
            continue
        try:
            body = _verify(packs[country], country, sector)
            rules = body["rules"]
            require(isinstance(rules, list) and 1 <= len(rules) <= 1000, "Rule count")
            ids = set()
            covered = set()
            rows = []
            for rule in rules:
                key = _text(rule["id"], "rule ID")
                require(key not in ids, "Duplicate rule ID")
                ids.add(key)
                obligation = rule["obligation"]
                require(obligation in required, "Invalid obligation")
                covered.add(obligation)
                citation = {k: _text(rule[k], k) for k in ("standard", "edition", "clause")}
                metric = _text(rule["metric"], "metric key")
                unit = _text(rule["unit"], "unit")
                op = rule["operator"]
                require(op in ("upper", "lower", "interval"), "Unsupported rule operator")
                lo = number(rule["lower"], "lower threshold", -1e20, 1e20) if op != "upper" else None
                hi = number(rule["upper"], "upper threshold", -1e20, 1e20) if op != "lower" else None
                require(lo is None or hi is None or lo <= hi, "Inverted threshold")
                row = {"id": key, "obligation": obligation, "metric": metric, "unit": unit, **citation}
                data = metrics.get(metric)
                if not isinstance(data, dict) or data.get("unit") != unit or not _sha(data.get("evidence_sha256")):
                    row["status"] = "missing_or_untraceable_measurement"
                else:
                    val = number(data["value"], "measurement", -1e20, 1e20)
                    unc = number(data["expanded_uncertainty"], "expanded uncertainty", 0, 1e20)
                    mn = val - unc
                    mx = val + unc
                    status = (
                        "pass"
                        if (lo is None or mn >= lo) and (hi is None or mx <= hi)
                        else ("fail" if (lo is not None and mx < lo) or (hi is not None and mn > hi) else "uncertain")
                    )
                    row.update(status=status, measurement=val, uncertainty=unc, lower=lo, upper=hi)
                rows.append(row)
            require(covered == required, "Rule pack does not cover every sector obligation")
            out[country] = {
                "status": "pass" if all(r["status"] == "pass" for r in rows) else "failed_or_incomplete",
                "pack_sha256": digest(body),
                "rules": rows,
            }
        except (InputError, KeyError, ValueError, TypeError, AttributeError):
            out[country] = {"status": "invalid_or_incomplete_pack"}
    return {
        "product": product,
        "industry": industry,
        "candidate_binding": candidate_binding,
        "measurement_sha256": data_hash,
        "results": out,
        "all_rule_screens_pass": all(r["status"] == "pass" for r in out.values()),
        "adoption_allowed": False,
        "official_standards_qualified": False,
        "scope": "signed user-supplied rule execution on unverified input evidence; separate independent approval required",
    }
