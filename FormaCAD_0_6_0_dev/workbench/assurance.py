"""Country applicability, verification planning with physical evidence, and governance of learned models."""

from __future__ import annotations
import base64, json, math, os
from datetime import date
from pathlib import Path
import numpy as np
from .core import require, number, integer, digest, canonical
from .compliance import COUNTRIES

# ---- S02
TOPICS = ("steel_members", "concrete_members", "welds", "fits_and_tolerances", "machine_safety")


def applicability(topics=None, countries=None):
    """For every country and topic: which equation set can be run here. Everything else is blocked, not assumed."""
    from .national_codes import STEEL, CONCRETE, basis

    T = list(topics or TOPICS)
    C = list(countries or COUNTRIES)
    require(set(T) <= set(TOPICS) and set(C) <= set(COUNTRIES), "Unknown topic or country")
    row = {}
    for c in C:
        r = {}
        for t in T:
            q = {
                "steel_members": STEEL.get(c),
                "concrete_members": CONCRETE.get(c),
                "welds": {"US": "AISC360 J2.4"}.get(c) or ("EN1993-1-8" if STEEL.get(c) == "EC3" else None),
                "fits_and_tolerances": "ISO 286 calculation"
                if c != "US"
                else "ISO 286 calculation (ASME B4.2 not compared)",
                "machine_safety": None,
            }[t]
            b = basis(c, t) if t in ("steel_members", "concrete_members") else {}
            r[t] = {
                "status": ("equations_unconfirmed" if b.get("screening_only") else "equations_available")
                if q
                else "blocked",
                "equation_set": q,
                **({"basis": b} if b else {}),
                "needs": "signed review by an engineer licensed in the country; licensed copy of the standard"
                if q
                else "licensed standard text and clause implementation",
            }
        row[c] = r
    n = sum(v["status"] == "blocked" for r in row.values() for v in r.values())
    return {
        "matrix": row,
        "blocked": n,
        "unconfirmed": sum(v["status"] == "equations_unconfirmed" for r in row.values() for v in r.values()),
        "available": sum(len(r) for r in row.values()) - n,
        "release_authorized": False,
        "scope": "availability of equations only; no statutory conformity is stated",
    }


def iso286(nominal_mm, zone):
    """Limits of size from the ISO 286-1 formulas for grades IT5 to IT13 and common deviations, 3 to 500 mm."""
    D = number(nominal_mm, "nominal size", 3, 500)
    import re

    m = re.fullmatch(r"([A-Za-z]{1,2})(\d{1,2})", zone)
    require(m is not None and 5 <= int(m[2]) <= 13, "Tolerance zone")
    steps = [3, 6, 10, 18, 30, 50, 80, 120, 180, 250, 315, 400, 500]
    hi = next(s for s in steps if D <= s and s > 3) if D > 3 else 6
    lo = steps[steps.index(hi) - 1]
    G = math.sqrt(lo * hi)
    i = 0.45 * G ** (1 / 3) + 0.001 * G
    {5: 7, 6: 10, 7: 16, 8: 25, 9: 40, 10: 64, 11: 100, 12: 160, 13: 250}[int(m[2])]
    IT = {k: {5: 7, 6: 10, 7: 16, 8: 25, 9: 40, 10: 64, 11: 100, 12: 160, 13: 250}[k] * i for k in range(5, 14)}
    table = {
        5: {6: 5, 10: 6, 18: 8, 30: 9, 50: 11, 80: 13, 120: 15, 180: 18, 250: 20, 315: 23, 400: 25, 500: 27},
        6: {6: 8, 10: 9, 18: 11, 30: 13, 50: 16, 80: 19, 120: 22, 180: 25, 250: 29, 315: 32, 400: 36, 500: 40},
        7: {6: 12, 10: 15, 18: 18, 30: 21, 50: 25, 80: 30, 120: 35, 180: 40, 250: 46, 315: 52, 400: 57, 500: 63},
        8: {6: 18, 10: 22, 18: 27, 30: 33, 50: 39, 80: 46, 120: 54, 180: 63, 250: 72, 315: 81, 400: 89, 500: 97},
        9: {6: 30, 10: 36, 18: 43, 30: 52, 50: 62, 80: 74, 120: 87, 180: 100, 250: 115, 315: 130, 400: 140, 500: 155},
    }
    t = table.get(int(m[2]), {}).get(hi) or round(IT[int(m[2])])
    l = m[1]
    fund = {"h": 0, "g": 2.5 * G**0.34, "f": 5.5 * G**0.41, "e": 11 * G**0.41, "d": 16 * G**0.44}
    require(l.lower() in fund or l.lower() == "js", "Deviation letter is not implemented; it is not guessed")
    if l.lower() == "js":
        a, b = -t / 2, t / 2
    else:
        e = round(fund[l.lower()])
        a, b = (-e - t, -e) if l.islower() else (e, e + t)
    return {
        "zone": zone,
        "tolerance_um": t,
        "lower_um": a,
        "upper_um": b,
        "min_mm": D + a / 1000,
        "max_mm": D + b / 1000,
        "calculated_grade_um": IT[int(m[2])],
        "source": "ISO 286-1 formulas with rounded values; confirm against the current edition",
    }


# ---- S01
def verification_plan(risk, claims, available_evidence=()):
    """Evidence needed for each claimed capability, by risk; software results never count as physical evidence."""
    require(risk in ("low", "medium", "high"), "Risk class")
    need = {
        "low": ("analytical", "regression"),
        "medium": ("analytical", "regression", "independent_software", "physical_test"),
        "high": ("analytical", "regression", "independent_software", "physical_test", "blind_test", "signed_review"),
    }
    ev = {}
    for e in available_evidence:
        require(
            e["kind"] in {k for v in need.values() for k in v} and len(e["sha256"]) == 64,
            "Evidence kind or fingerprint",
        )
        if e["kind"] in ("physical_test", "blind_test", "signed_review", "independent_software"):
            require(e.get("by") and e.get("signature"), f"{e['kind']} needs a named external party and signature")
        ev.setdefault(e["claim"], {})[e["kind"]] = e
    rows = []
    for c in claims:
        miss = []
        for k in need[risk]:
            e = ev.get(c["id"], {}).get(k)
            if e is None:
                miss.append(k)
            elif k in ("physical_test", "blind_test", "signed_review", "independent_software") and not _signed(e):
                miss.append(k + " (signature not trusted)")
        rows.append(
            {
                "claim": c["id"],
                "metric": c["metric"],
                "acceptance": c["acceptance"],
                "missing": miss,
                "closed": not miss,
            }
        )
    return {
        "risk": risk,
        "claims": rows,
        "closed": bool(rows) and all(r["closed"] for r in rows),
        "open_claims": sum(not r["closed"] for r in rows),
        "release_authorized": False,
    }


def _signed(e):
    p = os.environ.get("CADCAM_EVIDENCE_TRUST_FILE")
    if not p:
        return False
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        k = json.loads(Path(p).read_text())[e["by"]]
        Ed25519PublicKey.from_public_bytes(base64.b64decode(k["public_key"], validate=True)).verify(
            base64.b64decode(e["signature"], validate=True), canonical({q: v for q, v in e.items() if q != "signature"})
        )
        return e["kind"] in k["kinds"]
    except Exception:
        return False


def test_cut_plan(tolerance_mm, axes=5, envelope_mm=(500, 400, 300), parts=5):
    """Physical trial for a machine: test pieces, positions, measurements and the statistics for acceptance."""
    t = number(tolerance_mm, "tolerance", 1e-4, 10)
    n = integer(parts, "parts", 3, 100)
    F = [
        ("circular face, 0.9 of half width", "roundness", t / 2),
        ("square at 0 and 30 degrees", "squareness", t / 2),
        ("bore pattern in four quadrants", "position", t),
        ("stepped pocket", "depth", t / 2),
    ]
    if axes >= 5:
        F += [
            ("truncated cone, 15 degrees, tilted 10 degrees", "roundness, simultaneous five axes", t),
            ("spheres probed at 20 rotary positions", "axis location error", t / 2),
        ]
    from scipy.stats import nct, norm

    k = float(nct.ppf(0.95, n - 1, norm.ppf(0.95) * math.sqrt(n)) / math.sqrt(n))
    return {
        "features": [
            {"feature": a, "measure": b, "limit_mm": c, "max_measuring_uncertainty_mm": c / 5} for a, b, c in F
        ],
        "positions_mm": [
            [x * envelope_mm[0], y * envelope_mm[1], z * envelope_mm[2]]
            for x, y, z in ((0.5, 0.5, 0.3), (0.1, 0.1, 0.1), (0.9, 0.9, 0.1), (0.1, 0.9, 0.9), (0.9, 0.1, 0.9))
        ],
        "repeat_parts": n,
        "tolerance_factor_95_95": k,
        "accept_if": "|mean| + k * standard deviation is below the limit for every feature",
        "dry_run_first": True,
        "status": "plan only; no cut has been made",
    }


def judge_trial(measurements_mm, limit_mm, uncertainty_mm):
    """One-sided 95/95 tolerance bound of measured deviations, including measuring uncertainty."""
    from scipy.stats import nct, norm

    limit_mm = number(limit_mm, "limit", 1e-6, 1e3)
    uncertainty_mm = number(uncertainty_mm, "uncertainty", 0, 1e3)
    x = np.array([number(v, "deviation", -1e3, 1e3) for v in measurements_mm])
    n = len(x)
    require(n >= 3, "Three measurements needed")
    k = float(nct.ppf(0.95, n - 1, norm.ppf(0.95) * math.sqrt(n)) / math.sqrt(n))
    b = float(abs(x.mean()) + k * math.hypot(x.std(ddof=1), uncertainty_mm / 2))
    return {"bound_mm": b, "limit_mm": limit_mm, "passes": b <= limit_mm, "factor": k, "count": n}


# ---- S03
def governed_model(
    features, target, groups, feature_names, source, queries=(), alpha=0.1, ridge=1e-3, degree=2, seed=0
):
    """Regression with grouped cross-validation, leakage tests, conformal intervals and refusal outside the data."""
    require(
        source.get("owner") and source.get("sha256") and source.get("consent") is True,
        "Data owner, fingerprint and consent needed",
    )
    X = np.array(features, float)
    y = np.array(target, float)
    g = np.array([str(q) for q in groups])
    U = np.unique(g)
    require(
        X.ndim == 2
        and len(X) == len(y) == len(g)
        and X.shape[1] == len(feature_names)
        and np.isfinite(X).all()
        and np.isfinite(y).all(),
        "Data shape",
    )
    require(len(U) >= 6 and len(X) >= 30, "At least 30 rows from six independent groups needed")
    al = number(alpha, "alpha", 0.01, 0.5)
    rng = np.random.default_rng(seed)
    U = rng.permutation(U)
    cal = set(U[: max(2, len(U) // 4)])
    T = ~np.isin(g, list(cal))
    warn = []
    k, c = np.unique(np.round(X, 12), axis=0, return_inverse=True)
    c = c.ravel()
    shared = [i for i in range(len(k)) if len(set(g[c == i])) > 1]
    if shared:
        warn.append(f"{len(shared)} identical rows appear in several groups")
    for j, n in enumerate(feature_names):
        r = abs(np.corrcoef(X[:, j], y)[0, 1]) if X[:, j].std() > 0 and y.std() > 0 else 0
        if r > 0.999:
            warn.append(f"{n} is almost equal to the target: possible leakage")

    def phi(Z, m, s):
        Z = (Z - m) / s
        d = Z.shape[1]
        return np.column_stack(
            [np.ones(len(Z)), Z] + ([Z[:, i] * Z[:, j] for i in range(d) for j in range(i, d)] if degree == 2 else [])
        )

    def fit(i):
        m, s = X[i].mean(0), X[i].std(0) + 1e-12
        A = phi(X[i], m, s)
        R = ridge * len(A) * np.eye(A.shape[1])
        R[0, 0] = 0
        return m, s, np.linalg.solve(A.T @ A + R, A.T @ y[i])

    pred = lambda M, Z: phi(np.atleast_2d(Z), M[0], M[1]) @ M[2]
    cv = np.full(len(y), np.nan)
    tg = [u for u in U if u not in cal]
    folds = np.array_split(np.array(tg), min(5, len(tg)))
    for f in folds:
        h = np.isin(g, f)
        cv[h] = pred(fit(T & ~h), X[h])
    b = T
    rm = float(np.sqrt(np.mean((cv[b] - y[b]) ** 2)))
    base = float(
        np.sqrt(
            np.mean(
                (
                    np.concatenate([np.full(np.isin(g, f).sum(), y[T & ~np.isin(g, f)].mean()) for f in folds])
                    - np.concatenate([y[np.isin(g, f)] for f in folds])
                )
                ** 2
            )
        )
    )
    M = fit(T)
    e = np.abs(pred(M, X[~T]) - y[~T])
    n = len(e)
    lv = min(1.0, math.ceil((n + 1) * (1 - al)) / n)
    q = float(np.quantile(e, lv, method="higher")) if math.ceil((n + 1) * (1 - al)) <= n else math.inf
    Z = (X[T] - M[0]) / M[1]
    S = np.linalg.inv(np.cov(Z.T).reshape(Z.shape[1], -1) + 1e-6 * np.eye(Z.shape[1]))
    maha = lambda z: float(np.sqrt(max(z @ S @ z, 0)))
    lim = float(np.quantile([maha(z - Z.mean(0)) for z in Z], 0.99))
    lo, hi = X[T].min(0), X[T].max(0)
    out = []
    for x in queries:
        x = np.array(x, float)
        d = maha((x - M[0]) / M[1] - Z.mean(0))
        inside = d <= lim * 1.05 and np.all(x >= lo - 0.05 * (hi - lo)) and np.all(x <= hi + 0.05 * (hi - lo))
        p = float(pred(M, x)[0])
        out.append(
            {
                "prediction": p if inside else None,
                "interval": [p - q, p + q] if inside and math.isfinite(q) else None,
                "in_domain": bool(inside),
                "distance_ratio": d / lim,
            }
        )
    card = {
        "features": list(feature_names),
        "source": source,
        "groups": len(U),
        "rows": len(y),
        "grouped_cv_rmse": rm,
        "baseline_rmse": base,
        "skill": 1 - rm * rm / max(base * base, 1e-30),
        "calibration_groups": len(cal),
        "interval_halfwidth": q if math.isfinite(q) else None,
        "coverage_target": 1 - al,
    }
    ok = not warn and card["skill"] > 0.3 and math.isfinite(q)
    return {
        "usable": ok,
        "model_card": {
            **card,
            "model_sha256": digest([M[0].tolist(), M[1].tolist(), M[2].tolist(), q if math.isfinite(q) else None]),
        },
        "warnings": warn,
        "predictions": out
        if ok
        else [{"prediction": None, "reason": "model did not pass its checks"} for _ in queries],
        "model": {"mean": M[0], "scale": M[1], "weights": M[2], "degree": degree},
        "qualified": False,
    }


def drift_check(reference, current, feature_names, alpha=0.01):
    """Two-sample test per feature with multiplicity correction, and stability index."""
    from scipy.stats import ks_2samp

    A, B = np.array(reference, float), np.array(current, float)
    require(
        A.ndim == B.ndim == 2 and A.shape[1] == B.shape[1] == len(feature_names) and min(len(A), len(B)) >= 20,
        "Twenty rows per sample needed",
    )
    rows = []
    for j, n in enumerate(feature_names):
        e = np.quantile(A[:, j], np.linspace(0, 1, 11))
        e[0], e[-1] = -np.inf, np.inf
        e = np.unique(e)
        p = np.histogram(A[:, j], e)[0] / len(A) + 1e-4
        q = np.histogram(B[:, j], e)[0] / len(B) + 1e-4
        rows.append(
            {
                "feature": n,
                "p_value": float(ks_2samp(A[:, j], B[:, j]).pvalue),
                "stability_index": float(((q - p) * np.log(q / p)).sum()),
            }
        )
    o = sorted(range(len(rows)), key=lambda i: rows[i]["p_value"])
    stop = False
    for r, i in enumerate(o):
        stop = stop or rows[i]["p_value"] > alpha / (len(rows) - r)
        rows[i]["drift"] = not stop and rows[i]["stability_index"] > 0.1
    return {
        "features": rows,
        "drift": any(r["drift"] for r in rows),
        "action": "stop using the model and re-validate" if any(r["drift"] for r in rows) else "continue monitoring",
    }


class ModelRegistry:
    """Append-only register of model versions: a version is used only after a different person approved it."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _all(self):
        rows = [json.loads(l) for l in self.path.read_text().splitlines()] if self.path.exists() else []
        prev = "0" * 64
        for r in rows:
            require(
                r["prev"] == prev and digest({k: v for k, v in r.items() if k != "sha"}) == r["sha"],
                "Model register was changed",
            )
            prev = r["sha"]
        return rows, prev

    def _add(self, b):
        rows, prev = self._all()
        b = {**b, "prev": prev, "date": date.today().isoformat()}
        b["sha"] = digest(b)
        with self.path.open("a") as f:
            f.write(canonical(b).decode() + "\n")
        return b

    def register(self, name, card, author):
        require(card.get("model_sha256") and card.get("skill") is not None, "Complete model card needed")
        v = 1 + sum(r["event"] == "register" and r["name"] == name for r in self._all()[0])
        return self._add({"event": "register", "name": name, "version": v, "card": card, "author": author})

    def approve(self, name, version, reviewer, use):
        r = next(
            (q for q in self._all()[0] if q["event"] == "register" and q["name"] == name and q["version"] == version),
            None,
        )
        require(r is not None, "Version not found")
        require(reviewer != r["author"], "Authors cannot approve their own model")
        require(r["card"]["skill"] > 0.3, "Model has too little skill")
        return self._add({"event": "approve", "name": name, "version": version, "reviewer": reviewer, "use": use})

    def retire(self, name, version, reason):
        return self._add({"event": "retire", "name": name, "version": version, "reason": reason})

    def active(self, name, use):
        out = None
        for r in self._all()[0]:
            if r["name"] != name:
                continue
            if r["event"] == "approve" and r["use"] == use:
                out = r["version"]
            if r["event"] == "retire" and r["version"] == out:
                out = None
        return out
