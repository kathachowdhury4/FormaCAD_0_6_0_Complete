"""Across-layer, opt-in AI/ML inference with deterministic reference and holdout evidence.

No trained industrial model is shipped. The caller supplies observations with
provenance, feature definitions, and a separate evaluation split. Predictions are
advisory, and cannot modify a CAD revision, qualify a solver, or release NC.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, IsolationForest
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, balanced_accuracy_score, log_loss
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from .core import require, number, integer, digest, clean


@dataclass(frozen=True)
class Layer:
    id: str
    task: str
    target: str
    features: tuple[str, ...]
    algorithms: tuple[str, ...]
    constraint: str


LAYERS = (
    Layer(
        "requirements",
        "classification",
        "requirement_family",
        ("geometry_complexity", "process_count", "tolerance_grade", "material_family_code"),
        ("forest", "logistic"),
        "review requirement mapping",
    ),
    Layer(
        "geometry",
        "classification",
        "feature_type",
        ("face_area_mm2", "curvature_inv_mm", "edge_count", "aspect_ratio", "surface_type_code"),
        ("forest", "logistic"),
        "validate exact B-rep independently",
    ),
    Layer(
        "assembly",
        "regression",
        "assembly_time_s",
        ("component_count", "fastener_count", "joint_count", "clearance_mm"),
        ("forest", "ridge"),
        "check rigid mates and interference",
    ),
    Layer(
        "materials",
        "classification",
        "material_family",
        ("density_kg_m3", "youngs_pa", "thermal_conductivity", "yield_pa"),
        ("forest", "logistic"),
        "use qualified material properties",
    ),
    Layer(
        "simulation",
        "regression",
        "quantity_of_interest",
        ("mesh_size_mm", "load", "temperature", "material_parameter", "geometry_parameter"),
        ("forest", "ridge"),
        "validate against independent physics solver",
    ),
    Layer(
        "solver_selection",
        "classification",
        "solver_family",
        ("dof", "nonlinearity_code", "mesh_quality", "condition_estimate", "time_dependence_code"),
        ("forest", "logistic"),
        "check applicability and convergence",
    ),
    Layer(
        "design_optimization",
        "regression",
        "objective_value",
        ("mass_kg", "volume_mm3", "stress_pa", "required_clearance_mm", "manufacturing_cost"),
        ("forest", "ridge"),
        "verify constraints on full model",
    ),
    Layer(
        "manufacturing",
        "regression",
        "cycle_time_s",
        ("toolpath_length_mm", "feed_mm_min", "spindle_rpm", "stock_volume_mm3", "operation_count"),
        ("forest", "ridge"),
        "verify NC and machine constraints",
    ),
    Layer(
        "tool_life",
        "regression",
        "tool_life_min",
        ("cut_speed_m_min", "feed_mm_rev", "depth_mm", "hardness", "tool_diameter_mm"),
        ("forest", "ridge"),
        "use qualified insert and cutting data",
    ),
    Layer(
        "process_quality",
        "classification",
        "defect_class",
        ("cut_force_n", "vibration_rms", "temperature_c", "feed_mm_min", "surface_roughness_um"),
        ("forest", "logistic"),
        "independent inspection evidence",
    ),
    Layer(
        "inspection",
        "regression",
        "deviation_mm",
        ("nominal_mm", "temperature_c", "probe_uncertainty_mm", "roughness_um"),
        ("forest", "ridge"),
        "measurement uncertainty and calibration",
    ),
    Layer(
        "maintenance",
        "regression",
        "remaining_life_h",
        ("runtime_h", "vibration_rms", "temperature_c", "load_fraction", "maintenance_count"),
        ("forest", "ridge"),
        "maintenance engineer approval",
    ),
    Layer(
        "scheduling",
        "regression",
        "completion_time_h",
        ("workload_h", "setup_count", "queue_length", "machine_availability", "batch_size"),
        ("forest", "ridge"),
        "hard resource constraints and schedule feasibility",
    ),
    Layer(
        "enterprise",
        "classification",
        "risk_class",
        ("supplier_delay_days", "quality_reject_rate", "revision_count", "inventory_days"),
        ("forest", "logistic"),
        "authorized planning and review",
    ),
)
BY_LAYER = {l.id: l for l in LAYERS}


def catalog():
    return [asdict(l) for l in LAYERS]


def _matrix(raw, columns, label, maxrows):
    require(isinstance(raw, list) and 1 <= len(raw) <= maxrows, f"{label} row budget")
    return np.asarray([[number(row[k], k, -1e18, 1e18) for k in columns] for row in raw], float)


def _split(n, groups, mode, seed, test_fraction):
    if mode == "chronological":
        cut = int((1 - test_fraction) * n)
        return np.arange(cut), np.arange(cut, n)
    if mode == "grouped":
        require(
            isinstance(groups, list) and len(groups) == n and len(set(groups)) >= 4,
            "Grouped holdout requires at least 4 independent groups",
        )
        return next(
            GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed).split(np.zeros(n), groups=groups)
        )
    require(mode == "random", "Unknown validation split")
    return train_test_split(np.arange(n), test_size=test_fraction, random_state=seed)


def predict(
    layer,
    observations,
    queries,
    provenance,
    consent=False,
    algorithm="forest",
    validation="grouped",
    groups=None,
    test_fraction=0.25,
    seed=17,
):
    require(layer in BY_LAYER, "Unknown intelligence layer")
    spec = BY_LAYER[layer]
    if consent is not True:
        return {"layer": layer, "status": "conventional_default", "used_ml": False, "promoted": False}
    require(isinstance(provenance, str) and len(provenance.strip()) >= 8, "Training-data provenance required")
    require(algorithm in spec.algorithms, "Algorithm not available for task")
    x = _matrix(observations, spec.features, "observations", 20000)
    q = _matrix(queries, spec.features, "queries", 2000)
    require(len(x) >= 24, "At least 24 observations required")
    seed = integer(seed, "seed", 0, 2**31 - 1)
    fraction = number(test_fraction, "holdout fraction", 0.15, 0.4)
    train, test = _split(len(x), groups, validation, seed, fraction)
    require(len(train) >= 12 and len(test) >= 4, "Insufficient independent train or test sample")
    out = {
        "layer": layer,
        "algorithm": algorithm,
        "target": spec.target,
        "training_rows": len(train),
        "holdout_rows": len(test),
        "validation": validation,
        "provenance": provenance,
        "data_sha256": digest(observations),
        "feature_schema": list(spec.features),
        "approval_constraint": spec.constraint,
        "used_ml": True,
        "promoted": False,
    }
    lo = x[train].min(axis=0)
    hi = x[train].max(axis=0)
    out_of_domain = np.any((q < lo) | (q > hi), axis=1)
    out["outside_training_bounds"] = out_of_domain.tolist()
    if spec.task == "regression":
        y = np.array([number(r[spec.target], spec.target, -1e18, 1e18) for r in observations])
        model = (
            RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=seed, n_jobs=1)
            if algorithm == "forest"
            else make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        )
        conventional = np.full(len(test), np.median(y[train]))
        model.fit(x[train], y[train])
        p = model.predict(x[test])
        pred = model.predict(q)
        residual = np.abs(y[test] - p)
        quantile = float(np.quantile(residual, 0.9, method="higher"))
        out.update(
            conventional_mae=float(mean_absolute_error(y[test], conventional)),
            holdout_mae=float(mean_absolute_error(y[test], p)),
            holdout_rmse=float(mean_squared_error(y[test], p) ** 0.5),
            predictions=[
                {
                    "estimate": float(v),
                    "empirical_error_band": [float(v - quantile), float(v + quantile)],
                    "out_of_domain": bool(ood),
                }
                for v, ood in zip(pred, out_of_domain)
            ],
            band_scope="holdout empirical absolute residual, not certified prediction interval",
        )
        out["beats_reference"] = out["holdout_mae"] < out["conventional_mae"]
    else:
        y = np.array([str(r[spec.target]) for r in observations])
        classes, counts = np.unique(y[train], return_counts=True)
        require(
            2 <= len(classes) <= 30 and set(y[test]) <= set(classes) and len(set(y[test])) >= 2,
            "Holdout must contain at least two classes represented in train",
        )
        model = (
            RandomForestClassifier(
                n_estimators=100, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=1
            )
            if algorithm == "forest"
            else make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
            )
        )
        model.fit(x[train], y[train])
        p = model.predict(x[test])
        pred = model.predict(q)
        probs = model.predict_proba(q)
        base = np.full(len(test), classes[np.argmax(counts)])
        out.update(
            conventional_balanced_accuracy=float(balanced_accuracy_score(y[test], base)),
            holdout_balanced_accuracy=float(balanced_accuracy_score(y[test], p)),
            holdout_log_loss=float(log_loss(y[test], model.predict_proba(x[test]), labels=model.classes_)),
            predictions=[
                {"candidate_class": str(v), "model_probability": float(pr.max()), "out_of_domain": bool(ood)}
                for v, pr, ood in zip(pred, probs, out_of_domain)
            ],
        )
        out["beats_reference"] = out["holdout_balanced_accuracy"] > out["conventional_balanced_accuracy"]
    out["status"] = (
        "advisory_candidate" if out["beats_reference"] and not out_of_domain.any() else "review_or_keep_conventional"
    )
    # Baseline here is a data-naive statistical comparator, not an incumbent engineering solver.
    out["reference_scope"] = (
        "training-only median or majority baseline; qualified physics/engineering comparison remains required"
    )
    return clean(out)


def anomaly(layer, observations, queries, provenance, consent=False, contamination=0.05):
    require(layer in BY_LAYER, "Unknown intelligence layer")
    spec = BY_LAYER[layer]
    if consent is not True:
        return {"status": "conventional_default", "used_ml": False}
    require(isinstance(provenance, str) and len(provenance.strip()) >= 8, "Provenance required")
    x = _matrix(observations, spec.features, "observations", 10000)
    q = _matrix(queries, spec.features, "queries", 1000)
    require(len(x) >= 30, "Minimum anomaly baseline size")
    model = IsolationForest(
        n_estimators=100, random_state=17, contamination=number(contamination, "contamination", 0.001, 0.4), n_jobs=1
    )
    model.fit(x)
    score = model.decision_function(q)
    return {
        "layer": layer,
        "used_ml": True,
        "promoted": False,
        "scores": score.tolist(),
        "flagged": (score < 0).tolist(),
        "data_sha256": digest(observations),
        "scope": "unsupervised advisory anomaly screening, not a defect disposition",
    }
