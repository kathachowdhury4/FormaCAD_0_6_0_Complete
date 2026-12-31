"""Engineering regression model comparison with separate training and validation groups."""

from __future__ import annotations
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from .core import require, number, digest, clean
from .intelligence import BY_LAYER


def regression(payload, algorithm="core_linear"):
    """Core least squares or a bounded candidate on the identical training data.

    Independent-group validation data are never used for fitting. Multiple
    candidates can be ranked against this set, so a separate reviewer-signed
    final reference is required before adoption; this is not automatic MLOps.
    """
    layer = payload["layer"]
    require(layer in BY_LAYER and BY_LAYER[layer].task == "regression", "Regression engineering layer required")
    spec = BY_LAYER[layer]
    train = payload["training"]
    test = payload["validation"]
    queries = payload["queries"]
    require(
        isinstance(train, list)
        and 24 <= len(train) <= 10000
        and isinstance(test, list)
        and 8 <= len(test) <= 5000
        and isinstance(queries, list)
        and 1 <= len(queries) <= 1000,
        "Training, validation or query budget",
    )
    require(
        isinstance(payload.get("training_provenance"), str)
        and len(payload["training_provenance"].strip()) >= 10
        and isinstance(payload.get("validation_provenance"), str)
        and len(payload["validation_provenance"].strip()) >= 10,
        "Separate data provenance required",
    )

    def dataset(rows):
        ids = []
        groups = []
        x = []
        y = []
        for row in rows:
            ident = row["id"]
            group = row["group"]
            require(
                isinstance(ident, str) and isinstance(group, str) and ident and group,
                "Observation and group identifiers required",
            )
            ids.append(ident)
            groups.append(group)
            x.append([number(row[k], k, -1e12, 1e12) for k in spec.features])
            y.append(number(row[spec.target], spec.target, -1e12, 1e12))
        require(len(ids) == len(set(ids)), "Duplicate observation IDs")
        return set(ids), set(groups), np.array(x), np.array(y)

    train_ids, train_groups, x, y = dataset(train)
    test_ids, test_groups, t, z = dataset(test)
    require(
        not (train_ids & test_ids)
        and not (train_groups & test_groups)
        and len(train_groups) >= 2
        and len(test_groups) >= 2,
        "Training and validation groups must be independent",
    )
    # Also reject exact duplicate feature/label records across splits even if renamed.
    require(
        not ({tuple(row) for row in np.column_stack((x, y))} & {tuple(row) for row in np.column_stack((t, z))}),
        "Duplicated observations across training and validation",
    )
    q = np.asarray([[number(row[k], k, -1e12, 1e12) for k in spec.features] for row in queries])
    if algorithm == "core_linear":
        model = make_pipeline(StandardScaler(), LinearRegression())
    elif algorithm == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=0.1))
    elif algorithm == "quadratic_ridge":
        model = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge(alpha=0.001))
    elif algorithm == "forest":
        model = RandomForestRegressor(n_estimators=120, min_samples_leaf=2, random_state=17, n_jobs=1)
    else:
        raise ValueError("Unregistered learning algorithm")
    model.fit(x, y)
    p = model.predict(t)
    prediction = model.predict(q)
    delta = p - z
    low = x.min(0)
    high = x.max(0)
    ood = np.any((q < low) | (q > high), axis=1)
    validation_ood = np.any((t < low) | (t > high), axis=1)
    return clean(
        {
            "algorithm": algorithm,
            "layer": layer,
            "feature_schema": list(spec.features),
            "target": spec.target,
            "training_sha256": digest(train),
            "validation_sha256": digest(test),
            "validation_predictions": p,
            "validation_targets": z,
            "validation_mae": float(np.mean(abs(delta))),
            "validation_max_error": float(np.max(abs(delta))),
            "query_predictions": prediction,
            "query_out_of_domain": ood,
            "validation_out_of_domain": validation_ood,
            "qualified": False,
            "scope": "fixed independent-group validation, no production deployment or extrapolation approval",
        }
    )
