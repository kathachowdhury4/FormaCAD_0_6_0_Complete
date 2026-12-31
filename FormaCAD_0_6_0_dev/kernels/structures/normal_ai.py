"""Customer-data ML screening. No fitted model is trusted as a structural solver."""

import typing as _sl_typing

from importlib.util import find_spec
import numpy as np
from sklearn import (
    linear_model as lm,
    tree,
    ensemble,
    svm,
    neighbors,
    naive_bayes,
    neural_network,
    cluster,
    mixture,
    decomposition,
    gaussian_process,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    silhouette_score,
)
from kernels.structures.schema import require, integer, index_hash
from kernels.structures.engine import plain


# Each identifier resolves to a real estimator, never an alias to a different algorithm.
def estimators(seed: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return {
        "linear_regression": ("regression", lm.LinearRegression()),
        "multiple_regression": ("regression", lm.LinearRegression()),
        "polynomial_regression": (
            "regression",
            make_pipeline(PolynomialFeatures(2, include_bias=False), lm.Ridge(alpha=1e-5)),
        ),
        "ridge": ("regression", lm.Ridge()),
        "lasso": ("regression", lm.Lasso(alpha=0.001, max_iter=3000)),
        "elastic_net": ("regression", lm.ElasticNet(alpha=0.001, max_iter=3000)),
        "logistic": ("classification", lm.LogisticRegression(max_iter=500)),
        "decision_tree": ("classification", tree.DecisionTreeClassifier(max_depth=6, random_state=seed)),
        "random_forest": (
            "regression",
            ensemble.RandomForestRegressor(n_estimators=64, random_state=seed, n_jobs=1),
        ),
        "svm": ("classification", svm.SVC()),
        "svr": ("regression", svm.SVR()),
        "knn": ("classification", neighbors.KNeighborsClassifier(n_neighbors=3)),
        "naive_bayes": ("classification", naive_bayes.GaussianNB()),
        "gaussian_process": (
            "regression",
            gaussian_process.GaussianProcessRegressor(alpha=1e-5, normalize_y=True, optimizer=None),
        ),
        "bayesian_regression": ("regression", lm.BayesianRidge()),
        "ann": (
            "regression",
            neural_network.MLPRegressor(hidden_layer_sizes=(32,), max_iter=500, random_state=seed),
        ),
        "mlp": (
            "regression",
            neural_network.MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=500, random_state=seed),
        ),
        "isolation_forest": (
            "anomaly",
            ensemble.IsolationForest(n_estimators=80, random_state=seed, n_jobs=1),
        ),
        "one_class_svm": ("anomaly", svm.OneClassSVM(nu=0.1)),
        "kmeans": ("cluster", cluster.KMeans(n_clusters=3, n_init=10, random_state=seed)),
        "dbscan": ("cluster", cluster.DBSCAN(eps=0.5, min_samples=3)),
        "hierarchical": ("cluster", cluster.AgglomerativeClustering(n_clusters=3)),
        "gaussian_mixture": (
            "cluster",
            mixture.GaussianMixture(n_components=3, random_state=seed, reg_covar=1e-5),
        ),
        "pca": ("transform", decomposition.PCA(n_components=2)),
        "ica": (
            "transform",
            decomposition.FastICA(n_components=2, random_state=seed, max_iter=500, whiten="unit-variance"),
        ),
        "ensemble": (
            "regression",
            ensemble.VotingRegressor(
                [
                    ("ridge", lm.Ridge()),
                    ("forest", ensemble.RandomForestRegressor(n_estimators=32, random_state=seed, n_jobs=1)),
                    ("svr", svm.SVR()),
                ]
            ),
        ),
    }


def _external(name: "_sl_typing.Any", seed: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
    if name == "xgboost":
        from xgboost import XGBRegressor

        return "regression", XGBRegressor(n_estimators=60, max_depth=3, n_jobs=1, random_state=seed, verbosity=0)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return "regression", LGBMRegressor(n_estimators=60, n_jobs=1, random_state=seed, verbosity=-1)
    if name == "catboost":
        from catboost import CatBoostClassifier

        return "classification", CatBoostClassifier(
            iterations=60, depth=4, thread_count=1, random_seed=seed, verbose=False, allow_writing_files=False
        )
    raise ValueError("Unsupported optional estimator")


def matrix(x: "_sl_typing.Any", name: "_sl_typing.Any", max_rows: "int | float" = 3000) -> "_sl_typing.Any":
    a = np.asarray(x, dtype=float)
    require(
        a.ndim == 2 and 1 <= a.shape[0] <= max_rows and 1 <= a.shape[1] <= 64 and np.all(np.isfinite(a)),
        name + " must be a finite numeric matrix of bounded size",
    )
    return a


def ai_fit(
    algorithm: "_sl_typing.Any",
    features: "_sl_typing.Any",
    targets: "_sl_typing.Any" = None,
    query: "_sl_typing.Any" = None,
    seed: "int" = 42,
    source: "str" = "Customer supplied dataset",
    holdout_fraction: "int | float" = 0.25,
) -> "_sl_typing.Any":
    seed = integer(seed, "seed", 0, 2**31 - 1)
    require(isinstance(source, str) and 1 <= len(source) <= 300, "Dataset provenance required")
    x = matrix(features, "features")
    q = None if query is None else matrix(query, "query", 500)
    require(
        len(x) >= 16 and (q is None or q.shape[1] == x.shape[1]),
        "At least 16 rows and matching query width required",
    )
    require(0.15 <= holdout_fraction <= 0.4, "Holdout fraction .15 to .4")
    d = estimators(seed)
    if algorithm in d:
        task, model = d[algorithm]
    else:
        require(
            algorithm in ("xgboost", "lightgbm", "catboost") and find_spec(algorithm) is not None,
            "Estimator unavailable: install optional dependency or choose a supported algorithm",
        )
        task, model = _external(algorithm, seed)
    require(
        algorithm != "linear_regression" or x.shape[1] == 1,
        "Linear regression accepts one feature; select multiple_regression for multiple features",
    )
    require(
        algorithm != "multiple_regression" or x.shape[1] >= 2,
        "Multiple regression requires multiple features",
    )
    require(algorithm != "gaussian_process" or len(x) <= 500, "GP training limited to 500 rows")
    require(algorithm != "polynomial_regression" or x.shape[1] <= 16, "Polynomial feature budget")
    require(task != "transform" or x.shape[1] >= 2, "Two features required for this transform")
    result = {
        "algorithm": algorithm,
        "task": task,
        "data_sha256": index_hash({"features": features, "targets": targets}),
        "source": source,
        "advisory_only": True,
        "model_updated": False,
    }
    if task in ("regression", "classification"):
        y = np.asarray(targets, dtype=float)
        require(
            y.ndim == 1 and len(y) == len(x) and np.all(np.isfinite(y)),
            "Finite one-dimensional numeric labels required",
        )
        if task == "classification":
            classes, counts = np.unique(y, return_counts=True)
            require(
                2 <= len(classes) <= 20 and min(counts) >= 4 and np.ceil(len(x) * holdout_fraction) >= len(classes),
                "Each class requires enough observations for a stratified split",
            )
        train, test = train_test_split(
            np.arange(len(x)),
            test_size=holdout_fraction,
            random_state=seed,
            stratify=y if task == "classification" else None,
        )
        pipe = make_pipeline(StandardScaler(), model)
        pipe.fit(x[train], y[train])
        p = pipe.predict(x[test])
        if task == "regression":
            metrics = {
                "mae": mean_absolute_error(y[test], p),
                "rmse": np.sqrt(mean_squared_error(y[test], p)),
                "r2": r2_score(y[test], p),
                "mean_baseline_rmse": np.sqrt(np.mean((y[test] - np.mean(y[train])) ** 2)),
            }
        else:
            metrics = {
                "accuracy": accuracy_score(y[test], p),
                "balanced_accuracy": balanced_accuracy_score(y[test], p),
                "confusion_matrix": confusion_matrix(y[test], p, labels=classes),
                "classes": classes,
                "majority_baseline_accuracy": np.mean(
                    y[test]
                    == np.unique(y[train], return_counts=True)[0][np.argmax(np.unique(y[train], return_counts=True)[1])]
                ),
            }
        result.update(
            train_count=len(train),
            holdout_count=len(test),
            holdout_indices=test,
            holdout_actual=y[test],
            holdout_prediction=p,
            metrics=metrics,
            query_prediction=None if q is None else pipe.predict(q),
        )
        if algorithm in ("gaussian_process", "bayesian_regression") and q is not None:
            _, std = model.predict(pipe[0].transform(q), return_std=True)
            result["query_predictive_std"] = std
    else:
        scale = StandardScaler().fit(x)
        z = scale.transform(x)
        require(targets is None, "Unsupervised operation does not accept labels")
        if task == "transform":
            result.update(
                transformed=model.fit_transform(z),
                query_transformed=None if q is None else model.transform(scale.transform(q)),
            )
        elif task == "anomaly":
            model.fit(z)
            result.update(
                labels=model.predict(z),
                scores=model.decision_function(z),
                query_labels=None if q is None else model.predict(scale.transform(q)),
                query_scores=None if q is None else model.decision_function(scale.transform(q)),
            )
        else:
            require(
                q is None or hasattr(model, "predict"),
                "This clustering algorithm has no out-of-sample prediction",
            )
            labels = model.fit_predict(z)
            valid = labels >= 0
            nc = len(np.unique(labels[valid]))
            result.update(
                labels=labels,
                clusters=nc,
                silhouette=silhouette_score(z[valid], labels[valid]) if 1 < nc < sum(valid) else None,
                query_labels=None if q is None else model.predict(scale.transform(q)),
            )
        result["metrics_scope"] = "In-sample exploratory outputs; no independent accuracy claim"
    return plain(result)


def active_learning(
    features: "_sl_typing.Any",
    targets: "_sl_typing.Any",
    pool: "_sl_typing.Any",
    batch: "int" = 3,
    seed: "int | float" = 42,
) -> "_sl_typing.Any":
    """GP uncertainty sampling; returns indices for customer labelling, not fabricated labels."""
    x = matrix(features, "features", 500)
    q = matrix(pool, "candidate pool", 500)
    y = np.asarray(targets, dtype=float)
    require(
        len(x) >= 4 and y.shape == (len(x),) and np.all(np.isfinite(y)) and x.shape[1] == q.shape[1],
        "Training/pool shape",
    )
    batch = integer(batch, "batch", 1, len(q))
    s = StandardScaler().fit(x)
    g = gaussian_process.GaussianProcessRegressor(alpha=1e-5, normalize_y=True, optimizer=None, random_state=seed).fit(
        s.transform(x), y
    )
    p, std = g.predict(s.transform(q), return_std=True)
    ids = np.argsort(-std, kind="stable")[:batch]
    return plain(
        {
            "selected_indices": ids,
            "predicted_mean": p[ids],
            "predictive_std": std[ids],
            "requires_customer_labels": True,
        }
    )


def som(
    features: "_sl_typing.Any", rows: "int" = 3, cols: "int" = 3, epochs: "int" = 30, seed: "int | float" = 42
) -> "_sl_typing.Any":
    x = matrix(features, "features", 1000)
    rows = integer(rows, "rows", 2, 12)
    cols = integer(cols, "cols", 2, 12)
    epochs = integer(epochs, "epochs", 1, 100)
    rng = np.random.default_rng(seed)
    s = StandardScaler().fit(x)
    z = s.transform(x)
    w = z[rng.integers(len(z), size=rows * cols)].copy()
    p = np.indices((rows, cols)).reshape(2, -1).T
    for ep in range(epochs):
        a = 0.5 * (0.1 ** (ep / max(1, epochs - 1)))
        sigma = max(0.5, max(rows, cols) / 2 * (0.15 ** (ep / max(1, epochs - 1))))
        for v in z[rng.permutation(len(z))]:
            i = np.argmin(np.sum((w - v) ** 2, axis=1))
            h = np.exp(-np.sum((p - p[i]) ** 2, axis=1) / (2 * sigma * sigma))
            w += a * h[:, None] * (v - w)
    dist = np.linalg.norm(z[:, None, :] - w[None, :, :], axis=2)
    best = np.argmin(dist, axis=1)
    return plain(
        {
            "best_matching_units": p[best],
            "prototypes": s.inverse_transform(w),
            "mean_quantization_error_standardized": np.mean(dist[np.arange(len(z)), best]),
            "advisory_only": True,
        }
    )


def transfer_learning(
    source_features: "_sl_typing.Any",
    source_targets: "_sl_typing.Any",
    target_features: "_sl_typing.Any",
    target_targets: "_sl_typing.Any",
    query: "_sl_typing.Any",
    seed: "int | float" = 42,
) -> "_sl_typing.Any":
    """Source-pretrained MLP fine-tuned on a distinct target split; compare cold start."""
    sx = matrix(source_features, "source data")
    tx = matrix(target_features, "target data")
    q = matrix(query, "query", 500)
    sy = np.asarray(source_targets, float)
    ty = np.asarray(target_targets, float)
    require(
        len(sx) >= 16
        and len(tx) >= 16
        and sx.shape[1] == tx.shape[1] == q.shape[1]
        and sy.shape == (len(sx),)
        and ty.shape == (len(tx),)
        and np.isfinite(sy).all()
        and np.isfinite(ty).all(),
        "Aligned labelled source and target datasets",
    )
    tr, te = train_test_split(np.arange(len(tx)), test_size=0.25, random_state=seed)
    require(not {tuple(v) for v in sx} & {tuple(v) for v in tx[te]}, "Source duplicates target holdout features")
    sc = StandardScaler().fit(np.vstack([sx, tx[tr]]))
    base = neural_network.MLPRegressor(hidden_layer_sizes=(32, 16), warm_start=True, max_iter=200, random_state=seed)
    base.fit(sc.transform(sx), sy)
    base.fit(sc.transform(tx[tr]), ty[tr])
    cold = neural_network.MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=200, random_state=seed).fit(
        sc.transform(tx[tr]), ty[tr]
    )
    a = base.predict(sc.transform(tx[te]))
    b = cold.predict(sc.transform(tx[te]))
    return plain(
        {
            "target_holdout_indices": te,
            "transfer_rmse": np.sqrt(np.mean((a - ty[te]) ** 2)),
            "cold_start_rmse": np.sqrt(np.mean((b - ty[te]) ** 2)),
            "query_prediction": base.predict(sc.transform(q)),
            "advisory_only": True,
        }
    )
