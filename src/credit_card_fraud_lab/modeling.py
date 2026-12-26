"""Leakage-free cross-validation pipelines for imbalanced fraud data.

Design notes
------------
- ``preprocess`` (StandardScaler on Time/Amount/TimeOfDay) is always the
  first pipeline step, so scaling fits strictly inside each CV fold on the
  training rows only; validation rows are never seen by the scaler.
- Resampling (``KMeansSMOTE`` + ``EditedNearestNeighbours``) uses
  ``imblearn.pipeline.Pipeline`` so ``fit_resample`` runs inside folds only.
- Every fold gets a fresh cloned estimator, so no state leaks between folds.

API notes (scikit-learn 1.10 / xgboost 3.4 / imbalanced-learn 0.14)
-------------------------------------------------------------------
- ``LogisticRegression`` uses ``alpha=1.0`` and ``l1_ratio=0.0``; the old
  ``C`` parameter is deprecated in 1.10 and must not be passed.
- ``XGBClassifier`` receives ``eval_metric="logloss"`` in the constructor
  (xgboost 3.x accepts it via ``**kwargs``); ``use_label_encoder`` is
  omitted (removed in xgboost 2.x+).
- ``EditedNearestNeighbours`` lives in ``imblearn.under_sampling`` in
  0.14.x, not ``imblearn.over_sampling``.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import KMeansSMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import EditedNearestNeighbours
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import DMatrix, XGBClassifier

from credit_card_fraud_lab.metrics import business_cost_curve, evaluate_at_threshold

DEFAULT_SCALE_CANDIDATES = ("Time", "Amount", "TimeOfDay")
RESAMPLING_MODES = ("none", "k_smoteenn")


def make_preprocessor(
    feature_columns,
    scale_candidates=DEFAULT_SCALE_CANDIDATES,
) -> ColumnTransformer:
    """StandardScaler on columns present in BOTH lists; passthrough for the rest.

    Safe when the raw ``Time`` column is absent (``drop_raw_time=True``):
    only the intersection of ``feature_columns`` and ``scale_candidates``
    is scaled, and everything else (V1-V28, TimeSin/TimeCos, ...) passes
    through untouched.
    """
    cols = list(feature_columns)
    scale_cols = [c for c in cols if c in scale_candidates]
    return ColumnTransformer(
        [("scaler", StandardScaler(), scale_cols)],
        remainder="passthrough",
    )


def build_model_registry(random_state: int = 42, n_jobs: int = 1) -> dict:
    """Fresh estimator instances for the four comparison models."""
    return {
        "logistic_regression": LogisticRegression(
            alpha=1.0,
            l1_ratio=0.0,
            max_iter=1000,
            random_state=random_state,
        ),
        "decision_tree": DecisionTreeClassifier(random_state=random_state),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=n_jobs,
        ),
        "xgboost": XGBClassifier(
            n_estimators=200,
            eval_metric="logloss",
            # Bounds leaf log-odds updates to prevent Newton-step overshoot
            # under extreme class imbalance (float32 logit underflow).
            max_delta_step=1,
            random_state=random_state,
            n_jobs=n_jobs,
        ),
    }


def build_pipeline(
    estimator,
    feature_columns,
    resampling: str = "none",
    random_state: int = 42,
    kmeans_smote_kwargs: dict | None = None,
    enn_kwargs: dict | None = None,
) -> ImbPipeline:
    """preprocess -> [smote -> enn] -> model, using imblearn's Pipeline.

    ``kmeans_smote_kwargs`` / ``enn_kwargs`` override the default resampling
    parameters (e.g. ``kmeans_estimator``, ``cluster_balance_threshold``,
    ``k_neighbors``, ``n_neighbors``); overrides are merged, never duplicated,
    so passing ``random_state`` there wins over the pipeline default.
    """
    if resampling not in RESAMPLING_MODES:
        raise ValueError(
            f"Unknown resampling mode {resampling!r}; expected one of {RESAMPLING_MODES}."
        )

    steps: list[tuple[str, object]] = [
        ("preprocess", make_preprocessor(feature_columns))
    ]
    if resampling == "k_smoteenn":
        smote_params = {"random_state": random_state}
        smote_params.update(kmeans_smote_kwargs or {})
        steps.append(("smote", KMeansSMOTE(**smote_params)))
        steps.append(("enn", EditedNearestNeighbours(**(enn_kwargs or {}))))
    steps.append(("model", estimator))
    return ImbPipeline(steps)


def run_cv_experiment(
    X: pd.DataFrame,
    y,
    model_name: str,
    estimator=None,
    resampling: str = "none",
    n_splits: int = 5,
    random_state: int = 42,
    threshold: float = 0.5,
    amounts=None,
    fp_cost: float = 10.0,
    fn_cost: float = 100.0,
    kmeans_smote_kwargs: dict | None = None,
    enn_kwargs: dict | None = None,
) -> dict:
    """Stratified K-fold CV with leak-free scaling and optional resampling.

    ``X`` must be a DataFrame (scale candidates are matched by column name).
    Each fold fits a fresh cloned pipeline on the training rows only; the
    returned ``oof_prob`` is the aligned out-of-fold probability for every
    row of ``y``. ``fold_metrics`` holds per-fold metrics at ``threshold``
    plus that fold's cost-optimal threshold/total cost; ``oof_summary`` and
    ``optimal_cost`` are the same quantities over the pooled OOF scores.
    """
    if not isinstance(X, pd.DataFrame):
        raise ValueError(
            "X must be a DataFrame so scale candidates can be matched by column name."
        )
    feature_columns = list(X.columns)
    y_arr = np.asarray(y)
    if not {0, 1}.issubset(set(np.unique(y_arr).tolist())):
        raise ValueError("y must contain both classes 0 and 1.")
    amounts_arr = None
    if amounts is not None:
        amounts_arr = np.asarray(amounts, dtype=float)
        if amounts_arr.shape != y_arr.shape:
            raise ValueError("amounts must have the same length as y.")

    if estimator is None:
        registry = build_model_registry(random_state=random_state)
        if model_name not in registry:
            raise ValueError(
                f"Unknown model_name {model_name!r}; available: {sorted(registry)}."
            )
        estimator = registry[model_name]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_prob = np.zeros(len(y_arr), dtype=float)
    fold_rows: list[dict] = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y_arr), start=1):
        pipe = build_pipeline(
            clone(estimator),
            feature_columns,
            resampling=resampling,
            random_state=random_state,
            kmeans_smote_kwargs=kmeans_smote_kwargs,
            enn_kwargs=enn_kwargs,
        )
        pipe.fit(X.iloc[tr_idx], y_arr[tr_idx])
        p_va = pipe.predict_proba(X.iloc[va_idx])[:, 1]
        oof_prob[va_idx] = p_va

        row = evaluate_at_threshold(y_arr[va_idx], p_va, threshold=threshold)
        _, fold_cost = business_cost_curve(
            y_arr[va_idx],
            p_va,
            fp_cost=fp_cost,
            fn_cost=fn_cost,
            amounts=amounts_arr[va_idx] if amounts_arr is not None else None,
        )
        fold_rows.append(
            {
                "fold": fold,
                "n_train": int(len(tr_idx)),
                "n_val": int(len(va_idx)),
                **row,
                "optimal_threshold": float(fold_cost["threshold"]),
                "total_cost": float(fold_cost["total_cost"]),
            }
        )

    oof_summary = evaluate_at_threshold(y_arr, oof_prob, threshold=threshold)
    _, optimal_cost = business_cost_curve(
        y_arr,
        oof_prob,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
        amounts=amounts_arr,
    )

    return {
        "model_name": model_name,
        "resampling": resampling,
        "oof_prob": oof_prob,
        "fold_metrics": pd.DataFrame(fold_rows),
        "oof_summary": oof_summary,
        "optimal_cost": optimal_cost,
    }


def compare_models(
    X: pd.DataFrame,
    y,
    models=None,
    resampling_modes=("none",),
    n_splits: int = 5,
    random_state: int = 42,
    n_jobs: int = 1,
    amounts=None,
    fp_cost: float = 10.0,
    fn_cost: float = 100.0,
    kmeans_smote_kwargs: dict | None = None,
    enn_kwargs: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Run ``run_cv_experiment`` over models x resampling modes.

    Returns ``(summary, results)``: ``summary`` is a DataFrame sorted by
    ``pr_auc`` descending with one row per (model, resampling) pair;
    ``results`` maps ``f"{model_name}__{resampling}"`` to the full result
    dict from ``run_cv_experiment``. ``n_jobs`` is forwarded to the model
    registry (RandomForest/XGBoost parallelism).
    """
    registry = build_model_registry(random_state=random_state, n_jobs=n_jobs)
    if models is None:
        models = tuple(registry)

    results: dict[str, dict] = {}
    rows: list[dict] = []
    for model_name in models:
        for mode in resampling_modes:
            res = run_cv_experiment(
                X,
                y,
                model_name,
                estimator=registry[model_name],
                resampling=mode,
                n_splits=n_splits,
                random_state=random_state,
                amounts=amounts,
                fp_cost=fp_cost,
                fn_cost=fn_cost,
                kmeans_smote_kwargs=kmeans_smote_kwargs,
                enn_kwargs=enn_kwargs,
            )
            results[f"{model_name}__{mode}"] = res
            rows.append(
                {
                    "model_name": model_name,
                    "resampling": mode,
                    **{
                        k: res["oof_summary"][k]
                        for k in ("precision", "recall", "f1", "roc_auc", "pr_auc")
                    },
                    "optimal_threshold": float(res["optimal_cost"]["threshold"]),
                    "total_cost": float(res["optimal_cost"]["total_cost"]),
                }
            )

    summary = (
        pd.DataFrame(rows)
        .sort_values("pr_auc", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    return summary, results


def build_extended_model_registry(
    random_state: int = 42, n_jobs: int = 1, scale_pos_weight: float = 1.0
) -> dict:
    """Original 4 comparison models plus three weighted/amount-only variants.

    Keeps ``build_model_registry`` intact (old tests/CLI assert exactly 4
    keys). New keys:
    - ``amount_only_lr``: LogisticRegression on the scaled Amount column only.
    - ``logistic_regression_balanced``: class_weight="balanced".
    - ``xgboost_weighted``: ``scale_pos_weight`` passed through (caller sets it
      from the fold's unresampled y_train when it matters).
    """
    registry = build_model_registry(random_state=random_state, n_jobs=n_jobs)
    registry["amount_only_lr"] = LogisticRegression(
        alpha=1.0,
        l1_ratio=0.0,
        max_iter=1000,
        random_state=random_state,
    )
    registry["logistic_regression_balanced"] = LogisticRegression(
        alpha=1.0,
        l1_ratio=0.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
    )
    registry["xgboost_weighted"] = XGBClassifier(
        n_estimators=200,
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        # Bounds leaf log-odds updates to prevent Newton-step overshoot
        # under extreme class imbalance (float32 logit underflow).
        max_delta_step=1,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    return registry


def build_estimator_pipeline(
    model_name: str,
    feature_columns,
    resampling: str = "none",
    random_state: int = 42,
    n_jobs: int = 1,
    y_train=None,
    kmeans_smote_kwargs: dict | None = None,
    enn_kwargs: dict | None = None,
) -> ImbPipeline:
    """Build a leak-free pipeline for any extended-registry model name.

    ``scale_pos_weight`` for ``xgboost_weighted`` is computed strictly from
    ``y_train`` (n_neg / max(n_pos, 1)) when provided; otherwise the registry
    default (1.0) is used. ``amount_only_lr`` selects ONLY the Amount column
    and rejects any resampling mode other than ``"none"``.
    """
    if y_train is not None:
        y_arr = np.asarray(y_train)
        n_pos = int(np.count_nonzero(y_arr == 1))
        n_neg = int(np.count_nonzero(y_arr == 0))
        scale_pos_weight = n_neg / max(n_pos, 1)
    else:
        scale_pos_weight = 1.0

    registry = build_extended_model_registry(
        random_state=random_state, n_jobs=n_jobs, scale_pos_weight=scale_pos_weight
    )
    if model_name not in registry:
        raise ValueError(
            f"Unknown model_name {model_name!r}; available: {sorted(registry)}."
        )

    cols = list(feature_columns)
    if model_name == "amount_only_lr":
        if resampling != "none":
            raise ValueError(
                "amount_only_lr does not support resampling; use resampling='none'."
            )
        cols = ["Amount"]

    steps: list[tuple[str, object]] = []
    if model_name == "amount_only_lr":
        steps.append(
            ("preprocess", ColumnTransformer([("scaler", StandardScaler(), ["Amount"])], remainder="drop"))
        )
    else:
        steps.append(("preprocess", make_preprocessor(cols)))

    if resampling == "k_smoteenn":
        smote_params = {"random_state": random_state}
        smote_params.update(kmeans_smote_kwargs or {})
        steps.append(("smote", KMeansSMOTE(**smote_params)))
        steps.append(("enn", EditedNearestNeighbours(**(enn_kwargs or {}))))
    steps.append(("model", clone(registry[model_name])))
    return ImbPipeline(steps)


def make_temporal_split(
    raw_time, cutoff_seconds: float = 36 * 3600
) -> tuple[np.ndarray, np.ndarray]:
    """Split row indices into train (``raw_time < cutoff``) and test (``>= cutoff``).

    Raises ``ValueError`` if either partition would be empty, so a degenerate
    cutoff never yields a silently-empty side.
    """
    t = np.asarray(raw_time, dtype=float)
    train_idx = np.nonzero(t < cutoff_seconds)[0]
    test_idx = np.nonzero(t >= cutoff_seconds)[0]
    if train_idx.size == 0:
        raise ValueError("Temporal split produced an empty training partition.")
    if test_idx.size == 0:
        raise ValueError("Temporal split produced an empty test partition.")
    return train_idx, test_idx


def fit_and_predict_calibrated(
    estimator,
    X_train,
    y_train,
    X_eval,
    method: str = "sigmoid",
    cv: int = 3,
) -> np.ndarray:
    """Wrap ``estimator`` in ``CalibratedClassifierCV`` fit ONLY on train rows.

    ``method`` must be ``"sigmoid"`` or ``"isotonic"``; ``cv=3`` fits the
    calibrator strictly inside the training data (never on ``X_eval``).
    Returns positive-class probabilities on ``X_eval``.
    """
    if method not in ("sigmoid", "isotonic"):
        raise ValueError(f"method must be 'sigmoid' or 'isotonic'; got {method!r}.")
    cal = CalibratedClassifierCV(estimator, method=method, cv=cv)
    cal.fit(X_train, y_train)
    return cal.predict_proba(X_eval)[:, 1]


def compute_xgb_treeshap(
    fitted_xgb_estimator,
    X_transformed,
    feature_names,
    max_rows: int = 2000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Native TreeSHAP via ``booster.predict(dm, pred_contribs=True)``.

    Subsamples deterministically up to ``max_rows``, drops the trailing bias
    column, and returns a DataFrame sorted by ``mean_abs_shap`` descending
    with columns ``["feature", "mean_abs_shap", "mean_shap"]``. No ``shap``
    dependency is added.
    """
    names = list(feature_names)
    X = np.asarray(X_transformed, dtype=float)
    n = X.shape[0]
    if n > max_rows:
        rng = np.random.default_rng(random_state)
        sub_idx = rng.choice(n, size=max_rows, replace=False)
        X_sub = X[sub_idx]
    else:
        X_sub = X

    dm = DMatrix(X_sub, feature_names=names)
    contribs = fitted_xgb_estimator.get_booster().predict(dm, pred_contribs=True)
    expected = (X_sub.shape[0], len(names) + 1)
    if contribs.shape != expected:
        raise ValueError(f"TreeSHAP contribs shape {contribs.shape} != {expected}.")

    shap = contribs[:, :-1]  # drop the bias column
    df = pd.DataFrame(
        {
            "feature": names,
            "mean_abs_shap": np.abs(shap).mean(axis=0),
            "mean_shap": shap.mean(axis=0),
        }
    )
    return df.sort_values("mean_abs_shap", ascending=False, kind="stable").reset_index(
        drop=True
    )


def run_cv_suite_cached(
    X: pd.DataFrame,
    y,
    models=None,
    resampling_modes=("none", "k_smoteenn"),
    n_splits: int = 5,
    random_state: int = 42,
    n_jobs: int = 1,
    kmeans_smote_kwargs: dict | None = None,
    enn_kwargs: dict | None = None,
    progress_fn=None,
) -> tuple[pd.DataFrame, dict]:
    """CV over models x resampling with resampling fit ONCE per fold.

    StratifiedKFold splits are precomputed once. For each fold and each
    ``k_smoteenn`` mode, the preprocessor + KMeansSMOTE + ENN are fit a single
    time on ``X.iloc[train_idx]`` / ``y_train_int`` and the resulting
    ``(X_tr_res, y_tr_res, X_val_scaled)`` arrays are reused across every model
    in that fold (validation rows are transformed but never resampled). This
    cuts runtime several-fold versus refitting resampling per model.

    ``amount_only_lr`` slices only the Amount column and skips resampling.
    ``xgboost_weighted`` gets ``scale_pos_weight`` from that fold's unresampled
    ``y_train``. Returns ``(summary, results)``: ``summary`` is sorted by
    ``pr_auc`` descending; ``results`` maps ``f"{model}__{mode}"`` to a dict
    with ``oof_prob``, ``fold_ids``, ``fold_metrics``, ``oof_summary``, and
    ``elapsed_seconds``.
    """
    if not isinstance(X, pd.DataFrame):
        raise ValueError(
            "X must be a DataFrame so scale candidates can be matched by column name."
        )
    feature_columns = list(X.columns)
    y_arr = np.asarray(y)
    if not {0, 1}.issubset(set(np.unique(y_arr).tolist())):
        raise ValueError("y must contain both classes 0 and 1.")
    y_int = y_arr.astype(int)
    n_rows = len(y_arr)

    registry = build_extended_model_registry(random_state=random_state, n_jobs=n_jobs)
    if models is None:
        models = tuple(registry)
    for name in models:
        if name not in registry:
            raise ValueError(
                f"Unknown model_name {name!r}; available: {sorted(registry)}."
            )
    for mode in resampling_modes:
        if mode not in RESAMPLING_MODES:
            raise ValueError(
                f"Unknown resampling mode {mode!r}; expected one of {RESAMPLING_MODES}."
            )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(skf.split(X, y_arr))

    fold_ids = np.full(n_rows, -1, dtype=int)
    for k, (_, va_idx) in enumerate(splits):
        fold_ids[va_idx] = k

    # Precompute per-fold arrays ONCE per resampling mode (resampling on train only).
    resample_cache: dict[str, list] = {}
    for mode in resampling_modes:
        fold_arrays = []
        for tr_idx, va_idx in splits:
            X_tr_raw = X.iloc[tr_idx]
            X_val_raw = X.iloc[va_idx]
            y_tr = y_int[tr_idx]
            pre = make_preprocessor(feature_columns).fit(X_tr_raw)
            X_tr_s = pre.transform(X_tr_raw)
            X_val_s = pre.transform(X_val_raw)
            if mode == "k_smoteenn":
                smote_params = {"random_state": random_state}
                smote_params.update(kmeans_smote_kwargs or {})
                smote = KMeansSMOTE(**smote_params)
                X_res, y_res = smote.fit_resample(X_tr_s, y_tr)
                enn = EditedNearestNeighbours(**(enn_kwargs or {}))
                X_res, y_res = enn.fit_resample(X_res, y_res)
                y_res = np.asarray(y_res, dtype=np.int64)
                fold_arrays.append((X_res, y_res, X_val_s))
            else:
                fold_arrays.append((X_tr_s, y_tr, X_val_s))
        resample_cache[mode] = fold_arrays

    # Amount-only arrays (no resampling), built once per fold.
    amount_cache = []
    for tr_idx, va_idx in splits:
        amt_pre = ColumnTransformer(
            [("scaler", StandardScaler(), ["Amount"])], remainder="drop"
        )
        X_tr_amt = amt_pre.fit_transform(X.iloc[tr_idx][["Amount"]])
        X_val_amt = amt_pre.transform(X.iloc[va_idx][["Amount"]])
        amount_cache.append((X_tr_amt, y_int[tr_idx], X_val_amt))

    results: dict[str, dict] = {}
    rows: list[dict] = []
    t_start = time.perf_counter()

    for model_name in models:
        for mode in resampling_modes:
            oof_prob = np.zeros(n_rows, dtype=float)
            fold_metric_rows: list[dict] = []
            t_model = time.perf_counter()
            for k, (tr_idx, va_idx) in enumerate(splits):
                if model_name == "amount_only_lr":
                    X_tr, y_tr_fit, X_val = amount_cache[k]
                else:
                    X_tr, y_tr_fit, X_val = resample_cache[mode][k]

                est = clone(registry[model_name])
                if model_name == "xgboost_weighted":
                    y_tr_fold = y_int[tr_idx]
                    n_pos = int(np.count_nonzero(y_tr_fold == 1))
                    n_neg = int(np.count_nonzero(y_tr_fold == 0))
                    est.set_params(scale_pos_weight=n_neg / max(n_pos, 1))

                est.fit(X_tr, y_tr_fit)
                p_val = est.predict_proba(X_val)[:, 1]
                oof_prob[va_idx] = p_val

                y_val = y_int[va_idx]
                m = evaluate_at_threshold(y_val, p_val, threshold=0.5)
                fold_metric_rows.append(
                    {
                        "fold": k,
                        "n_val": int(len(va_idx)),
                        "threshold": m["threshold"],
                        "precision": m["precision"],
                        "recall": m["recall"],
                        "f1": m["f1"],
                        "roc_auc": m["roc_auc"],
                        "pr_auc": m["pr_auc"],
                        "brier": float(brier_score_loss(y_val, p_val)),
                    }
                )
                if progress_fn is not None:
                    progress_fn(
                        f"{model_name}__{mode} fold {k + 1}/{len(splits)} "
                        f"elapsed {time.perf_counter() - t_start:.1f}s"
                    )

            oof_summary = evaluate_at_threshold(y_arr, oof_prob, threshold=0.5)
            oof_summary["brier"] = float(brier_score_loss(y_arr, oof_prob))
            elapsed = time.perf_counter() - t_model

            results[f"{model_name}__{mode}"] = {
                "model_name": model_name,
                "resampling": mode,
                "oof_prob": oof_prob,
                "fold_ids": fold_ids,
                "fold_metrics": pd.DataFrame(fold_metric_rows),
                "oof_summary": oof_summary,
                "elapsed_seconds": elapsed,
            }
            rows.append(
                {
                    "model_name": model_name,
                    "resampling": mode,
                    "pr_auc": oof_summary["pr_auc"],
                    "roc_auc": oof_summary["roc_auc"],
                    "brier": oof_summary["brier"],
                    "precision": oof_summary["precision"],
                    "recall": oof_summary["recall"],
                    "f1": oof_summary["f1"],
                    "elapsed_seconds": elapsed,
                }
            )

    summary = (
        pd.DataFrame(rows)
        .sort_values("pr_auc", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    return summary, results