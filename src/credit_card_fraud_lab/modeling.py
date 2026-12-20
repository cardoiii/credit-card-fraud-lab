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

import numpy as np
import pandas as pd
from imblearn.over_sampling import KMeansSMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import EditedNearestNeighbours
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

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