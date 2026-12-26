"""Run the fraud model comparison experiment and export compact artifacts.

Usage examples::

    uv run python scripts/run_experiments.py --quick
    uv run python scripts/run_experiments.py --models xgboost --modes none
    uv run python scripts/run_experiments.py --sample-rows 50000
    uv run python scripts/run_experiments.py --temporal-cutoff-hours 48 --skip-shap

Outputs (Git-safe: JSON/CSV only, no pickles, no full OOF dumps):

Tier 1 (column-compatible with notebooks/fraud_explorer.py):

- ``artifacts/eda_summary.json``        compact EDA over the clean dataset
- ``artifacts/experiment_meta.json``    CLI config, counts, runtime, versions, stage notes
- ``artifacts/model_comparison.csv``    summary sorted by pr_auc + fold mean/std + optimal threshold
- ``artifacts/fold_metrics.csv``        per-fold rows for every model x mode
- ``artifacts/pr_curves.csv``           PR curve points (<=500 per model_key)
- ``artifacts/threshold_grids.csv``     per-model hybrid threshold grid with amount sums

Tier 2 (v2 fintech rigor):

- ``artifacts/temporal_comparison.csv`` out-of-time train/test comparison per model
- ``artifacts/calibration_curves.csv``  reliability tables (raw/sigmoid/isotonic)
- ``artifacts/drift_report.csv``        per-column PSI/KS drift around the cutoff
- ``artifacts/day1_vs_day2_drift.csv``  balanced-cycle (24h split) PSI/KS drift
- ``artifacts/oos_thresholds.csv``      out-of-fold threshold transfer per fold
- ``artifacts/feature_importance.csv``  native TreeSHAP importances for xgboost variants

Temporal thresholds are selected out-of-fold: an inner ``StratifiedKFold``
(``--temporal-inner-splits``, default 3 / 2 under ``--quick``) inside the train
side produces OOF probabilities, and the payments P&L optimum on those is
applied unchanged to the test side.

Local cache (gitignored ``data/processed/``): ``--cache-out`` writes an OOF
prediction cache (``.npz``) after the temporal loop so ``--rebuild-thresholds-from-cache``
regenerates ``threshold_grids.csv`` in seconds without retraining. The cache
holds ``oof_prob__*`` (CV suite) plus ``temporal_inner_oof__*`` /
``temporal_test_prob__*`` arrays. Skipped under ``--quick``; pass
``--cache-out none`` to disable.

Skipped stages (``--skip-*``) produce no file. Every stage failure is recorded
in ``experiment_meta.json`` under ``failures`` and forces exit code 1; a fatal
CV-suite failure writes meta only and exits 1 without the model artifacts.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from credit_card_fraud_lab.data import (
    drop_duplicates,
    engineer_time,
    load_data,
    schema_report,
    split_features_target,
)
from credit_card_fraud_lab.drift import compute_drift_report
from credit_card_fraud_lab.metrics import (
    build_hybrid_thresholds,
    business_cost_curve,
    calibration_summary,
    evaluate_at_threshold,
    evaluate_oof_threshold_transfer,
    payments_cost_curve,
    pr_curve_points,
    threshold_grid,
)
from credit_card_fraud_lab.modeling import (
    RESAMPLING_MODES,
    build_estimator_pipeline,
    build_extended_model_registry,
    compute_xgb_treeshap,
    fit_and_predict_calibrated,
    make_temporal_split,
    run_cv_suite_cached,
)

PR_CURVE_MAX_POINTS = 500
FP_COST = 10.0  # false-positive review cost used by business_cost_curve
FN_COST = 100.0  # fixed missed-fraud cost used only when amounts are absent
DRIFT_N_BINS = 10
PSI_THRESHOLDS = {"stable": "<0.10", "moderate": "0.10-0.25", "significant": ">=0.25"}
SHAP_CAVEAT = (
    "V1-V28 are anonymized PCA components; TreeSHAP attributions are "
    "diagnostic only and must not be used as customer-facing adverse-action reasons."
)


def log(message: str) -> None:
    """Print a timestamped progress line (compact counts only)."""
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-path", default="data/raw/creditcard.csv")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument(
        "--n-splits",
        type=int,
        default=None,
        help="CV folds (default 5; 2 under --quick)",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="forwarded to RandomForest, XGBoost, and EditedNearestNeighbours",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="comma-separated subset of the extended registry (default: all 7)",
    )
    parser.add_argument("--modes", default=None, help="comma-separated none,k_smoteenn subset")
    parser.add_argument(
        "--drop-raw-time",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="drop the raw Time column (use --no-drop-raw-time to keep it)",
    )
    parser.add_argument(
        "--add-cyclical",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="add TimeSin/TimeCos alongside TimeOfDay",
    )
    parser.add_argument("--kmeans-clusters", type=int, default=20)
    parser.add_argument("--cluster-balance-threshold", type=float, default=0.005)
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=None,
        help="stratified subsample for quick smoke tests only (10000 under --quick)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="convenience: n_splits=2, sample_rows=10000, modes=none,k_smoteenn, calibration cv=2",
    )
    # --- Tier 2 flags -------------------------------------------------------
    parser.add_argument(
        "--temporal-cutoff-hours",
        type=float,
        default=36.0,
        help="raw-Time seconds / 3600 split point for temporal and drift stages",
    )
    parser.add_argument(
        "--temporal-inner-splits",
        type=int,
        default=None,
        help="inner CV folds for out-of-fold temporal threshold selection "
        "(default 3; 2 under --quick)",
    )
    parser.add_argument("--review-cost", type=float, default=10.0)
    parser.add_argument("--chargeback-fee", type=float, default=20.0)
    parser.add_argument("--decline-cost", type=float, default=5.0)
    parser.add_argument("--shap-max-rows", type=int, default=2000)
    parser.add_argument("--skip-temporal", action="store_true")
    parser.add_argument("--skip-calibration", action="store_true")
    parser.add_argument("--skip-shap", action="store_true")
    parser.add_argument("--skip-drift", action="store_true")
    # --- OOF cache / threshold rebuild --------------------------------------
    parser.add_argument(
        "--cache-out",
        default=None,
        help=(
            "OOF prediction cache path (.npz); default data/processed/oof_cache.npz, "
            "skipped under --quick, pass 'none' to disable entirely"
        ),
    )
    parser.add_argument(
        "--rebuild-thresholds-from-cache",
        default=None,
        metavar="CACHE_NPZ",
        help="regenerate threshold_grids.csv (+ grid meta) from an existing cache, no retraining",
    )
    args = parser.parse_args(argv)

    # --quick fills in only flags the user did not pass explicitly (sentinel
    # defaults keep "unset" distinct from "explicitly set to the default").
    if args.quick:
        if args.n_splits is None:
            args.n_splits = 2
        if args.temporal_inner_splits is None:
            args.temporal_inner_splits = 2
        if args.sample_rows is None:
            args.sample_rows = 10000
        if args.modes is None:
            args.modes = "none,k_smoteenn"
    if args.n_splits is None:
        args.n_splits = 5
    if args.temporal_inner_splits is None:
        args.temporal_inner_splits = 3
    # Calibration CV stays tiny under --quick; otherwise the sklearn default.
    args.calibration_cv = 2 if args.quick else 3
    # Cache path resolution: unset -> default (skipped under --quick);
    # explicit 'none' disables caching entirely. An explicit path always wins.
    if args.cache_out is None:
        args.cache_out = None if args.quick else "data/processed/oof_cache.npz"
    elif str(args.cache_out).strip().lower() == "none":
        args.cache_out = None

    registry_keys = set(build_extended_model_registry())
    args.model_list = [m.strip() for m in args.models.split(",")] if args.models else sorted(registry_keys)
    unknown_models = [m for m in args.model_list if m not in registry_keys]
    if unknown_models:
        parser.error(f"unknown models {unknown_models}; available: {sorted(registry_keys)}")

    args.mode_list = [m.strip() for m in args.modes.split(",")] if args.modes else list(RESAMPLING_MODES)
    unknown_modes = [m for m in args.mode_list if m not in RESAMPLING_MODES]
    if unknown_modes:
        parser.error(f"unknown resampling modes {unknown_modes}; available: {list(RESAMPLING_MODES)}")
    return args


def installed_versions() -> dict:
    import imblearn
    import numpy as np
    import pandas as pd
    import sklearn
    import xgboost

    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "imbalanced-learn": imblearn.__version__,
        "xgboost": xgboost.__version__,
    }


def build_eda_summary(clean_df: pd.DataFrame, raw_rows: int, n_duplicates: int, null_count: int) -> dict:
    """Compact EDA: counts, fraud rate by hour, Amount quantiles + log histogram."""
    y = clean_df["Class"].to_numpy()
    amounts = clean_df["Amount"].to_numpy(dtype=float)
    hour = (clean_df["TimeOfDay"].to_numpy() // 3600).astype(int)

    fraud_rate_by_hour = {}
    for h in range(24):
        mask = hour == h
        n = int(mask.sum())
        fraud_rate_by_hour[str(h)] = {
            "rows": n,
            "fraud": int(y[mask].sum()),
            "fraud_rate": float(y[mask].mean()) if n else None,
        }

    quantile_levels = [0, 1, 5, 25, 50, 75, 95, 99, 100]
    amount_quantiles = {
        str(cls): {
            f"q{q}": float(np.quantile(amounts[y == cls], q / 100.0))
            for q in quantile_levels
        }
        for cls in (0, 1)
        if np.any(y == cls)
    }

    lo = max(float(amounts.min()), 0.01)
    edges = np.geomspace(lo, float(amounts.max()), 25)
    counts_by_class = {
        str(cls): [int(v) for v in np.histogram(amounts[y == cls], bins=edges)[0]]
        for cls in (0, 1)
        if np.any(y == cls)
    }

    return {
        "raw_rows": int(raw_rows),
        "clean_rows": int(len(clean_df)),
        "duplicates_removed": int(n_duplicates),
        "null_count": int(null_count),
        "fraud_count": int(y.sum()),
        "fraud_rate": float(y.mean()),
        "time_note": (
            "raw Time is monotonic seconds since the first transaction; "
            "TimeOfDay = Time % 86400; temporal splits and drift use raw Time vs cutoff."
        ),
        "fraud_rate_by_hour": fraud_rate_by_hour,
        "amount_quantiles": amount_quantiles,
        "amount_log_histogram": {
            "bin_edges": [float(v) for v in edges],
            "counts_by_class": counts_by_class,
        },
    }


def base_meta(args, raw, clean, n_duplicates, null_count, n_rows_used, X, y, t0, failures) -> dict:
    """Meta skeleton shared by the fatal-suite path and the final write."""
    return {
        "cli": {k: v for k, v in vars(args).items() if not k.endswith("_list")},
        "dataset": {
            "raw_rows": int(len(raw)),
            "clean_rows": int(len(clean)),
            "duplicates_removed": int(n_duplicates),
            "null_count": null_count,
            "n_rows_used": int(n_rows_used),
            "n_features": int(X.shape[1]),
            "fraud_count": int(np.asarray(y).sum()),
            "fraud_rate": float(np.asarray(y).mean()),
        },
        "feature_columns": list(X.columns),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "versions": installed_versions(),
        "failures": failures,
    }


def downsample_curve(curve: pd.DataFrame, max_points: int = PR_CURVE_MAX_POINTS) -> pd.DataFrame:
    """Uniformly thin a PR curve to <= max_points rows, always keeping endpoints."""
    n = len(curve)
    if n <= max_points:
        return curve
    idx = np.unique(np.linspace(0, n - 1, max_points).astype(int))
    return curve.iloc[idx].reset_index(drop=True)


def build_shared_grid() -> np.ndarray:
    """Common backbone grid: fine low end (geomspace) + uniform mid/high."""
    return np.unique(
        np.concatenate([np.geomspace(1e-4, 0.05, 80), np.linspace(0.0, 1.0, 201)])
    )


def sanitize_key(key: str) -> str:
    """Make a model_key safe as an .npz variable name."""
    return re.sub(r"[^0-9a-zA-Z_]", "_", key)


def write_threshold_grids(
    y_arr: np.ndarray,
    amounts: np.ndarray,
    probs_by_key: dict[str, np.ndarray],
    shared_grid: np.ndarray,
    output_dir: Path,
) -> dict:
    """Per-model hybrid grids -> threshold_grids.csv; returns per-model meta.

    Each model gets its own grid from ``build_hybrid_thresholds`` (shared
    backbone + fine high-probability tail + exact alert-rate quantiles) so
    models whose OOF probabilities saturate near 1.0 keep intermediate alert
    volumes resolvable. Thresholds keep full float precision on write (pandas
    default repr round-trips exactly; no rounding anywhere).
    """
    grid_frames = []
    per_model: dict[str, dict] = {}
    for key, prob in probs_by_key.items():
        thresholds = build_hybrid_thresholds(prob, shared_grid)
        grid = threshold_grid(y_arr, prob, thresholds=thresholds, amounts=amounts)
        grid.insert(0, "model_key", key)
        grid_frames.append(grid)
        per_model[key] = {
            "n_thresholds": int(len(thresholds)),
            "min_threshold": float(thresholds[0]),
            "max_threshold": float(thresholds[-1]),
        }
    grid_path = output_dir / "threshold_grids.csv"
    if grid_frames:
        pd.concat(grid_frames, ignore_index=True).to_csv(grid_path, index=False)
    else:
        empty_cols = ["model_key", "threshold", "tn", "fp", "fn", "tp",
                      "precision", "recall", "f1", "fn_amount_sum", "tp_amount_sum"]
        pd.DataFrame(columns=empty_cols).to_csv(grid_path, index=False)
    log(f"Wrote {grid_path} ({len(probs_by_key)} models, hybrid per-model grids)")
    return per_model


def grid_strategy_section(shared_grid: np.ndarray, per_model: dict) -> dict:
    """Meta section describing how threshold_grids.csv was built."""
    return {
        "strategy": "per-model hybrid grid (no rounding, full float precision on write)",
        "components": {
            "shared_backbone_points": int(len(shared_grid)),
            "fine_tail": "1.0 - logspace(-1, -7, 25)",
            "alert_rate_quantiles": (
                "1.0 - (target * period_days) / n, targets 5..1000 alerts/day, "
                "period_days=2.0, clamped to [0, 1]"
            ),
        },
        "per_model": per_model,
    }


def rebuild_thresholds_from_cache(cache_path: Path, output_dir: Path) -> int:
    """Regenerate threshold_grids.csv (+ grid metadata) from an OOF cache.

    No training happens: labels, amounts, fold ids, and per-model OOF
    probabilities are read from the ``.npz`` cache written by the main run, so
    the rebuild completes in seconds. The ``threshold_grids`` section of an
    existing ``experiment_meta.json`` is updated in place.
    """
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        cache = np.load(cache_path, allow_pickle=False)
        cache_meta = json.loads(str(cache["meta"]))
        y_arr = cache["y"]
        amounts = cache["amounts"]
        probs_by_key = {
            key: cache[f"oof_prob__{sanitize_key(key)}"]
            for key in cache_meta["model_keys"]
        }
    except Exception as exc:  # noqa: BLE001 - fatal for this mode
        log(f"ERROR could not read cache {cache_path}: {exc}")
        return 1

    shared_grid = build_shared_grid()
    per_model = write_threshold_grids(y_arr, amounts, probs_by_key, shared_grid, output_dir)

    meta_path = output_dir / "experiment_meta.json"
    existing: dict = {}
    if meta_path.exists():
        try:
            existing = json.loads(meta_path.read_text())
        except json.JSONDecodeError:
            existing = {}
    existing["threshold_grids"] = grid_strategy_section(shared_grid, per_model)
    existing["threshold_rebuild"] = {
        "cache": str(cache_path),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    meta_path.write_text(json.dumps(existing, indent=2))
    log(f"Wrote {meta_path} (threshold_grids + threshold_rebuild sections)")
    log(f"Rebuilt thresholds in {existing['threshold_rebuild']['runtime_seconds']}s (no training).")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    if args.rebuild_thresholds_from_cache:
        return rebuild_thresholds_from_cache(
            Path(args.rebuild_thresholds_from_cache), Path(args.output_dir)
        )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    failures: list[dict] = []

    # 1. Load, inspect, dedupe, engineer. raw_time is captured BEFORE
    # engineer_time so temporal/drift stages split on true seconds.
    log(f"Loading {args.input_path} ...")
    raw = load_data(args.input_path)
    log(f"Raw shape: {raw.shape}")
    report = schema_report(raw)
    null_count = int(report["null_count"].sum())
    log(f"Null count in raw data: {null_count}")
    clean, n_duplicates = drop_duplicates(raw)
    raw_time_full = clean["Time"].to_numpy(dtype=float)
    raw_time = raw_time_full
    log(f"Clean shape: {clean.shape} (duplicates removed: {n_duplicates})")
    eng = engineer_time(clean, add_cyclical=args.add_cyclical, drop_raw_time=args.drop_raw_time)
    X, y = split_features_target(eng)
    amounts = eng["Amount"].to_numpy(dtype=float)
    log(f"Feature columns ({len(X.columns)}): {list(X.columns)[:6]} ...")

    # 2. Optional stratified subsample (smoke tests only). Split indices over
    # np.arange so stratify picks rows proportionally; slice every payload by
    # the same index set. EDA and drift stay on the full clean dataset.
    n_rows_used = len(X)
    if args.sample_rows is not None and args.sample_rows < len(X):
        keep_idx, _ = train_test_split(
            np.arange(len(y)),
            train_size=args.sample_rows,
            stratify=y,
            random_state=args.random_state,
        )
        X = X.iloc[keep_idx].reset_index(drop=True)
        y = y.iloc[keep_idx].reset_index(drop=True)
        amounts = np.asarray(amounts)[keep_idx]
        raw_time = np.asarray(raw_time)[keep_idx]
        n_rows_used = len(X)
        log(f"Subsampled to {n_rows_used} rows (stratified, seed {args.random_state}).")

    # 3. EDA artifact (full post-engineering frame: needs TimeOfDay).
    eda = build_eda_summary(eng, raw_rows=len(raw), n_duplicates=n_duplicates, null_count=null_count)
    eda_path = output_dir / "eda_summary.json"
    eda_path.write_text(json.dumps(eda, indent=2))
    log(f"Wrote {eda_path} (fraud_rate={eda['fraud_rate']:.4f})")

    # 4. Shared temporal split on raw Time (used by temporal + calibration).
    # A degenerate cutoff raises ValueError; both stages are then skipped.
    cutoff_seconds = args.temporal_cutoff_hours * 3600.0
    train_idx = test_idx = None
    try:
        train_idx, test_idx = make_temporal_split(raw_time, cutoff_seconds=cutoff_seconds)
        log(
            f"Temporal split @ {args.temporal_cutoff_hours}h: "
            f"{len(train_idx)} train / {len(test_idx)} test"
        )
    except ValueError as exc:
        failures.append({"stage": "temporal_split", "error": str(exc)})
        log(f"Temporal split unavailable ({exc}); temporal + calibration stages skipped.")

    # 5. Main CV suite: resampling fit ONCE per fold, shared across models.
    y_arr = np.asarray(y)
    kmeans_kwargs = {
        "kmeans_estimator": args.kmeans_clusters,
        "cluster_balance_threshold": args.cluster_balance_threshold,
        "random_state": args.random_state,
    }
    enn_kwargs = {"n_jobs": args.n_jobs}
    log(
        f"CV suite: {len(args.model_list)} models x {len(args.mode_list)} modes, "
        f"{args.n_splits}-fold ..."
    )
    try:
        summary, results = run_cv_suite_cached(
            X,
            y_arr,
            models=args.model_list,
            resampling_modes=tuple(args.mode_list),
            n_splits=args.n_splits,
            random_state=args.random_state,
            n_jobs=args.n_jobs,
            kmeans_smote_kwargs=kmeans_kwargs,
            enn_kwargs=enn_kwargs,
            progress_fn=log,
        )
    except Exception as exc:  # noqa: BLE001 - fatal: meta only, exit 1
        for ln in [ln for ln in traceback.format_exc().splitlines() if ln.strip()][-5:]:
            log(f"    {ln}")
        failures.append({"stage": "cv_suite", "error": str(exc)})
        meta = base_meta(args, raw, clean, n_duplicates, null_count, n_rows_used, X, y_arr, t0, failures)
        meta_path = output_dir / "experiment_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2))
        log(f"CV suite failed; wrote meta only to {meta_path}. Exit 1.")
        return 1
    log(f"Suite done: {len(results)} model x mode combos in {round(time.perf_counter() - t0, 1)}s")

    # 6. model_comparison.csv: suite summary + fold mean/std + business-cost
    #    optimal threshold recomputed on OOF probs (notebook-compatible cols).
    summary = summary.copy()
    summary["model_key"] = summary["model_name"] + "__" + summary["resampling"]
    for metric in ("roc_auc", "pr_auc", "precision", "recall", "f1"):
        for key, res in results.items():
            fm = res["fold_metrics"]
            summary.loc[summary["model_key"] == key, f"{metric}_fold_mean"] = float(fm[metric].mean())
            summary.loc[summary["model_key"] == key, f"{metric}_fold_std"] = float(fm[metric].std(ddof=0))
    opt_thresholds, opt_costs = [], []
    for key in summary["model_key"]:
        _, best = business_cost_curve(
            y_arr, results[key]["oof_prob"], fp_cost=FP_COST, fn_cost=FN_COST, amounts=amounts
        )
        opt_thresholds.append(float(best["threshold"]))
        opt_costs.append(float(best["total_cost"]))
    summary["optimal_threshold"] = opt_thresholds
    summary["total_cost"] = opt_costs
    comparison_path = output_dir / "model_comparison.csv"
    summary.to_csv(comparison_path, index=False)
    log(f"Wrote {comparison_path} ({len(summary)} rows)")

    # 7. fold_metrics.csv (per-fold rows; threshold/brier included).
    fold_rows = []
    for key, res in results.items():
        fm = res["fold_metrics"]
        fold_rows.append(
            pd.DataFrame(
                {
                    "model_key": key,
                    "model_name": res["model_name"],
                    "resampling": res["resampling"],
                    "fold": fm["fold"],
                    "n_val": fm["n_val"],
                    "threshold": fm["threshold"],
                    "precision": fm["precision"],
                    "recall": fm["recall"],
                    "f1": fm["f1"],
                    "roc_auc": fm["roc_auc"],
                    "pr_auc": fm["pr_auc"],
                    "brier": fm["brier"],
                }
            )
        )
    fold_metrics = pd.concat(fold_rows, ignore_index=True)
    fold_path = output_dir / "fold_metrics.csv"
    fold_metrics.to_csv(fold_path, index=False)
    log(f"Wrote {fold_path} ({len(fold_metrics)} rows)")

    # 8. pr_curves.csv (downsampled, endpoints preserved).
    curve_frames = []
    for key, res in results.items():
        curve = pr_curve_points(y_arr, res["oof_prob"], drop_intermediate=True)
        curve.insert(0, "model_key", key)
        curve_frames.append(downsample_curve(curve))
    pr_path = output_dir / "pr_curves.csv"
    if curve_frames:
        pd.concat(curve_frames, ignore_index=True).to_csv(pr_path, index=False)
    else:
        pd.DataFrame(columns=["model_key", "threshold", "precision", "recall"]).to_csv(pr_path, index=False)
    log(f"Wrote {pr_path}")

    # 9. threshold_grids.csv: per-model hybrid grids. Each model unions the
    # shared backbone with a fine high-probability tail and exact alert-rate
    # quantiles, so models whose OOF probabilities saturate near 1.0 (e.g.
    # xgboost_weighted, logistic_regression_balanced) keep intermediate alert
    # volumes resolvable. Full float precision is preserved on write.
    shared_grid = build_shared_grid()
    grid_per_model = write_threshold_grids(
        y_arr,
        amounts,
        {key: res["oof_prob"] for key, res in results.items()},
        shared_grid,
        output_dir,
    )

    # 10. temporal_comparison.csv: per-model out-of-time train/test comparison.
    # The threshold is chosen OUT OF FOLD on the train side: an inner
    # StratifiedKFold strictly inside train_idx produces OOF probabilities, and
    # the payments P&L optimum on those OOF probs is applied unchanged to the
    # test side. This avoids memorising in-sample train probabilities. After
    # the inner loop the model is refit once on the full train side; the test
    # side is never seen during selection.
    temporal_section = None
    temporal_cache: dict[str, dict[str, np.ndarray]] = {}
    if train_idx is not None and not args.skip_temporal:
        rows = []
        for model in args.model_list:
            try:
                X_tr, y_tr = X.iloc[train_idx], y_arr[train_idx]
                X_te, y_te = X.iloc[test_idx], y_arr[test_idx]
                amt_tr = amounts[train_idx]

                # StratifiedKFold needs at least n_splits members per class;
                # clamp down (and log the effective count) only for tiny
                # fixtures, otherwise let it fail loudly.
                n_pos_tr = int(np.count_nonzero(y_tr == 1))
                n_neg_tr = int(len(y_tr) - n_pos_tr)
                inner_splits = args.temporal_inner_splits
                max_supported = min(n_pos_tr, n_neg_tr)
                if inner_splits > max_supported:
                    inner_splits = max(2, max_supported)
                    log(
                        f"temporal {model}: clamped inner splits "
                        f"{args.temporal_inner_splits} -> {inner_splits} "
                        f"(train side: {len(y_tr)} rows, {n_pos_tr} positives, "
                        f"{n_neg_tr} negatives)"
                    )
                skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=42)
                train_oof_prob = np.zeros(len(y_tr), dtype=float)
                for inner_tr, inner_va in skf.split(X_tr, y_tr):
                    pipe_fold = build_estimator_pipeline(
                        model,
                        list(X.columns),
                        resampling="none",
                        random_state=args.random_state,
                        n_jobs=args.n_jobs,
                        y_train=y_tr[inner_tr],
                    )
                    pipe_fold.fit(X_tr.iloc[inner_tr], y_tr[inner_tr])
                    train_oof_prob[inner_va] = pipe_fold.predict_proba(X_tr.iloc[inner_va])[:, 1]

                _, best_tr = payments_cost_curve(
                    y_tr,
                    train_oof_prob,
                    amt_tr,
                    review_cost=args.review_cost,
                    chargeback_fee=args.chargeback_fee,
                    decline_cost=args.decline_cost,
                    period_days=1.0,
                )
                thr = float(best_tr["threshold"])

                # Refit once on the full train side; evaluate on the untouched
                # test side with the OOF-selected threshold.
                pipe = build_estimator_pipeline(
                    model,
                    list(X.columns),
                    resampling="none",
                    random_state=args.random_state,
                    n_jobs=args.n_jobs,
                    y_train=y_tr,
                )
                pipe.fit(X_tr, y_tr)
                p_te = pipe.predict_proba(X_te)[:, 1]
                tm = evaluate_at_threshold(y_tr, train_oof_prob, threshold=thr)
                em = evaluate_at_threshold(y_te, p_te, threshold=thr)
                _, pay = payments_cost_curve(
                    y_te,
                    p_te,
                    amounts[test_idx],
                    review_cost=args.review_cost,
                    chargeback_fee=args.chargeback_fee,
                    decline_cost=args.decline_cost,
                    period_days=1.0,
                    thresholds=[thr],
                )
                temporal_cache[model] = {"train_oof": train_oof_prob, "test_prob": p_te}
                rows.append(
                    {
                        "model_name": model,
                        "resampling": "none",
                        "n_train": int(len(train_idx)),
                        "n_test": int(len(test_idx)),
                        "threshold": thr,
                        "train_precision": tm["precision"],
                        "train_recall": tm["recall"],
                        "train_f1": tm["f1"],
                        "train_total_cost": float(best_tr["total_cost"]),
                        "test_precision": em["precision"],
                        "test_recall": em["recall"],
                        "test_f1": em["f1"],
                        "test_roc_auc": em["roc_auc"],
                        "test_pr_auc": em["pr_auc"],
                        "test_total_cost": float(pay["total_cost"]),
                        "test_net_benefit": float(pay["net_benefit"]),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - record and continue
                failures.append({"stage": "temporal", "model_key": model, "error": str(exc)})
                log(f"ERROR temporal {model} failed: {exc}")
        if rows:
            temporal_path = output_dir / "temporal_comparison.csv"
            pd.DataFrame(rows).to_csv(temporal_path, index=False)
            log(f"Wrote {temporal_path} ({len(rows)} rows)")
        temporal_section = {
            "cutoff_hours": args.temporal_cutoff_hours,
            "cutoff_seconds": cutoff_seconds,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "threshold_selection": "inner_cv_oof",
            "inner_splits": args.temporal_inner_splits,
            "policy": (
                "threshold chosen on train side via inner-CV out-of-fold "
                "payments P&L optimum, applied unchanged to test side"
            ),
            "test_cost_model": {
                "review_cost": args.review_cost,
                "chargeback_fee": args.chargeback_fee,
                "decline_cost": args.decline_cost,
                "period_days": 1.0,
            },
        }

    # 10b. Local OOF prediction cache (gitignored data/processed/) so future
    # grid/economics rebuilds skip retraining. Written AFTER the temporal loop
    # so temporal out-of-fold keys fold into the SAME .npz alongside the
    # oof_prob__* arrays (rebuild mode only reads model_keys + oof_prob__*, so
    # the extra arrays are harmless). Skipped under --quick or --cache-out
    # none; failure here is recorded but non-fatal to artifacts.
    if args.cache_out:
        cache_path = Path(args.cache_out)
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            fold_ids = next(iter(results.values()))["fold_ids"]
            np.savez(
                cache_path,
                y=y_arr,
                amounts=amounts,
                raw_time=raw_time,
                fold_ids=fold_ids,
                meta=np.array(json.dumps({
                    "model_keys": list(results),
                    "temporal_keys": [sanitize_key(m) for m in temporal_cache],
                })),
                **{
                    f"oof_prob__{sanitize_key(k)}": res["oof_prob"]
                    for k, res in results.items()
                },
                **{
                    f"temporal_inner_oof__{sanitize_key(m)}": d["train_oof"]
                    for m, d in temporal_cache.items()
                },
                **{
                    f"temporal_test_prob__{sanitize_key(m)}": d["test_prob"]
                    for m, d in temporal_cache.items()
                },
            )
            log(
                f"Wrote OOF cache {cache_path} ({len(results)} models + "
                f"{len(temporal_cache)} temporal)"
            )
        except Exception as exc:  # noqa: BLE001 - record and continue
            failures.append({"stage": "oof_cache", "error": str(exc)})
            log(f"ERROR OOF cache save failed: {exc}")

    # 11. calibration_curves.csv: raw / sigmoid / isotonic reliability tables
    # on the test side. The whole ImbPipeline is passed to the calibrator so
    # scaling stays inside the fit (leak-free).
    calibration_section = None
    brier_by_key: dict[str, float] = {}
    if train_idx is not None and not args.skip_calibration:
        cal_frames = []
        for model in args.model_list:
            try:
                pipe = build_estimator_pipeline(
                    model,
                    list(X.columns),
                    resampling="none",
                    random_state=args.random_state,
                    n_jobs=args.n_jobs,
                    y_train=y_arr[train_idx],
                )
                X_tr, y_tr = X.iloc[train_idx], y_arr[train_idx]
                X_te, y_te = X.iloc[test_idx], y_arr[test_idx]
                pipe.fit(X_tr, y_tr)
                variants = {
                    "raw": pipe.predict_proba(X_te)[:, 1],
                    "sigmoid": fit_and_predict_calibrated(
                        pipe, X_tr, y_tr, X_te, method="sigmoid", cv=args.calibration_cv
                    ),
                    "isotonic": fit_and_predict_calibrated(
                        pipe, X_tr, y_tr, X_te, method="isotonic", cv=args.calibration_cv
                    ),
                }
                for method, probs in variants.items():
                    brier, table = calibration_summary(y_te, probs)
                    brier_by_key[f"{model}__{method}"] = float(brier)
                    table.insert(0, "method", method)
                    table.insert(0, "model_name", model)
                    cal_frames.append(table)
            except Exception as exc:  # noqa: BLE001 - record and continue
                failures.append({"stage": "calibration", "model_key": model, "error": str(exc)})
                log(f"ERROR calibration {model} failed: {exc}")
        if cal_frames:
            cal_path = output_dir / "calibration_curves.csv"
            pd.concat(cal_frames, ignore_index=True).to_csv(cal_path, index=False)
            log(f"Wrote {cal_path} ({len(cal_frames)} tables)")
        calibration_section = {
            "cv": args.calibration_cv,
            "side": "test (out-of-time)",
            "brier": brier_by_key,
        }

    # 12. feature_importance.csv: native TreeSHAP for xgboost variants only.
    shap_section = {
        "caveat": SHAP_CAVEAT,
        "max_rows": args.shap_max_rows,
        "models": [],
        "status": "skipped",
    }
    xgb_models = [m for m in args.model_list if m.startswith("xgboost")]
    if xgb_models and not args.skip_shap:
        imp_frames = []
        for model in xgb_models:
            try:
                pipe = build_estimator_pipeline(
                    model,
                    list(X.columns),
                    resampling="none",
                    random_state=args.random_state,
                    n_jobs=args.n_jobs,
                    y_train=y_arr,
                )
                pipe.fit(X, y_arr)
                X_t = pipe.named_steps["preprocess"].transform(X)
                imp = compute_xgb_treeshap(
                    pipe.named_steps["model"],
                    X_t,
                    list(X.columns),
                    max_rows=args.shap_max_rows,
                    random_state=args.random_state,
                )
                imp.insert(0, "model_name", model)
                imp_frames.append(imp)
                shap_section["models"].append(model)
            except Exception as exc:  # noqa: BLE001 - record and continue
                failures.append({"stage": "shap", "model_key": model, "error": str(exc)})
                log(f"ERROR shap {model} failed: {exc}")
        if imp_frames:
            imp_path = output_dir / "feature_importance.csv"
            pd.concat(imp_frames, ignore_index=True).to_csv(imp_path, index=False)
            log(f"Wrote {imp_path} ({len(imp_frames)} models)")
            shap_section["status"] = "done"
    elif args.skip_shap:
        shap_section["status"] = "skipped (--skip-shap)"
    elif not xgb_models:
        shap_section["status"] = "no xgboost models selected"

    # 13. drift_report.csv on the FULL engineered frame around the cutoff.
    drift_section = None
    if not args.skip_drift:
        drift_cols = ["Amount", "TimeOfDay"] + [f"V{i}" for i in range(1, 29)]
        ref_mask = raw_time_full < cutoff_seconds
        cur_mask = raw_time_full >= cutoff_seconds
        try:
            drift = compute_drift_report(eng[ref_mask], eng[cur_mask], drift_cols, n_bins=DRIFT_N_BINS)
            drift_path = output_dir / "drift_report.csv"
            drift.to_csv(drift_path, index=False)
            log(f"Wrote {drift_path} ({len(drift)} columns)")
            drift_section = {
                "cutoff_hours": args.temporal_cutoff_hours,
                "reference": "raw_time < cutoff",
                "current": "raw_time >= cutoff",
                "n_reference": int(ref_mask.sum()),
                "n_current": int(cur_mask.sum()),
                "n_bins": DRIFT_N_BINS,
                "psi_thresholds": PSI_THRESHOLDS,
                "status_counts": {
                    s: int((drift["status"] == s).sum())
                    for s in ("stable", "moderate", "significant")
                },
            }
        except ValueError as exc:  # noqa: BLE001 - record and continue
            failures.append({"stage": "drift", "error": str(exc)})
            log(f"ERROR drift failed: {exc}")

    # 13b. day1_vs_day2_drift.csv: balanced-cycle drift check. Splitting the
    # full frame at exactly 24h puts both partitions on the same time-of-day
    # cycle, so PSI is not confounded by hour-of-day composition. Guarded: an
    # empty partition skips with a metadata note instead of raising.
    if not args.skip_drift:
        day1_cutoff = 24 * 3600.0
        d1_mask = raw_time_full < day1_cutoff
        d2_mask = raw_time_full >= day1_cutoff
        n_day1, n_day2 = int(d1_mask.sum()), int(d2_mask.sum())
        drift_section = drift_section or {}  # keep note even if main drift failed
        if n_day1 == 0 or n_day2 == 0:
            log(
                f"Day-1 vs Day-2 drift skipped: empty partition "
                f"(day1={n_day1}, day2={n_day2}, cutoff={day1_cutoff:.0f}s)"
            )
            drift_section["day1_vs_day2"] = {
                "status": "skipped",
                "reason": "empty partition",
                "cutoff_seconds": day1_cutoff,
                "n_day1": n_day1,
                "n_day2": n_day2,
            }
        else:
            try:
                d12_cols = ["Amount", "TimeOfDay"] + [f"V{i}" for i in range(1, 29)]
                drift12 = compute_drift_report(eng[d1_mask], eng[d2_mask], d12_cols, n_bins=DRIFT_N_BINS)
                drift12_path = output_dir / "day1_vs_day2_drift.csv"
                drift12.to_csv(drift12_path, index=False)
                log(f"Wrote {drift12_path} ({len(drift12)} columns)")
                drift_section["day1_vs_day2"] = {
                    "status": "done",
                    "cutoff_seconds": day1_cutoff,
                    "n_day1": n_day1,
                    "n_day2": n_day2,
                    "n_bins": DRIFT_N_BINS,
                    "status_counts": {
                        s: int((drift12["status"] == s).sum())
                        for s in ("stable", "moderate", "significant")
                    },
                }
            except ValueError as exc:  # noqa: BLE001 - record and continue
                failures.append({"stage": "day1_vs_day2_drift", "error": str(exc)})
                log(f"ERROR day1_vs_day2 drift failed: {exc}")

    # 14. oos_thresholds.csv: threshold transfer across folds of the suite.
    oos_section: dict[str, dict] = {}
    try:
        oos_frames = []
        for key, res in results.items():
            per_fold, agg = evaluate_oof_threshold_transfer(
                y_arr,
                res["oof_prob"],
                res["fold_ids"],
                amounts=amounts,
                fp_cost=FP_COST,
                fn_cost=FN_COST,
                review_cost=args.review_cost,
                chargeback_fee=args.chargeback_fee,
                decline_cost=args.decline_cost,
            )
            per_fold.insert(0, "model_key", key)
            oos_frames.append(per_fold)
            oos_section[key] = agg
        oos_path = output_dir / "oos_thresholds.csv"
        pd.concat(oos_frames, ignore_index=True).to_csv(oos_path, index=False)
        log(f"Wrote {oos_path} ({len(oos_frames)} models)")
    except Exception as exc:  # noqa: BLE001 - record and continue
        failures.append({"stage": "oos_thresholds", "error": str(exc)})
        log(f"ERROR oos_thresholds failed: {exc}")

    # 15. experiment_meta.json: base + Tier 2 sections + per-model timings.
    meta = base_meta(args, raw, clean, n_duplicates, null_count, n_rows_used, X, y_arr, t0, failures)
    meta["per_model_seconds"] = {k: round(res["elapsed_seconds"], 2) for k, res in results.items()}
    meta["threshold_grids"] = grid_strategy_section(shared_grid, grid_per_model)
    meta["oos_thresholds"] = oos_section
    meta["shap"] = shap_section
    if temporal_section is not None:
        meta["temporal"] = temporal_section
    if calibration_section is not None:
        meta["calibration"] = calibration_section
    if drift_section is not None:
        meta["drift"] = drift_section
    meta_path = output_dir / "experiment_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    log(f"Wrote {meta_path}")

    log(f"Finished in {meta['runtime_seconds']}s. Failures: {len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())