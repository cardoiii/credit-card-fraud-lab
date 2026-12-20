"""Run the fraud model comparison experiment and export compact artifacts.

Usage examples::

    uv run python scripts/run_experiments.py --quick
    uv run python scripts/run_experiments.py --models xgboost --modes none
    uv run python scripts/run_experiments.py --sample-rows 50000

Outputs (Git-safe: JSON/CSV only, no pickles, no full OOF dumps):

- ``artifacts/eda_summary.json``        compact EDA over the clean dataset
- ``artifacts/experiment_meta.json``    CLI config, counts, runtime, versions
- ``artifacts/model_comparison.csv``    summary sorted by pr_auc + fold mean/std
- ``artifacts/fold_metrics.csv``        per-fold rows for every model x mode
- ``artifacts/pr_curves.csv``           PR curve points (<=500 per model_key)
- ``artifacts/threshold_grids.csv``     shared threshold grid with amount sums
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from credit_card_fraud_lab.data import (
    drop_duplicates,
    engineer_time,
    load_data,
    schema_report,
    split_features_target,
)
from credit_card_fraud_lab.metrics import pr_curve_points, threshold_grid
from credit_card_fraud_lab.modeling import (
    RESAMPLING_MODES,
    build_model_registry,
    build_pipeline,
    compare_models,
)

PR_CURVE_MAX_POINTS = 500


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
    parser.add_argument("--models", default=None, help="comma-separated registry subset")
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
        help="convenience: n_splits=2, sample_rows=10000, modes=none,k_smoteenn",
    )
    args = parser.parse_args(argv)

    # --quick fills in only flags the user did not pass explicitly (sentinel
    # defaults keep "unset" distinct from "explicitly set to the default").
    if args.quick:
        if args.n_splits is None:
            args.n_splits = 2
        if args.sample_rows is None:
            args.sample_rows = 10000
        if args.modes is None:
            args.modes = "none,k_smoteenn"
    if args.n_splits is None:
        args.n_splits = 5

    registry_keys = set(build_model_registry())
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
        "fraud_rate_by_hour": fraud_rate_by_hour,
        "amount_quantiles": amount_quantiles,
        "amount_log_histogram": {
            "bin_edges": [float(v) for v in edges],
            "counts_by_class": counts_by_class,
        },
    }


class _LabelProbe:
    """Minimal estimator that records the label dtype its fit() receives.

    Used once to confirm whether the estimator downstream of KMeansSMOTE +
    ENN sees float64 labels (imblearn's resamplers can upcast).
    """

    def __init__(self) -> None:
        self.seen_label_dtype = None

    def fit(self, X, y):
        self.seen_label_dtype = np.asarray(y).dtype
        return self

    def predict_proba(self, X):
        return np.full((len(X), 2), 0.5)


def downsample_curve(curve: pd.DataFrame, max_points: int = PR_CURVE_MAX_POINTS) -> pd.DataFrame:
    """Uniformly thin a PR curve to <= max_points rows, always keeping endpoints."""
    n = len(curve)
    if n <= max_points:
        return curve
    idx = np.unique(np.linspace(0, n - 1, max_points).astype(int))
    return curve.iloc[idx].reset_index(drop=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load, inspect, dedupe, engineer.
    log(f"Loading {args.input_path} ...")
    raw = load_data(args.input_path)
    log(f"Raw shape: {raw.shape}")
    report = schema_report(raw)
    null_count = int(report["null_count"].sum())
    log(f"Null count in raw data: {null_count}")
    clean, n_duplicates = drop_duplicates(raw)
    log(f"Clean shape: {clean.shape} (duplicates removed: {n_duplicates})")
    eng = engineer_time(clean, add_cyclical=args.add_cyclical, drop_raw_time=args.drop_raw_time)
    X, y = split_features_target(eng)
    amounts = eng["Amount"].to_numpy(dtype=float)
    log(f"Feature columns ({len(X.columns)}): {list(X.columns)[:6]} ...")

    # Optional stratified subsample (smoke tests only). Split indices over
    # np.arange so stratify picks rows proportionally; slice all payloads
    # by the same index set. EDA below stays on the full clean dataset.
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
        n_rows_used = len(X)
        log(f"Subsampled to {n_rows_used} rows (stratified, seed {args.random_state}).")

    # 2. EDA summary artifact (post-engineering frame: needs TimeOfDay).
    eda = build_eda_summary(eng, raw_rows=len(raw), n_duplicates=n_duplicates, null_count=null_count)
    eda_path = output_dir / "eda_summary.json"
    eda_path.write_text(json.dumps(eda, indent=2))
    log(f"Wrote {eda_path} (fraud_rate={eda['fraud_rate']:.4f})")

    # 3. Confirm the label dtype reaching the estimator after KMeansSMOTE + ENN.
    kmeans_kwargs = {
        "kmeans_estimator": args.kmeans_clusters,
        "cluster_balance_threshold": args.cluster_balance_threshold,
        "random_state": args.random_state,
    }
    enn_kwargs = {"n_jobs": args.n_jobs}
    if "k_smoteenn" in args.mode_list:
        probe = _LabelProbe()
        pipe = build_pipeline(
            probe,
            list(X.columns),
            resampling="k_smoteenn",
            random_state=args.random_state,
            kmeans_smote_kwargs=kmeans_kwargs,
            enn_kwargs=enn_kwargs,
        )
        pipe.fit(X, np.asarray(y).astype(np.int64))
        dtype = probe.seen_label_dtype
        log(f"Label dtype reaching estimator after KMeansSMOTE+ENN: {dtype}")
        if dtype == np.float64:
            log(
                "  -> resampler upcasts labels to float64; run_cv_experiment casts y to "
                "int64 before fit, and sklearn estimators encode labels internally, so this is safe."
            )

    # 4. Per-(model, mode) CV via compare_models; failures are reported, not swallowed.
    summary_parts: list[pd.DataFrame] = []
    results: dict[str, dict] = {}
    failures: list[dict] = []
    for model in args.model_list:
        for mode in args.mode_list:
            key = f"{model}__{mode}"
            log(f"Running {key} ({args.n_splits}-fold) ...")
            try:
                part_summary, part_results = compare_models(
                    X,
                    y,
                    models=[model],
                    resampling_modes=[mode],
                    n_splits=args.n_splits,
                    random_state=args.random_state,
                    n_jobs=args.n_jobs,
                    amounts=amounts,
                    kmeans_smote_kwargs=kmeans_kwargs,
                    enn_kwargs=enn_kwargs,
                )
            except Exception as exc:  # noqa: BLE001 - report and continue
                log(f"ERROR {key} failed: {exc}")
                tb_lines = [ln for ln in traceback.format_exc().splitlines() if ln.strip()]
                for ln in tb_lines[-5:]:
                    log(f"    {ln}")
                failures.append({"model_key": key, "error": str(exc)})
                continue
            summary_parts.append(part_summary)
            results.update(part_results)
            log(f"  done: pr_auc={part_results[key]['oof_summary']['pr_auc']:.4f}")

    summary = (
        pd.concat(summary_parts, ignore_index=True)
        .sort_values("pr_auc", ascending=False, kind="stable")
        .reset_index(drop=True)
    )

    # 5. Artifacts.
    runtime_seconds = round(time.perf_counter() - t0, 2)

    meta = {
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
        "runtime_seconds": runtime_seconds,
        "versions": installed_versions(),
        "failures": failures,
    }
    meta_path = output_dir / "experiment_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    log(f"Wrote {meta_path}")

    # model_comparison.csv: summary enriched with per-fold mean/std.
    summary["model_key"] = summary["model_name"] + "__" + summary["resampling"]
    for metric in ("roc_auc", "pr_auc", "precision", "recall", "f1"):
        for key, res in results.items():
            fm = res["fold_metrics"]
            summary.loc[summary["model_key"] == key, f"{metric}_fold_mean"] = float(fm[metric].mean())
            summary.loc[summary["model_key"] == key, f"{metric}_fold_std"] = float(fm[metric].std(ddof=0))
    comparison_path = output_dir / "model_comparison.csv"
    summary.to_csv(comparison_path, index=False)
    log(f"Wrote {comparison_path} ({len(summary)} rows)")

    # fold_metrics.csv
    fold_rows = []
    for key, res in results.items():
        model_name, mode = key.split("__")
        fm = res["fold_metrics"]
        fold_rows.append(
            pd.DataFrame(
                {
                    "model_key": key,
                    "model_name": model_name,
                    "resampling": mode,
                    "fold": fm["fold"],
                    "n_val": fm["n_val"],
                    "roc_auc": fm["roc_auc"],
                    "pr_auc": fm["pr_auc"],
                    "precision": fm["precision"],
                    "recall": fm["recall"],
                    "f1": fm["f1"],
                }
            )
        )
    fold_metrics = pd.concat(fold_rows, ignore_index=True) if fold_rows else pd.DataFrame()
    fold_path = output_dir / "fold_metrics.csv"
    fold_metrics.to_csv(fold_path, index=False)
    log(f"Wrote {fold_path} ({len(fold_metrics)} rows)")

    # pr_curves.csv (downsampled, endpoints preserved)
    y_arr = np.asarray(y)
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

    # threshold_grids.csv (shared grid: fine low end + uniform mid/high)
    shared_grid = np.unique(
        np.concatenate([np.geomspace(1e-4, 0.05, 80), np.linspace(0.0, 1.0, 201)])
    )
    grid_frames = []
    for key, res in results.items():
        grid = threshold_grid(y_arr, res["oof_prob"], thresholds=shared_grid, amounts=amounts)
        grid.insert(0, "model_key", key)
        grid_frames.append(grid)
    grid_path = output_dir / "threshold_grids.csv"
    if grid_frames:
        pd.concat(grid_frames, ignore_index=True).to_csv(grid_path, index=False)
    else:
        empty_cols = ["model_key", "threshold", "tn", "fp", "fn", "tp",
                      "precision", "recall", "f1", "fn_amount_sum", "tp_amount_sum"]
        pd.DataFrame(columns=empty_cols).to_csv(grid_path, index=False)
    log(f"Wrote {grid_path} ({len(shared_grid)} shared thresholds)")

    log(f"Finished in {runtime_seconds}s. Failures: {len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())