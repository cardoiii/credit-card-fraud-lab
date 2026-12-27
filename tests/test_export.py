"""End-to-end test for scripts/run_experiments.py on a tiny synthetic CSV.

Runs the full CLI flow (load -> dedupe -> engineer -> CV -> Tier 1 + Tier 2
artifacts) on a few hundred synthetic rows; never touches data/raw/creditcard.csv.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_experiments.py"
_spec = importlib.util.spec_from_file_location("run_experiments", SCRIPT_PATH)
run_experiments = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_experiments)

from credit_card_fraud_lab.metrics import build_hybrid_thresholds, threshold_grid

N_ROWS = 600
N_FRAUD = 80

TIER1_FILES = [
    "eda_summary.json",
    "experiment_meta.json",
    "model_comparison.csv",
    "fold_metrics.csv",
    "pr_curves.csv",
    "threshold_grids.csv",
]
TIER2_FILES = [
    "temporal_comparison.csv",
    "calibration_curves.csv",
    "drift_report.csv",
    "oos_thresholds.csv",
    "feature_importance.csv",
]


@pytest.fixture()
def synthetic_csv(tmp_path: Path) -> Path:
    # Full 31-column schema (Time, V1..V28, Amount, Class) so the drift stage
    # (Amount + TimeOfDay + V1..V28) works end-to-end on the fixture.
    rng = np.random.default_rng(11)
    y = np.concatenate([np.ones(N_FRAUD), np.zeros(N_ROWS - N_FRAUD)])
    y = y[rng.permutation(N_ROWS)]
    df = pd.DataFrame({"Time": rng.uniform(0.0, 172800.0, N_ROWS)})
    df["V1"] = np.where(y == 1, rng.normal(2.0, 0.5, N_ROWS), rng.normal(-2.0, 0.5, N_ROWS))
    for i in range(2, 29):
        df[f"V{i}"] = rng.normal(0.0, 1.0, N_ROWS)
    df["Amount"] = rng.uniform(0.5, 200.0, N_ROWS)
    df["Class"] = y
    path = tmp_path / "synthetic.csv"
    df.to_csv(path, index=False)
    return path


def run_cli(csv_path: Path, out_dir: Path, extra_args=None) -> int:
    argv = [
        "--input-path", str(csv_path),
        "--output-dir", str(out_dir),
        "--models", "logistic_regression,decision_tree",
        "--modes", "none,k_smoteenn",
        "--n-splits", "2",
        "--random-state", "7",
        "--n-jobs", "1",
        "--kmeans-clusters", "3",
        "--cluster-balance-threshold", "0.05",
        "--cache-out", "none",  # tests must never write the repo data/processed/ cache
    ]
    if extra_args:
        argv.extend(extra_args)
    return run_experiments.main(argv)


class TestRunExperiments:
    def test_end_to_end_artifacts(self, synthetic_csv, tmp_path):
        out_dir = tmp_path / "artifacts"
        rc = run_cli(synthetic_csv, out_dir)
        assert rc == 0

        for name in TIER1_FILES:
            assert (out_dir / name).exists(), f"missing {name}"

        # --- eda_summary.json ---
        eda = json.loads((out_dir / "eda_summary.json").read_text())
        assert eda["raw_rows"] == N_ROWS
        assert eda["clean_rows"] == N_ROWS  # fixture has no duplicates
        assert eda["duplicates_removed"] == 0
        assert eda["null_count"] == 0
        assert eda["fraud_count"] == N_FRAUD
        assert pytest.approx(eda["fraud_rate"], abs=1e-12) == N_FRAUD / N_ROWS
        assert set(eda["fraud_rate_by_hour"]) == {str(h) for h in range(24)}
        assert set(eda["amount_quantiles"]) == {"0", "1"}
        assert len(eda["amount_log_histogram"]["bin_edges"]) == 25
        assert "TimeOfDay" in eda["time_note"]

        # --- experiment_meta.json ---
        meta = json.loads((out_dir / "experiment_meta.json").read_text())
        assert meta["cli"]["n_splits"] == 2
        assert meta["cli"]["models"] == "logistic_regression,decision_tree"
        assert meta["dataset"]["n_rows_used"] == N_ROWS
        assert meta["dataset"]["fraud_count"] == N_FRAUD
        assert "TimeOfDay" in meta["feature_columns"]
        assert "TimeSin" in meta["feature_columns"]
        assert meta["versions"]["scikit-learn"]
        assert meta["failures"] == []
        assert meta["runtime_seconds"] >= 0

        # --- model_comparison.csv ---
        comparison = pd.read_csv(out_dir / "model_comparison.csv")
        assert len(comparison) == 4  # 2 models x 2 modes
        expected_cols = {
            "model_key", "model_name", "resampling", "precision", "recall",
            "f1", "roc_auc", "pr_auc", "optimal_threshold", "total_cost",
            "roc_auc_fold_mean", "roc_auc_fold_std",
            "pr_auc_fold_mean", "pr_auc_fold_std",
            "precision_fold_mean", "precision_fold_std",
            "recall_fold_mean", "recall_fold_std",
            "f1_fold_mean", "f1_fold_std",
        }
        assert expected_cols.issubset(set(comparison.columns))
        pr = comparison["pr_auc"].to_numpy()
        assert np.all(np.diff(pr) <= 0)  # sorted by pr_auc desc
        assert set(comparison["model_key"]) == {
            "logistic_regression__none", "decision_tree__none",
            "logistic_regression__k_smoteenn", "decision_tree__k_smoteenn",
        }

        # --- fold_metrics.csv ---
        folds = pd.read_csv(out_dir / "fold_metrics.csv")
        assert len(folds) == 8  # 4 combos x 2 folds
        assert {"model_key", "model_name", "resampling", "fold", "n_val",
                "threshold", "brier", "roc_auc", "pr_auc", "precision",
                "recall", "f1"}.issubset(set(folds.columns))
        # Fold sizes sum to the full dataset per combo.
        per_combo = folds.groupby("model_key")["n_val"].sum()
        assert (per_combo == N_ROWS).all()

        # --- pr_curves.csv ---
        curves = pd.read_csv(out_dir / "pr_curves.csv")
        assert {"model_key", "threshold", "precision", "recall"}.issubset(
            set(curves.columns)
        )
        counts = curves.groupby("model_key").size()
        assert set(counts.index) == set(comparison["model_key"])
        assert (counts <= run_experiments.PR_CURVE_MAX_POINTS).all()

        # --- threshold_grids.csv (per-model hybrid grids) ---
        grids = pd.read_csv(out_dir / "threshold_grids.csv")
        assert {"model_key", "threshold", "tn", "fp", "fn", "tp", "precision",
                "recall", "f1", "fn_amount_sum", "tp_amount_sum"}.issubset(
            set(grids.columns)
        )
        shared = run_experiments.build_shared_grid()
        per_model_meta = meta["threshold_grids"]["per_model"]
        assert set(per_model_meta) == set(grids["model_key"].unique())
        for key, sub in grids.groupby("model_key"):
            thr = sub["threshold"].to_numpy()
            # Sorted, unique, finite, within [0, 1]; count matches meta.
            assert np.all(np.diff(thr) > 0)
            assert np.isfinite(thr).all()
            assert thr.min() >= 0.0 and thr.max() <= 1.0
            assert len(thr) == per_model_meta[key]["n_thresholds"]
            # Shared backbone fully contained (exact CSV float round-trip).
            assert np.isin(shared, thr).all()
            # Fine high-probability tail present for every model.
            assert (thr > 0.98).any()
            # Caught + missed fraud dollars must reconstruct total fraud amount.
            assert np.allclose(sub["tp_amount_sum"] + sub["fn_amount_sum"],
                               sub["tp_amount_sum"].max())

        # --- Tier 2: temporal / calibration / drift / oos present, no SHAP file
        # (no xgboost model selected).
        for name in ["temporal_comparison.csv", "calibration_curves.csv",
                     "drift_report.csv", "day1_vs_day2_drift.csv",
                     "oos_thresholds.csv"]:
            assert (out_dir / name).exists(), f"missing {name}"
        assert not (out_dir / "feature_importance.csv").exists()

        temporal = pd.read_csv(out_dir / "temporal_comparison.csv")
        assert len(temporal) == 2  # one row per selected model
        assert {"model_name", "resampling", "n_train", "n_test", "threshold",
                "train_precision", "train_recall", "train_f1", "train_total_cost",
                "test_precision", "test_recall", "test_f1",
                "test_total_cost", "test_net_benefit"}.issubset(set(temporal.columns))
        assert (temporal["resampling"] == "none").all()
        assert (temporal["n_train"] + temporal["n_test"] == N_ROWS).all()
        # Train-side columns come from the inner-CV out-of-fold selection.
        assert temporal[["train_precision", "train_recall", "train_f1",
                         "train_total_cost"]].notna().all().all()
        assert (temporal["threshold"] >= 0).all() and (temporal["threshold"] <= 1).all()

        cal = pd.read_csv(out_dir / "calibration_curves.csv")
        assert {"model_name", "method", "mean_predicted_prob",
                "fraction_of_positives"}.issubset(set(cal.columns))
        assert set(cal["method"]) == {"raw", "sigmoid", "isotonic"}
        assert set(cal["model_name"]) == {"logistic_regression", "decision_tree"}

        drift = pd.read_csv(out_dir / "drift_report.csv")
        assert len(drift) == 30  # Amount + TimeOfDay + V1..V28
        assert {"column", "psi", "status", "ks_stat", "p_value", "ref_mean",
                "curr_mean", "mean_shift"}.issubset(set(drift.columns))
        assert set(drift["status"]) <= {"stable", "moderate", "significant"}
        assert (np.diff(drift["psi"].to_numpy()) <= 0).all()  # worst first

        # --- day1_vs_day2_drift.csv: balanced 24h-cycle split of the full frame
        # (fixture Time spans 48h, so both partitions are non-empty).
        day12 = pd.read_csv(out_dir / "day1_vs_day2_drift.csv")
        assert len(day12) == 30  # Amount + TimeOfDay + V1..V28
        assert {"column", "psi", "status", "ks_stat", "p_value", "ref_mean",
                "curr_mean", "mean_shift"}.issubset(set(day12.columns))
        assert set(day12["status"]) <= {"stable", "moderate", "significant"}
        assert (np.diff(day12["psi"].to_numpy()) <= 0).all()  # worst first

        oos = pd.read_csv(out_dir / "oos_thresholds.csv")
        assert {"model_key", "fold", "threshold", "tp", "fp", "fn", "tn",
                "precision", "recall", "f1", "total_cost",
                "net_benefit"}.issubset(set(oos.columns))
        assert len(oos) == 8  # 4 combos x 2 folds
        assert oos["net_benefit"].notna().all()  # payments cost model active

        # --- meta Tier 2 sections ---
        assert meta["temporal"]["cutoff_hours"] == 36.0
        assert meta["temporal"]["n_train"] + meta["temporal"]["n_test"] == N_ROWS
        # Inner-CV out-of-fold threshold selection is recorded in the meta.
        assert meta["temporal"]["threshold_selection"] == "inner_cv_oof"
        assert meta["temporal"]["inner_splits"] == 3  # default (not --quick)
        assert "inner-CV" in meta["temporal"]["policy"]
        assert meta["calibration"]["cv"] == 3  # not --quick
        assert len(meta["calibration"]["brier"]) == 6  # 2 models x 3 methods
        counts = meta["drift"]["status_counts"]
        assert counts["stable"] + counts["moderate"] + counts["significant"] == 30
        # Day-1 vs Day-2 drift section: both partitions cover the full frame.
        d12_meta = meta["drift"]["day1_vs_day2"]
        assert d12_meta["status"] == "done"
        assert d12_meta["cutoff_seconds"] == 24 * 3600.0
        assert d12_meta["n_day1"] + d12_meta["n_day2"] == N_ROWS
        assert d12_meta["n_day1"] > 0 and d12_meta["n_day2"] > 0
        d12_counts = d12_meta["status_counts"]
        assert d12_counts["stable"] + d12_counts["moderate"] + d12_counts["significant"] == 30
        assert set(meta["per_model_seconds"]) == set(comparison["model_key"])
        assert set(meta["oos_thresholds"]) == set(comparison["model_key"])
        assert meta["shap"]["status"] == "no xgboost models selected"
        assert "adverse-action" in meta["shap"]["caveat"]

    def test_tier2_artifacts_with_xgboost(self, synthetic_csv, tmp_path):
        out_dir = tmp_path / "artifacts_xgb"
        rc = run_cli(synthetic_csv, out_dir, extra_args=[
            "--models", "logistic_regression,xgboost",
            "--modes", "none",
            "--shap-max-rows", "300",
        ])
        assert rc == 0

        # All 11 artifacts written when an xgboost model is selected.
        for name in TIER1_FILES + TIER2_FILES:
            assert (out_dir / name).exists(), f"missing {name}"

        meta = json.loads((out_dir / "experiment_meta.json").read_text())
        assert meta["failures"] == []
        assert meta["shap"]["status"] == "done"
        assert meta["shap"]["models"] == ["xgboost"]
        assert meta["shap"]["max_rows"] == 300

        comparison = pd.read_csv(out_dir / "model_comparison.csv")
        assert len(comparison) == 2  # 2 models x 1 mode
        required = ["pr_auc", "roc_auc", "precision", "recall", "f1",
                    "optimal_threshold", "total_cost", "pr_auc_fold_std"]
        assert comparison[required].notna().all().all()

        folds = pd.read_csv(out_dir / "fold_metrics.csv")
        assert len(folds) == 4  # 2 combos x 2 folds
        assert folds[["threshold", "brier"]].notna().all().all()

        imp = pd.read_csv(out_dir / "feature_importance.csv")
        assert {"model_name", "feature", "mean_abs_shap",
                "mean_shap"}.issubset(set(imp.columns))
        assert set(imp["model_name"]) == {"xgboost"}
        assert len(imp) == len(meta["feature_columns"])  # one row per feature
        assert (np.diff(imp["mean_abs_shap"].to_numpy()) <= 0).all()  # sorted desc

        temporal = pd.read_csv(out_dir / "temporal_comparison.csv")
        assert len(temporal) == 2
        assert temporal[["threshold", "test_precision", "test_recall", "test_f1",
                         "test_total_cost", "test_net_benefit"]].notna().all().all()

        cal = pd.read_csv(out_dir / "calibration_curves.csv")
        assert set(cal["model_name"]) == {"logistic_regression", "xgboost"}
        assert set(cal["method"]) == {"raw", "sigmoid", "isotonic"}

        oos = pd.read_csv(out_dir / "oos_thresholds.csv")
        assert len(oos) == 4  # 2 combos x 2 folds
        for key in meta["oos_thresholds"]:
            assert meta["oos_thresholds"][key]["cost_model"] == "payments"

    def test_sample_rows_subsample(self, synthetic_csv, tmp_path):
        out_dir = tmp_path / "artifacts_sampled"
        rc = run_experiments.main(
            [
                "--input-path", str(synthetic_csv),
                "--output-dir", str(out_dir),
                "--models", "logistic_regression",
                "--modes", "none",
                "--n-splits", "2",
                "--sample-rows", "300",
                "--n-jobs", "1",
                "--random-state", "7",
                "--cache-out", "none",
            ]
        )
        assert rc == 0

        meta = json.loads((out_dir / "experiment_meta.json").read_text())
        assert meta["dataset"]["n_rows_used"] == 300
        assert meta["cli"]["sample_rows"] == 300
        # Full-dataset counts still recorded alongside the subsample.
        assert meta["dataset"]["raw_rows"] == N_ROWS
        assert meta["dataset"]["clean_rows"] == N_ROWS
        assert meta["failures"] == []

        # EDA stays on the full clean dataset (not the subsample).
        eda = json.loads((out_dir / "eda_summary.json").read_text())
        assert eda["clean_rows"] == N_ROWS
        assert eda["fraud_count"] == N_FRAUD

        # Fold validation sizes sum to the sampled row count.
        folds = pd.read_csv(out_dir / "fold_metrics.csv")
        assert len(folds) == 2  # 1 combo x 2 folds
        assert folds["n_val"].sum() == 300
        assert (folds["n_val"] == 150).all()

        # Temporal split uses the SUBSAMPLED raw_time; drift uses the FULL frame.
        assert meta["temporal"]["n_train"] + meta["temporal"]["n_test"] == 300
        assert meta["drift"]["n_reference"] + meta["drift"]["n_current"] == N_ROWS
        # No xgboost selected -> no SHAP artifact.
        assert not (out_dir / "feature_importance.csv").exists()
        assert meta["shap"]["status"] == "no xgboost models selected"

    def test_skip_flags_produce_no_files(self, synthetic_csv, tmp_path):
        out_dir = tmp_path / "artifacts_skips"
        rc = run_cli(synthetic_csv, out_dir, extra_args=[
            "--models", "logistic_regression",
            "--modes", "none",
            "--skip-temporal", "--skip-calibration", "--skip-shap", "--skip-drift",
        ])
        assert rc == 0
        for name in ["temporal_comparison.csv", "calibration_curves.csv",
                     "feature_importance.csv", "drift_report.csv",
                     "day1_vs_day2_drift.csv"]:
            assert not (out_dir / name).exists(), f"unexpected {name}"
        # oos_thresholds is not skippable: it comes from the main suite.
        assert (out_dir / "oos_thresholds.csv").exists()
        meta = json.loads((out_dir / "experiment_meta.json").read_text())
        assert meta["failures"] == []
        assert "temporal" not in meta
        assert "calibration" not in meta
        assert "drift" not in meta
        assert meta["shap"]["status"] == "skipped (--skip-shap)"

    def test_quick_flag_overrides(self):
        args = run_experiments.parse_args(["--quick"])
        assert args.n_splits == 2
        assert args.sample_rows == 10000
        assert args.mode_list == ["none", "k_smoteenn"]
        assert args.calibration_cv == 2
        assert len(args.model_list) == 7  # default: all extended-registry keys
        # Tier 2 defaults.
        assert args.temporal_cutoff_hours == 36.0
        assert args.temporal_inner_splits == 2  # quick -> small inner CV
        assert args.review_cost == 10.0
        assert args.chargeback_fee == 20.0
        assert args.decline_cost == 5.0
        assert args.shap_max_rows == 2000
        assert not args.skip_temporal
        assert not args.skip_calibration
        assert not args.skip_shap
        assert not args.skip_drift
        # Explicit flags win over --quick defaults.
        args2 = run_experiments.parse_args(["--quick", "--n-splits", "5"])
        assert args2.n_splits == 5
        assert args2.calibration_cv == 2  # still quick -> small calibration CV
        assert args2.temporal_inner_splits == 2  # still quick -> small inner CV
        # temporal_inner_splits sentinel: default 3 outside --quick, explicit wins.
        assert run_experiments.parse_args([]).temporal_inner_splits == 3
        assert run_experiments.parse_args(
            ["--temporal-inner-splits", "4"]
        ).temporal_inner_splits == 4
        assert run_experiments.parse_args(
            ["--quick", "--temporal-inner-splits", "5"]
        ).temporal_inner_splits == 5
        # OOF cache resolution: skipped under --quick; default path otherwise;
        # 'none' (any case) disables; an explicit path always wins.
        assert args.cache_out is None  # --quick -> no cache
        assert run_experiments.parse_args([]).cache_out == "data/processed/oof_cache.npz"
        assert run_experiments.parse_args(["--cache-out", "none"]).cache_out is None
        assert run_experiments.parse_args(["--cache-out", "NONE"]).cache_out is None
        assert run_experiments.parse_args(
            ["--quick", "--cache-out", "custom.npz"]
        ).cache_out == "custom.npz"

    def test_invalid_model_rejected(self):
        with pytest.raises(SystemExit):
            run_experiments.parse_args(["--models", "not_a_model"])

    def test_extended_models_accepted(self):
        args = run_experiments.parse_args(
            ["--models", "amount_only_lr,xgboost_weighted"]
        )
        assert args.model_list == ["amount_only_lr", "xgboost_weighted"]

    def test_oof_cache_and_threshold_rebuild(self, synthetic_csv, tmp_path):
        out_dir = tmp_path / "artifacts_cache"
        cache_path = tmp_path / "cache" / "oof_cache.npz"
        rc = run_cli(synthetic_csv, out_dir, extra_args=[
            "--cache-out", str(cache_path),
        ])
        assert rc == 0
        assert cache_path.exists()

        # Cache contents: labels, amounts, raw time, fold ids, per-model OOF.
        cache = np.load(cache_path, allow_pickle=False)
        assert cache["y"].size == N_ROWS
        assert cache["amounts"].size == N_ROWS
        assert cache["raw_time"].size == N_ROWS
        assert cache["fold_ids"].size == N_ROWS
        cache_meta = json.loads(str(cache["meta"]))
        expected_keys = {
            "logistic_regression__none", "decision_tree__none",
            "logistic_regression__k_smoteenn", "decision_tree__k_smoteenn",
        }
        assert set(cache_meta["model_keys"]) == expected_keys
        for key in cache_meta["model_keys"]:
            prob = cache[f"oof_prob__{run_experiments.sanitize_key(key)}"]
            assert prob.size == N_ROWS
            assert np.isfinite(prob).all()

        meta = json.loads((out_dir / "experiment_meta.json").read_text())
        assert meta["threshold_grids"]["components"]["shared_backbone_points"] == 280
        assert set(meta["threshold_grids"]["per_model"]) == expected_keys

        # Temporal OOF keys share the SAME cache as the CV oof_prob__* arrays.
        assert set(cache_meta["temporal_keys"]) == {
            run_experiments.sanitize_key("logistic_regression"),
            run_experiments.sanitize_key("decision_tree"),
        }
        n_train = meta["temporal"]["n_train"]
        n_test = meta["temporal"]["n_test"]
        for model in ("logistic_regression", "decision_tree"):
            key = run_experiments.sanitize_key(model)
            inner_oof = cache[f"temporal_inner_oof__{key}"]
            test_prob = cache[f"temporal_test_prob__{key}"]
            assert inner_oof.size == n_train
            assert test_prob.size == n_test
            assert np.isfinite(inner_oof).all() and np.isfinite(test_prob).all()
            # OOF train probs must cover every train row (inner folds are disjoint).
            assert (inner_oof > 0).any()

        # Rebuild from cache: identical grids, meta updated in place, no retraining.
        grids_before = pd.read_csv(out_dir / "threshold_grids.csv")
        rc2 = run_experiments.main([
            "--rebuild-thresholds-from-cache", str(cache_path),
            "--output-dir", str(out_dir),
        ])
        assert rc2 == 0
        grids_after = pd.read_csv(out_dir / "threshold_grids.csv")
        pd.testing.assert_frame_equal(grids_before, grids_after)

        meta2 = json.loads((out_dir / "experiment_meta.json").read_text())
        assert meta2["threshold_grids"] == meta["threshold_grids"]
        assert meta2["threshold_rebuild"]["cache"] == str(cache_path)
        # Unrelated sections of the original meta are preserved.
        assert meta2["dataset"]["n_rows_used"] == N_ROWS
        assert "temporal" in meta2
        assert meta2["failures"] == []


class TestBuildHybridThresholds:
    def test_compressed_probabilities_resolve_intermediate_volumes(self):
        # Saturated OOF probabilities: all mass compressed in [0.995, 0.99999].
        # A descending ramp keeps every in-band threshold distinct so
        # intermediate alert volumes are resolvable (not all-or-nothing).
        n = 5000
        y_prob = 1.0 - np.linspace(1e-5, 5e-3, n)
        shared = run_experiments.build_shared_grid()
        thr = build_hybrid_thresholds(y_prob, shared)

        # Sorted, unique, finite, within [0, 1], within the ~350-point budget.
        assert np.all(np.diff(thr) > 0)
        assert np.isfinite(thr).all()
        assert thr.min() >= 0.0 and thr.max() <= 1.0
        assert len(thr) <= 350

        # Exact alert-rate anchors present, unrounded.
        targets = np.asarray([5, 10, 15, 20, 25, 35, 50, 65, 80, 100,
                              125, 150, 175, 200, 225, 250, 300, 350, 400,
                              500, 600, 800, 1000], dtype=float)
        for target in targets:
            anchor = 1.0 - (target * 2.0) / n
            assert np.isclose(thr, anchor, rtol=0, atol=1e-12).any()

        # Fine tail endpoints survive without rounding.
        assert (thr == 1.0 - 1e-6).any()
        assert (thr == 1.0 - 1e-7).any()

        # >= 15 grid points inside the compressed band.
        in_band = thr[(thr >= 0.995) & (thr <= 1.0)]
        assert len(in_band) >= 15

        # Alert counts are monotone non-increasing and resolve at least 5
        # distinct intermediate volumes strictly inside the band.
        counts = (y_prob[:, None] >= thr[None, :]).sum(axis=0)
        assert np.all(np.diff(counts) <= 0)
        band = (thr > 0.995) & (thr < 1.0)
        intermediate = counts[band]
        intermediate = intermediate[(intermediate > 0) & (intermediate < n)]
        assert len(np.unique(intermediate)) >= 5