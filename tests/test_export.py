"""End-to-end test for scripts/run_experiments.py on a tiny synthetic CSV.

Runs the full CLI flow (load -> dedupe -> engineer -> CV -> artifacts) on a
few hundred synthetic rows; never touches data/raw/creditcard.csv.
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

N_ROWS = 600
N_FRAUD = 80


@pytest.fixture()
def synthetic_csv(tmp_path: Path) -> Path:
    rng = np.random.default_rng(11)
    y = np.concatenate([np.ones(N_FRAUD), np.zeros(N_ROWS - N_FRAUD)])
    y = y[rng.permutation(N_ROWS)]
    df = pd.DataFrame(
        {
            "Time": rng.uniform(0.0, 172800.0, N_ROWS),
            "V1": np.where(y == 1, rng.normal(2.0, 0.5, N_ROWS), rng.normal(-2.0, 0.5, N_ROWS)),
            "V2": rng.normal(0.0, 1.0, N_ROWS),
            "Amount": rng.uniform(0.5, 200.0, N_ROWS),
            "Class": y,
        }
    )
    path = tmp_path / "synthetic.csv"
    df.to_csv(path, index=False)
    return path


def run_cli(csv_path: Path, out_dir: Path) -> int:
    return run_experiments.main(
        [
            "--input-path", str(csv_path),
            "--output-dir", str(out_dir),
            "--models", "logistic_regression,decision_tree",
            "--modes", "none,k_smoteenn",
            "--n-splits", "2",
            "--random-state", "7",
            "--n-jobs", "1",
            "--kmeans-clusters", "3",
            "--cluster-balance-threshold", "0.05",
        ]
    )


class TestRunExperiments:
    def test_end_to_end_artifacts(self, synthetic_csv, tmp_path):
        out_dir = tmp_path / "artifacts"
        rc = run_cli(synthetic_csv, out_dir)
        assert rc == 0

        expected_files = [
            "eda_summary.json",
            "experiment_meta.json",
            "model_comparison.csv",
            "fold_metrics.csv",
            "pr_curves.csv",
            "threshold_grids.csv",
        ]
        for name in expected_files:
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
                "roc_auc", "pr_auc", "precision", "recall", "f1"}.issubset(
            set(folds.columns)
        )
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

        # --- threshold_grids.csv ---
        grids = pd.read_csv(out_dir / "threshold_grids.csv")
        assert {"model_key", "threshold", "tn", "fp", "fn", "tp", "precision",
                "recall", "f1", "fn_amount_sum", "tp_amount_sum"}.issubset(
            set(grids.columns)
        )
        n_unique = len(np.unique(np.concatenate([
            np.geomspace(1e-4, 0.05, 80), np.linspace(0.0, 1.0, 201)
        ])))
        assert len(grids) == 4 * n_unique  # one row per (combo, threshold)
        # Caught + missed fraud dollars must reconstruct total fraud amount.
        for key in grids["model_key"].unique():
            sub = grids[grids["model_key"] == key]
            assert np.allclose(sub["tp_amount_sum"] + sub["fn_amount_sum"],
                               sub["tp_amount_sum"].max())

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

    def test_quick_flag_overrides(self):
        args = run_experiments.parse_args(["--quick"])
        assert args.n_splits == 2
        assert args.sample_rows == 10000
        assert args.mode_list == ["none", "k_smoteenn"]
        # Explicit flags win over --quick defaults.
        args2 = run_experiments.parse_args(["--quick", "--n-splits", "5"])
        assert args2.n_splits == 5

    def test_invalid_model_rejected(self):
        with pytest.raises(SystemExit):
            run_experiments.parse_args(["--models", "not_a_model"])