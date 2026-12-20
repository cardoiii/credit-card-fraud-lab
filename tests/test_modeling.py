"""Tests for credit_card_fraud_lab.modeling on a tiny synthetic fixture.

Never reads data/raw/creditcard.csv. The fixture is cleanly separable
(V1 shifts by +/-2 per class) with 30 minority rows so KMeansSMOTE + ENN
finish in well under a second per fold.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import StratifiedKFold

from credit_card_fraud_lab.modeling import (
    DEFAULT_SCALE_CANDIDATES,
    build_model_registry,
    build_pipeline,
    compare_models,
    make_preprocessor,
    run_cv_experiment,
)

N_MINOR = 30
N_MAJ = 90
SCALE_COLS = ["Time", "Amount", "TimeOfDay"]


def make_fixture(seed: int = 7) -> tuple[pd.DataFrame, pd.Series]:
    """Separable binary fixture: V1 ~ N(2, 0.5) fraud vs N(-2, 0.5) legit."""
    rng = np.random.default_rng(seed)
    n = N_MINOR + N_MAJ
    y = np.concatenate([np.ones(N_MINOR), np.zeros(N_MAJ)])
    y = y[rng.permutation(n)]
    v1 = np.where(y == 1, rng.normal(2.0, 0.5, n), rng.normal(-2.0, 0.5, n))
    time_s = rng.uniform(0.0, 172800.0, n)
    X = pd.DataFrame(
        {
            "Time": time_s,
            "Amount": rng.uniform(0.0, 100.0, n),
            "TimeOfDay": time_s % 86400,
            "V1": v1,
            "V2": rng.normal(0.0, 1.0, n),
        }
    )
    return X, pd.Series(y, name="Class")


FAST_KMSMOTE = {"kmeans_estimator": 3, "cluster_balance_threshold": 0.1}


@pytest.fixture()
def data():
    return make_fixture()


class TestBuildPipeline:
    def test_all_registry_models_and_unknown_mode(self, data):
        X, y = data
        registry = build_model_registry(random_state=42, n_jobs=1)
        assert set(registry) == {
            "logistic_regression",
            "decision_tree",
            "random_forest",
            "xgboost",
        }
        # sklearn 1.10: alpha/l1_ratio, never C. xgboost 3.x: eval_metric in ctor.
        lr = registry["logistic_regression"].get_params()
        assert (lr["alpha"], lr["l1_ratio"], lr["max_iter"]) == (1.0, 0.0, 1000)
        xgb = registry["xgboost"].get_params()
        assert (xgb["n_estimators"], xgb["eval_metric"]) == (200, "logloss")

        cols = list(X.columns)
        for name, est in registry.items():
            pipe = build_pipeline(est, cols, resampling="none")
            assert isinstance(pipe, ImbPipeline)
            assert [step[0] for step in pipe.steps] == ["preprocess", "model"]
            assert pipe.steps[-1][1] is est

        # k_smoteenn inserts smote + enn between preprocess and model.
        pipe = build_pipeline(
            registry["decision_tree"],
            cols,
            resampling="k_smoteenn",
            kmeans_smote_kwargs=FAST_KMSMOTE,
            enn_kwargs={"n_neighbors": 3},
        )
        assert [step[0] for step in pipe.steps] == ["preprocess", "smote", "enn", "model"]

        with pytest.raises(ValueError, match="Unknown resampling"):
            build_pipeline(registry["decision_tree"], cols, resampling="bogus")

        with pytest.raises(ValueError, match="Unknown model_name"):
            run_cv_experiment(X, y, "not_a_model")


class TestMakePreprocessor:
    def test_passthrough_intact_and_missing_raw_time(self, data):
        # drop_raw_time=True shape: no Time column at all.
        n = 20
        X = pd.DataFrame(
            {
                "V1": np.arange(n, dtype=float),
                "V2": np.arange(n, dtype=float) * 2,
                "TimeSin": np.linspace(0.0, 1.0, n),
                "TimeCos": np.linspace(1.0, 0.0, n),
                "Amount": np.linspace(0.0, 10.0, n),
            }
        )
        cols = ["V1", "V2", "TimeSin", "TimeCos", "Amount"]
        pre = make_preprocessor(cols)
        Xt = pre.fit_transform(X)
        assert Xt.shape == (n, 5)
        # Only Amount is scaled (intersection with DEFAULT_SCALE_CANDIDATES).
        expected = (X["Amount"] - X["Amount"].mean()) / X["Amount"].std(ddof=0)
        np.testing.assert_allclose(Xt[:, 0], expected)
        # Remainder keeps original column order, untouched.
        np.testing.assert_allclose(
            Xt[:, 1:], X[["V1", "V2", "TimeSin", "TimeCos"]].to_numpy()
        )

        # Full fixture columns: Time/Amount/TimeOfDay scaled, V columns untouched.
        Xf, _ = data
        assert DEFAULT_SCALE_CANDIDATES == ("Time", "Amount", "TimeOfDay")
        pre2 = make_preprocessor(list(Xf.columns))
        Xt2 = pre2.fit_transform(Xf)
        np.testing.assert_allclose(Xt2.mean(axis=0)[:3], np.zeros(3), atol=1e-12)
        np.testing.assert_allclose(Xt2.std(axis=0)[:3], np.ones(3), atol=1e-12)
        np.testing.assert_allclose(Xt2[:, 3:], Xf[["V1", "V2"]].to_numpy())

        # Narrow candidates: TimeOfDay stays in the passthrough block.
        pre3 = make_preprocessor(list(Xf.columns), scale_candidates=("Amount",))
        Xt3 = pre3.fit_transform(Xf)
        np.testing.assert_allclose(
            Xt3[:, 1:], Xf[["Time", "TimeOfDay", "V1", "V2"]].to_numpy()
        )


class TestNoLeakage:
    def test_scaler_fits_on_train_only(self, data):
        X, y = data
        tr_idx, va_idx = next(
            iter(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y))
        )
        pipe = build_pipeline(
            build_model_registry()["logistic_regression"], list(X.columns)
        )
        pipe.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        scaler = pipe.named_steps["preprocess"].named_transformers_["scaler"]

        train_mean = X.iloc[tr_idx][SCALE_COLS].mean().to_numpy()
        train_std = X.iloc[tr_idx][SCALE_COLS].std(ddof=0).to_numpy()
        full_mean = X[SCALE_COLS].mean().to_numpy()
        np.testing.assert_allclose(scaler.mean_, train_mean)
        np.testing.assert_allclose(scaler.scale_, train_std)
        # The fitted scaler must NOT match statistics of the full dataset.
        assert not np.allclose(scaler.mean_, full_mean)
        assert len(va_idx) > 0


class TestStratifiedKFoldBalance:
    def test_class_balance_across_folds(self, data):
        X, y = data
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        minor_counts, val_sizes = [], []
        for _, va_idx in skf.split(X, y):
            minor_counts.append(int(y.iloc[va_idx].sum()))
            val_sizes.append(len(va_idx))
        # 30 minorities / 5 folds -> 6 per fold; 120 rows / 5 -> 24 per fold.
        assert all(abs(c - N_MINOR / 5) <= 1 for c in minor_counts)
        assert all(size == len(y) // 5 for size in val_sizes)


class TestRunCVExperiment:
    def test_k_smoteenn_oof_probabilities(self, data):
        X, y = data
        t0 = time.perf_counter()
        res = run_cv_experiment(
            X,
            y,
            "logistic_regression",
            resampling="k_smoteenn",
            kmeans_smote_kwargs=FAST_KMSMOTE,
            enn_kwargs={"n_neighbors": 3},
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 5.0

        p = res["oof_prob"]
        assert isinstance(p, np.ndarray)
        assert p.ndim == 1 and len(p) == len(y)
        assert np.isfinite(p).all()
        assert ((p >= 0.0) & (p <= 1.0)).all()

        assert set(res) == {
            "model_name",
            "resampling",
            "oof_prob",
            "fold_metrics",
            "oof_summary",
            "optimal_cost",
        }
        assert res["model_name"] == "logistic_regression"
        assert res["resampling"] == "k_smoteenn"

        fold_metrics = res["fold_metrics"]
        assert len(fold_metrics) == 5
        assert int(fold_metrics["n_val"].sum()) == len(y)
        assert {"precision", "recall", "f1", "roc_auc", "pr_auc"}.issubset(
            set(fold_metrics.columns)
        )
        assert "pr_auc" in res["oof_summary"]
        assert "total_cost" in res["optimal_cost"]

        # Separable fixture: fraud rows must score higher than legit rows.
        y_arr = y.to_numpy()
        assert p[y_arr == 1].mean() > p[y_arr == 0].mean()


class TestCompareModels:
    def test_sorted_summary_and_result_keys(self, data):
        X, y = data
        summary, results = compare_models(
            X,
            y,
            models=("logistic_regression", "decision_tree"),
            resampling_modes=("none", "k_smoteenn"),
            kmeans_smote_kwargs=FAST_KMSMOTE,
        )
        expected_keys = {
            "logistic_regression__none",
            "decision_tree__none",
            "logistic_regression__k_smoteenn",
            "decision_tree__k_smoteenn",
        }
        assert set(results) == expected_keys
        for key, res in results.items():
            model, mode = key.split("__")
            assert res["model_name"] == model
            assert res["resampling"] == mode

        expected_cols = {
            "model_name",
            "resampling",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
            "optimal_threshold",
            "total_cost",
        }
        assert expected_cols.issubset(set(summary.columns))
        assert len(summary) == 4
        pr_auc = summary["pr_auc"].to_numpy()
        assert np.all(np.diff(pr_auc) <= 0)  # sorted by pr_auc descending