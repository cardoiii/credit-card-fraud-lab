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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from credit_card_fraud_lab.modeling import (
    DEFAULT_SCALE_CANDIDATES,
    build_estimator_pipeline,
    build_extended_model_registry,
    build_model_registry,
    build_pipeline,
    compare_models,
    compute_xgb_treeshap,
    fit_and_predict_calibrated,
    make_preprocessor,
    make_temporal_split,
    run_cv_experiment,
    run_cv_suite_cached,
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


class TestExtendedRegistry:
    def test_original_four_keys_intact(self):
        # build_model_registry must stay at exactly 4 keys (old tests/CLI).
        reg = build_model_registry()
        assert set(reg) == {
            "logistic_regression",
            "decision_tree",
            "random_forest",
            "xgboost",
        }

    def test_extended_has_seven_keys_including_originals(self):
        ext = build_extended_model_registry(random_state=42, n_jobs=1, scale_pos_weight=3.0)
        assert set(ext) == {
            "logistic_regression",
            "decision_tree",
            "random_forest",
            "xgboost",
            "amount_only_lr",
            "logistic_regression_balanced",
            "xgboost_weighted",
        }
        assert ext["logistic_regression_balanced"].get_params()["class_weight"] == "balanced"
        assert ext["xgboost_weighted"].get_params()["scale_pos_weight"] == 3.0
        p = ext["amount_only_lr"].get_params()
        assert (p["alpha"], p["l1_ratio"], p["max_iter"]) == (1.0, 0.0, 1000)

    def test_xgboost_max_delta_step_set_on_all_builders(self):
        # max_delta_step=1 bounds leaf log-odds updates to prevent
        # Newton-step overshoot (float32 logit underflow) under extreme
        # class imbalance; every XGBClassifier builder must carry it.
        reg = build_model_registry()
        assert isinstance(reg["xgboost"], XGBClassifier)
        assert reg["xgboost"].get_params()["max_delta_step"] == 1
        ext = build_extended_model_registry(scale_pos_weight=3.0)
        assert isinstance(ext["xgboost"], XGBClassifier)
        assert ext["xgboost"].get_params()["max_delta_step"] == 1
        assert isinstance(ext["xgboost_weighted"], XGBClassifier)
        assert ext["xgboost_weighted"].get_params()["max_delta_step"] == 1


class TestAmountOnlyLR:
    def test_pipeline_uses_only_amount_column(self, data):
        X, y = data
        pipe = build_estimator_pipeline("amount_only_lr", list(X.columns))
        pipe.fit(X, y)
        # imblearn Pipeline has no fit_transform; exercise the preprocess step.
        Xt = pipe.named_steps["preprocess"].transform(X)
        # Only Amount survives (remainder="drop"), so shape is (n_rows, 1).
        assert Xt.shape == (len(X), 1)
        amt = X["Amount"].to_numpy()
        expected = (amt - amt.mean()) / amt.std(ddof=0)
        np.testing.assert_allclose(Xt[:, 0], expected)

    def test_rejects_resampling(self, data):
        X, y = data
        with pytest.raises(ValueError, match="amount_only_lr"):
            build_estimator_pipeline(
                "amount_only_lr", list(X.columns), resampling="k_smoteenn"
            )

    def test_scale_pos_weight_from_y_train(self, data):
        X, y = data
        pipe = build_estimator_pipeline(
            "xgboost_weighted", list(X.columns), y_train=y.to_numpy()
        )
        # 90 negatives / 30 positives -> 3.0
        assert pipe.steps[-1][1].get_params()["scale_pos_weight"] == pytest.approx(3.0)


class TestTemporalSplit:
    def test_splits_strictly_by_cutoff(self):
        cutoff = 36 * 3600  # 129600
        raw_time = np.array([0.0, 100.0, cutoff - 1, cutoff, cutoff + 1, 200000.0])
        tr, te = make_temporal_split(raw_time, cutoff_seconds=cutoff)
        np.testing.assert_array_equal(tr, [0, 1, 2])
        np.testing.assert_array_equal(te, [3, 4, 5])
        assert raw_time[tr].max() < cutoff
        assert raw_time[te].min() >= cutoff

    def test_raises_on_empty_partition(self):
        with pytest.raises(ValueError, match="empty test"):
            make_temporal_split(np.array([0.0, 1.0, 2.0]), cutoff_seconds=100.0)
        with pytest.raises(ValueError, match="empty training"):
            make_temporal_split(np.array([200.0, 300.0]), cutoff_seconds=100.0)


class TestRunCVSuiteCached:
    def test_resampling_once_per_fold_and_alignment(self, data, monkeypatch):
        import credit_card_fraud_lab.modeling as m

        counts = {"smote": 0, "enn": 0}
        RealKMS, RealENN = m.KMeansSMOTE, m.EditedNearestNeighbours

        class SpyKMS(RealKMS):
            def fit_resample(self, X, y):
                counts["smote"] += 1
                return super().fit_resample(X, y)

        class SpyENN(RealENN):
            def fit_resample(self, X, y):
                counts["enn"] += 1
                return super().fit_resample(X, y)

        monkeypatch.setattr(m, "KMeansSMOTE", SpyKMS)
        monkeypatch.setattr(m, "EditedNearestNeighbours", SpyENN)

        X, y = data
        summary, results = run_cv_suite_cached(
            X,
            y,
            models=("logistic_regression", "decision_tree"),
            resampling_modes=("k_smoteenn",),
            n_splits=5,
            kmeans_smote_kwargs=FAST_KMSMOTE,
            enn_kwargs={"n_neighbors": 3},
        )
        # Resampling fit ONCE per fold (5), NOT once per model per fold (10).
        assert counts["smote"] == 5
        assert counts["enn"] == 5

        assert set(results) == {
            "logistic_regression__k_smoteenn",
            "decision_tree__k_smoteenn",
        }
        for res in results.values():
            oof, fid = res["oof_prob"], res["fold_ids"]
            assert len(oof) == len(y) and len(fid) == len(y)
            assert np.isfinite(oof).all()
            assert ((oof >= 0) & (oof <= 1)).all()
            assert set(np.unique(fid)) == {0, 1, 2, 3, 4}
            sizes = [int((fid == k).sum()) for k in range(5)]
            assert all(s == len(y) // 5 for s in sizes)
            fm = res["fold_metrics"]
            assert {
                "pr_auc", "roc_auc", "brier", "precision", "recall", "f1", "n_val"
            }.issubset(set(fm.columns))
            assert int(fm["n_val"].sum()) == len(y)
            assert "brier" in res["oof_summary"]
            assert res["elapsed_seconds"] >= 0

        assert len(summary) == 2
        assert np.all(np.diff(summary["pr_auc"].to_numpy()) <= 0)

    def test_amount_only_lr_skips_resampling(self, data):
        X, y = data
        _, res_none = run_cv_suite_cached(
            X, y, models=("amount_only_lr",), resampling_modes=("none",), n_splits=3
        )
        _, res_smote = run_cv_suite_cached(
            X,
            y,
            models=("amount_only_lr",),
            resampling_modes=("k_smoteenn",),
            n_splits=3,
            kmeans_smote_kwargs=FAST_KMSMOTE,
        )
        # amount_only_lr ignores the resampling mode -> identical OOF probs.
        np.testing.assert_array_equal(
            res_none["amount_only_lr__none"]["oof_prob"],
            res_smote["amount_only_lr__k_smoteenn"]["oof_prob"],
        )
        assert ((res_none["amount_only_lr__none"]["oof_prob"] >= 0) & (
            res_none["amount_only_lr__none"]["oof_prob"] <= 1)).all()

    def test_progress_fn_called_per_fold(self, data):
        X, y = data
        msgs: list[str] = []
        run_cv_suite_cached(
            X,
            y,
            models=("logistic_regression",),
            resampling_modes=("none",),
            n_splits=3,
            progress_fn=msgs.append,
        )
        assert len(msgs) == 3  # one compact update per fold
        assert all("elapsed" in msg for msg in msgs)


class TestFitAndPredictCalibrated:
    def test_sigmoid_and_isotonic_probs_in_range(self, data):
        X, y = data
        est = LogisticRegression(alpha=1.0, l1_ratio=0.0, max_iter=1000, random_state=42)
        X_tr, X_ev, y_tr, y_ev = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        for method in ("sigmoid", "isotonic"):
            p = fit_and_predict_calibrated(est, X_tr, y_tr, X_ev, method=method, cv=3)
            assert p.ndim == 1 and len(p) == len(X_ev)
            assert np.isfinite(p).all()
            assert ((p >= 0) & (p <= 1)).all()

    def test_invalid_method_raises(self, data):
        X, y = data
        est = LogisticRegression(alpha=1.0, l1_ratio=0.0, max_iter=1000, random_state=42)
        with pytest.raises(ValueError, match="sigmoid"):
            fit_and_predict_calibrated(est, X, y, X, method="linear", cv=3)


class TestComputeXGBTreeSHAP:
    def test_shape_sorted_nonnegative_and_deterministic(self, data):
        X, y = data
        est = XGBClassifier(n_estimators=20, eval_metric="logloss", random_state=42, n_jobs=1)
        est.fit(X.to_numpy(), y.to_numpy())
        names = list(X.columns)
        df = compute_xgb_treeshap(est, X.to_numpy(), names, max_rows=30, random_state=42)
        assert list(df.columns) == ["feature", "mean_abs_shap", "mean_shap"]
        assert len(df) == len(names)
        assert set(df["feature"]) == set(names)
        assert (df["mean_abs_shap"] >= 0).all()
        assert np.all(np.diff(df["mean_abs_shap"].to_numpy()) <= 0)  # descending
        # deterministic subsample -> identical frame
        df2 = compute_xgb_treeshap(est, X.to_numpy(), names, max_rows=30, random_state=42)
        pd.testing.assert_frame_equal(df, df2)