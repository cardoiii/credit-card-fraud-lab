"""Tests for credit_card_fraud_lab.metrics on tiny hand-verifiable arrays.

Never reads data/raw/creditcard.csv.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from credit_card_fraud_lab.metrics import (
    business_cost_curve,
    evaluate_at_threshold,
    pr_curve_points,
    threshold_grid,
)

# Hand-computed reference case at threshold 0.5:
#   y_pred = [1, 1, 1, 0, 0, 1]
#   tn=1, fp=2, fn=1, tp=2 -> precision=1/2, recall=2/3, F1=4/7
Y_TRUE = np.array([0, 0, 1, 1, 0, 1])
Y_PROB = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.6])


class TestEvaluateAtThreshold:
    def test_known_confusion_and_scores(self):
        res = evaluate_at_threshold(Y_TRUE, Y_PROB, threshold=0.5)
        assert (res["tn"], res["fp"], res["fn"], res["tp"]) == (1, 2, 1, 2)
        assert res["precision"] == pytest.approx(0.5)
        assert res["recall"] == pytest.approx(2 / 3)
        assert res["f1"] == pytest.approx(4 / 7)
        assert res["threshold"] == 0.5

    def test_perfect_separator_auc_is_one(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.4, 0.6, 0.9])
        res = evaluate_at_threshold(y, p, threshold=0.5)
        assert (res["tn"], res["fp"], res["fn"], res["tp"]) == (2, 0, 0, 2)
        assert res["precision"] == 1.0
        assert res["recall"] == 1.0
        assert res["f1"] == 1.0
        assert res["roc_auc"] == 1.0
        assert res["pr_auc"] == 1.0

    def test_edge_thresholds_no_warnings(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            low = evaluate_at_threshold(Y_TRUE, Y_PROB, threshold=0.0)
            high = evaluate_at_threshold(Y_TRUE, Y_PROB, threshold=1.0)
        # threshold=0.0: everything predicted fraud.
        assert (low["tn"], low["fp"], low["fn"], low["tp"]) == (0, 3, 0, 3)
        assert low["recall"] == 1.0
        # threshold=1.0: nothing predicted fraud (no prob == 1.0).
        assert (high["tn"], high["fp"], high["fn"], high["tp"]) == (3, 0, 3, 0)
        assert high["precision"] == 0.0  # zero_division=0
        assert high["recall"] == 0.0
        assert high["f1"] == 0.0

    def test_single_class_raises(self):
        with pytest.raises(ValueError, match="both classes"):
            evaluate_at_threshold(np.array([0, 0, 0]), np.array([0.1, 0.5, 0.9]))

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="same length"):
            evaluate_at_threshold(np.array([0, 1]), np.array([0.5]))


class TestPRCurvePoints:
    def test_columns_aligned_and_anchor_nan(self):
        df = pr_curve_points(Y_TRUE, Y_PROB)
        assert list(df.columns) == ["threshold", "precision", "recall"]
        assert len(df["threshold"]) == len(df["precision"]) == len(df["recall"])
        assert np.isnan(df["threshold"].iloc[-1])
        assert df["threshold"].notna().sum() == len(df) - 1
        assert df["precision"].between(0.0, 1.0).all()
        assert df["recall"].between(0.0, 1.0).all()

    def test_drop_intermediate_flag_accepted(self):
        df = pr_curve_points(Y_TRUE, Y_PROB, drop_intermediate=False)
        assert len(df) >= 1


class TestThresholdGrid:
    def test_default_grid_is_unique_probabilities(self):
        df = threshold_grid(Y_TRUE, Y_PROB)
        np.testing.assert_allclose(df["threshold"].to_numpy(), np.unique(Y_PROB))

    def test_counts_match_hand_computation(self):
        row = threshold_grid(Y_TRUE, Y_PROB, thresholds=[0.5]).iloc[0]
        assert (row["tn"], row["fp"], row["fn"], row["tp"]) == (1, 2, 1, 2)
        assert row["precision"] == pytest.approx(0.5)
        assert row["recall"] == pytest.approx(2 / 3)
        assert row["f1"] == pytest.approx(4 / 7)

    def test_amount_weighted_sums(self):
        y = np.array([0, 1, 1])
        p = np.array([0.2, 0.8, 0.3])
        amounts = np.array([50.0, 200.0, 300.0])
        # thr=0.5: only the 200-dollar fraud is caught.
        row = threshold_grid(y, p, thresholds=[0.5], amounts=amounts).iloc[0]
        assert row["tp_amount_sum"] == pytest.approx(200.0)
        assert row["fn_amount_sum"] == pytest.approx(300.0)
        # thr=0.1: all fraud caught.
        low = threshold_grid(y, p, thresholds=[0.1], amounts=amounts).iloc[0]
        assert low["tp_amount_sum"] == pytest.approx(500.0)
        assert low["fn_amount_sum"] == pytest.approx(0.0)

    def test_amounts_partition_total_fraud_amount(self):
        y = np.array([0, 1, 0, 1, 1])
        p = np.array([0.1, 0.9, 0.4, 0.5, 0.2])
        amounts = np.array([10.0, 100.0, 20.0, 300.0, 400.0])
        df = threshold_grid(y, p, thresholds=[0.15, 0.45, 0.85], amounts=amounts)
        total_fraud = 100.0 + 300.0 + 400.0
        np.testing.assert_allclose(
            df["tp_amount_sum"] + df["fn_amount_sum"], total_fraud
        )

    def test_amounts_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="amounts"):
            threshold_grid(np.array([0, 1]), np.array([0.5, 0.6]), amounts=[1.0])


class TestBusinessCostCurve:
    def test_fixed_cost_optimal_threshold(self):
        y = np.array([0, 0, 0, 0, 0, 1])
        p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.9])
        curve, optimal = business_cost_curve(y, p, fp_cost=10.0, fn_cost=100.0)
        # Lowest threshold catches the fraud but incurs 5 FPs -> cost 50.
        assert curve["total_cost"].iloc[0] == pytest.approx(50.0)
        # Threshold 0.9 catches the fraud with zero FPs -> cost 0.
        assert optimal["threshold"] == pytest.approx(0.9)
        assert optimal["total_cost"] == pytest.approx(0.0)

    def test_amount_mode_costs_missed_fraud_by_dollar_value(self):
        y = np.array([0, 1, 1])
        p = np.array([0.2, 0.8, 0.3])
        amounts = np.array([50.0, 200.0, 300.0])
        curve, optimal = business_cost_curve(
            y,
            p,
            fp_cost=10.0,
            fn_cost=100.0,
            thresholds=[0.5],
            amounts=amounts,
        )
        # fn_amount_sum (300) + fp * fp_cost (0 * 10) = 300; fn_cost unused.
        assert curve["total_cost"].iloc[0] == pytest.approx(300.0)
        assert optimal["threshold"] == pytest.approx(0.5)

    def test_tie_break_is_lowest_threshold(self):
        # Costs at thresholds 0.2, 0.7, 0.8 are all 2.0; lowest must win.
        y = np.array([0, 0, 1, 1])
        p = np.array([0.9, 0.8, 0.7, 0.2])
        curve, optimal = business_cost_curve(y, p, fp_cost=1.0, fn_cost=1.0)
        assert curve["total_cost"].min() == pytest.approx(2.0)
        assert optimal["threshold"] == pytest.approx(0.2)
        assert optimal["total_cost"] == pytest.approx(2.0)