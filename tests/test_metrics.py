"""Tests for credit_card_fraud_lab.metrics on tiny hand-verifiable arrays.

Never reads data/raw/creditcard.csv.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from credit_card_fraud_lab.metrics import (
    business_cost_curve,
    calibration_summary,
    evaluate_at_threshold,
    evaluate_oof_threshold_transfer,
    payments_cost_curve,
    pr_curve_points,
    recall_at_review_budget,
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


class TestPaymentsCostCurve:
    def test_hand_checked_components_and_net_benefit(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.9, 0.8, 0.7, 0.2])
        amounts = np.array([10.0, 20.0, 300.0, 400.0])
        curve, optimal = payments_cost_curve(
            y,
            p,
            amounts,
            review_cost=10.0,
            chargeback_fee=20.0,
            decline_cost=5.0,
            period_days=2.0,
            thresholds=[0.5],
        )
        row = curve.iloc[0]
        # thr=0.5 -> preds [1,1,1,0]: tp=1 ($300), fp=2, fn=1 ($400), tn=0.
        assert (row["tp"], row["fp"], row["fn"], row["tn"]) == (1, 2, 1, 0)
        assert row["alerts"] == 3
        assert row["reviewed_per_day"] == pytest.approx(1.5)
        assert row["missed_loss"] == pytest.approx(400.0 + 20.0)
        assert row["review_total"] == pytest.approx(30.0)
        assert row["false_decline_total"] == pytest.approx(10.0)
        assert row["total_cost"] == pytest.approx(420.0 + 30.0 + 10.0)
        # No-review baseline: $700 fraud dollars + 2 frauds * $20 fees.
        assert row["baseline_loss_no_review"] == pytest.approx(740.0)
        assert row["net_benefit"] == pytest.approx(
            row["baseline_loss_no_review"] - row["total_cost"]
        )
        assert optimal["threshold"] == pytest.approx(0.5)

    def test_optimal_is_min_cost_and_max_net_benefit(self):
        y = np.array([0, 0, 0, 0, 1])
        p = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
        amounts = np.array([5.0, 5.0, 5.0, 5.0, 100.0])
        curve, optimal = payments_cost_curve(
            y,
            p,
            amounts,
            review_cost=10.0,
            chargeback_fee=20.0,
            decline_cost=5.0,
            period_days=2.0,
        )
        # thr=0.9: one alert, no misses -> cost is just the $10 review.
        assert optimal["threshold"] == pytest.approx(0.9)
        assert optimal["total_cost"] == pytest.approx(10.0)
        assert optimal["total_cost"] == pytest.approx(curve["total_cost"].min())
        assert optimal["net_benefit"] == pytest.approx(curve["net_benefit"].max())

    def test_tie_break_lowest_threshold_even_unsorted_grid(self):
        # Both thresholds sit above every score: nothing predicted, equal cost.
        y = np.array([0, 1])
        p = np.array([0.1, 0.9])
        amounts = np.array([10.0, 100.0])
        curve, optimal = payments_cost_curve(
            y, p, amounts, thresholds=[0.99, 0.95]  # deliberately unsorted
        )
        assert curve["total_cost"].iloc[0] == pytest.approx(120.0)
        assert curve["total_cost"].iloc[1] == pytest.approx(120.0)
        assert optimal["threshold"] == pytest.approx(0.95)

    def test_amounts_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="amounts"):
            payments_cost_curve(np.array([0, 1]), np.array([0.5, 0.6]), amounts=[1.0])


def _budget_curve() -> pd.DataFrame:
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.7, 0.9])
    amounts = np.array([5.0, 5.0, 5.0, 50.0, 60.0])
    curve, _ = payments_cost_curve(
        y,
        p,
        amounts,
        review_cost=10.0,
        chargeback_fee=20.0,
        decline_cost=5.0,
        period_days=2.0,
        thresholds=[0.05, 0.35, 0.55, 0.65, 0.85],
    )
    return curve


class TestRecallAtReviewBudget:
    def test_loose_budget_maximizes_recall_then_precision(self):
        curve = _budget_curve()
        res = recall_at_review_budget(curve, max_reviews_per_day=2.5)
        # recall=1.0 ties at thr 0.05/0.35/0.55/0.65; highest precision
        # (2/2 at thr 0.65) breaks the tie.
        assert res["threshold"] == pytest.approx(0.65)
        assert res["recall"] == pytest.approx(1.0)
        assert res["precision"] == pytest.approx(1.0)
        assert res["reviewed_per_day"] == pytest.approx(1.0)
        assert res["net_benefit"] is not None

    def test_tight_budget_forces_high_threshold(self):
        curve = _budget_curve()
        res = recall_at_review_budget(curve, max_reviews_per_day=0.5)
        # Only thr=0.85 (1 alert -> 0.5 reviews/day) fits the budget.
        assert res["threshold"] == pytest.approx(0.85)
        assert res["recall"] == pytest.approx(0.5)
        assert res["reviewed_per_day"] == pytest.approx(0.5)

    def test_impossible_budget_returns_none_threshold(self):
        curve = _budget_curve()
        res = recall_at_review_budget(curve, max_reviews_per_day=0.0)
        assert res["threshold"] is None
        assert res["precision"] == 0.0
        assert res["recall"] == 0.0
        assert res["f1"] == 0.0
        assert (res["tp"], res["fp"], res["fn"], res["tn"]) == (0, 0, 0, 0)
        assert "reason" in res

    def test_missing_required_column_raises(self):
        df = pd.DataFrame({"reviewed_per_day": [1.0], "threshold": [0.5]})
        with pytest.raises(ValueError, match="missing"):
            recall_at_review_budget(df, 1.0)


class TestCalibrationSummary:
    def test_perfect_calibration_brier_zero(self):
        y = np.array([0, 1, 0, 1])
        p = np.array([0.0, 1.0, 0.0, 1.0])
        brier, table = calibration_summary(y, p, n_bins=2)
        assert brier == pytest.approx(0.0)
        assert list(table.columns) == [
            "mean_predicted_prob",
            "fraction_of_positives",
        ]
        np.testing.assert_allclose(
            table["mean_predicted_prob"], table["fraction_of_positives"]
        )

    def test_overconfident_model_has_high_brier(self):
        y = np.array([0, 0, 0, 1])
        p = np.array([0.9, 0.9, 0.9, 0.9])
        brier, table = calibration_summary(y, p, n_bins=4)
        # Squared errors: 0.81, 0.81, 0.81, 0.01 -> mean 0.61.
        assert brier == pytest.approx(0.61)
        assert table["fraction_of_positives"].iloc[0] == pytest.approx(0.25)

    def test_uniform_strategy_accepted(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.2, 0.3, 0.7, 0.8])
        brier, table = calibration_summary(y, p, n_bins=2, strategy="uniform")
        assert brier > 0.0  # not perfectly calibrated
        assert len(table) <= 2
        assert table["mean_predicted_prob"].between(0.0, 1.0).all()
        assert table["fraction_of_positives"].between(0.0, 1.0).all()


class TestEvaluateOOFThresholdTransfer:
    def test_fold_threshold_tuned_on_other_folds_only(self):
        # Fold 0 held out; training rows 3,4,5 carry the $400 and $100
        # frauds, making thr 0.6 optimal there (zero missed dollars, zero
        # FPs -> cost 0).
        y = np.array([0, 1, 0, 1, 1, 0])
        p = np.array([0.2, 0.8, 0.3, 0.9, 0.6, 0.1])
        amounts = np.array([10.0, 200.0, 30.0, 400.0, 100.0, 20.0])
        fold_ids = np.array([0, 0, 0, 1, 1, 1])

        per_fold, agg = evaluate_oof_threshold_transfer(
            y, p, fold_ids, amounts=amounts, fp_cost=10.0, fn_cost=100.0
        )
        row0 = per_fold[per_fold["fold"] == 0].iloc[0]
        assert row0["threshold"] == pytest.approx(0.6)
        # Held-out fold 0 at thr 0.6: only the $200 fraud is caught.
        assert (row0["tp"], row0["fp"], row0["fn"], row0["tn"]) == (1, 0, 0, 2)
        assert row0["precision"] == pytest.approx(1.0)
        assert row0["recall"] == pytest.approx(1.0)
        # business + amounts: total_cost = fn_amount_sum + fp * fp_cost = 0.
        assert row0["total_cost"] == pytest.approx(0.0)
        assert np.isnan(row0["net_benefit"])  # undefined in business model

        # Proof of transfer: tuning on fold 0 ALONE would pick thr 0.8, but
        # the transferred threshold (tuned on folds != 0) is 0.6.
        _, alone = business_cost_curve(
            y[:3], p[:3], fp_cost=10.0, fn_cost=100.0, amounts=amounts[:3]
        )
        assert alone["threshold"] == pytest.approx(0.8)
        assert row0["threshold"] != pytest.approx(alone["threshold"])

        # Fold 1 transfers thr 0.8 (optimum on rows 0,1,2: zero missed
        # dollars, zero FPs -> cost 0). Held-out rows 3,4,5 catch the $400
        # fraud but miss the $100 one -> total_cost = 100.
        row1 = per_fold[per_fold["fold"] == 1].iloc[0]
        assert row1["threshold"] == pytest.approx(0.8)
        assert row1["total_cost"] == pytest.approx(100.0)

        assert agg["cost_model"] == "business"
        assert agg["n_folds"] == 2
        assert agg["total_cost"] == pytest.approx(100.0)
        assert agg["total_cost"] == pytest.approx(per_fold["total_cost"].sum())
        assert agg["mean_precision"] == pytest.approx(
            per_fold["precision"].mean()
        )
        assert agg["net_benefit"] is None

    def test_every_fold_matches_other_folds_optimum(self):
        rng = np.random.default_rng(5)
        y = np.tile([0, 1], 100)
        p = rng.random(200)
        fold_ids = np.repeat(np.arange(4), 50)

        per_fold, agg = evaluate_oof_threshold_transfer(
            y, p, fold_ids, fp_cost=10.0, fn_cost=100.0
        )
        assert agg["n_folds"] == 4
        for k in range(4):
            train = fold_ids != k
            _, best = business_cost_curve(
                y[train], p[train], fp_cost=10.0, fn_cost=100.0
            )
            row = per_fold[per_fold["fold"] == k].iloc[0]
            # Threshold must equal the optimum computed WITHOUT fold k.
            assert row["threshold"] == pytest.approx(best["threshold"])
            # Held-out counts must match manual evaluation at that threshold.
            held = fold_ids == k
            pred = p[held] >= row["threshold"]
            assert row["tp"] == int(np.count_nonzero(pred & (y[held] == 1)))
            assert row["fp"] == int(np.count_nonzero(pred & (y[held] == 0)))
            assert row["fn"] == int(np.count_nonzero(~pred & (y[held] == 1)))
            assert row["tn"] == int(np.count_nonzero(~pred & (y[held] == 0)))

    def test_payments_mode_populates_net_benefit(self):
        rng = np.random.default_rng(9)
        y = np.tile([0, 1], 100)
        p = rng.random(200)
        amounts = rng.uniform(5.0, 500.0, 200)
        fold_ids = np.repeat(np.arange(4), 50)

        per_fold, agg = evaluate_oof_threshold_transfer(
            y,
            p,
            fold_ids,
            amounts=amounts,
            review_cost=10.0,
            chargeback_fee=20.0,
            decline_cost=5.0,
        )
        assert agg["cost_model"] == "payments"
        assert per_fold["net_benefit"].notna().all()
        assert agg["net_benefit"] == pytest.approx(per_fold["net_benefit"].sum())

        # Cross-check fold 0 against payments_cost_curve at its transferred
        # threshold: identical cost math, computed independently.
        thr = per_fold[per_fold["fold"] == 0].iloc[0]["threshold"]
        held = fold_ids == 0
        curve, _ = payments_cost_curve(
            y[held],
            p[held],
            amounts[held],
            thresholds=[thr],
            review_cost=10.0,
            chargeback_fee=20.0,
            decline_cost=5.0,
        )
        row0 = per_fold[per_fold["fold"] == 0].iloc[0]
        assert row0["total_cost"] == pytest.approx(curve["total_cost"].iloc[0])
        assert row0["net_benefit"] == pytest.approx(curve["net_benefit"].iloc[0])

    def test_incomplete_payments_params_falls_back_to_business(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        p = np.array([0.2, 0.8, 0.3, 0.9, 0.6, 0.1])
        amounts = np.array([10.0, 200.0, 30.0, 400.0, 100.0, 20.0])
        fold_ids = np.array([0, 0, 0, 1, 1, 1])
        _, agg = evaluate_oof_threshold_transfer(
            y, p, fold_ids, amounts=amounts, review_cost=10.0  # fees missing
        )
        assert agg["cost_model"] == "business"
        assert agg["net_benefit"] is None

    def test_fold_ids_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="same length"):
            evaluate_oof_threshold_transfer(
                np.array([0, 1]), np.array([0.5, 0.6]), fold_ids=[0]
            )