"""Threshold, ranking, and business-cost metrics for fraud models.

Pure functions over ``(y_true, y_prob)`` arrays so the marimo notebook can
sweep thresholds instantly without retraining or reloading the raw CSV.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    confusion_matrix_at_thresholds,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _validate(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Check shapes/classes and return (int y_true, float y_prob) arrays."""
    y = np.asarray(y_true)
    p = np.asarray(y_prob, dtype=float)
    if y.shape != p.shape:
        raise ValueError(
            f"y_true and y_prob must have the same length (got {len(y)} vs {len(p)})."
        )
    classes = set(np.unique(y).tolist())
    if not {0, 1}.issubset(classes):
        raise ValueError("y_true must contain both classes 0 and 1.")
    return y.astype(int), p


def evaluate_at_threshold(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Single-threshold metrics: confusion counts, precision/recall/F1, ROC-AUC, PR-AUC.

    ``y_pred = (y_prob >= threshold)``; scores that are undefined at a
    threshold (e.g. zero predicted positives) use ``zero_division=0``.
    """
    y, p = _validate(y_true, y_prob)
    y_pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
    }


def pr_curve_points(y_true, y_prob, drop_intermediate: bool = True) -> pd.DataFrame:
    """Precision-recall curve as a DataFrame with columns ``threshold``, ``precision``, ``recall``.

    ``precision_recall_curve`` returns one fewer threshold than points
    (the final anchor has no threshold), so the anchor row's threshold is
    set to ``np.nan`` to keep all columns aligned.
    """
    precision, recall, thresholds = precision_recall_curve(
        y_true, y_prob, drop_intermediate=drop_intermediate
    )
    return pd.DataFrame(
        {
            "threshold": np.append(thresholds, np.nan),
            "precision": precision,
            "recall": recall,
        }
    )


def threshold_grid(
    y_true, y_prob, thresholds=None, amounts=None
) -> pd.DataFrame:
    """Vectorized confusion counts and precision/recall/F1 for each threshold.

    When ``thresholds`` is ``None`` the grid is the unique predicted
    probabilities in ascending order. When ``amounts`` is provided
    (per-transaction dollar values), two extra columns are returned:
    ``tp_amount_sum`` (total dollar value of caught frauds,
    ``y_true == 1 and y_prob >= threshold``) and ``fn_amount_sum`` (total
    dollar value of missed frauds, ``y_true == 1 and y_prob < threshold``).

    scikit-learn 1.10 API note: ``confusion_matrix_at_thresholds`` no longer
    accepts a ``thresholds`` argument; it returns per-internal-threshold
    counts ``(tns, fps, fns, tps, thresholds)`` over the unique scores. We
    use those counts for the default grid and map user-supplied thresholds
    onto them exactly: ``score >= t`` selects the same rows as the smallest
    unique score ``>= t``.
    """
    y, p = _validate(y_true, y_prob)
    use_amounts = amounts is not None
    if use_amounts:
        amounts = np.asarray(amounts, dtype=float)
        if amounts.shape != p.shape:
            raise ValueError("amounts must have the same length as y_true/y_prob.")

    tns, fps, fns, tps, thr = confusion_matrix_at_thresholds(y, p, pos_label=1)
    # Sort the internal grid ascending so any threshold maps by lookup.
    order = np.argsort(thr, kind="stable")
    thr_asc = thr[order]
    tns_asc, fps_asc = tns[order], fps[order]
    fns_asc, tps_asc = fns[order], tps[order]
    n_neg = int(np.count_nonzero(y == 0))
    n_pos = int(np.count_nonzero(y == 1))

    # sklearn returns its internal grid in descending order; sort ascending
    # so the default grid matches ``np.unique(y_prob)`` and the cost-curve
    # tie-break ("lowest threshold wins") is simply the first minimum.
    grid = np.sort(thr) if thresholds is None else np.asarray(thresholds, dtype=float)

    # idx = first internal threshold >= t; beyond the max score nothing is
    # predicted positive (fp = tp = 0, all negatives true negatives).
    idx = np.searchsorted(thr_asc, grid, side="left")
    matched = idx < thr_asc.size
    safe = np.clip(idx, 0, thr_asc.size - 1)
    tn = np.where(matched, tns_asc[safe], n_neg)
    fp = np.where(matched, fps_asc[safe], 0)
    fn = np.where(matched, fns_asc[safe], n_pos)
    tp = np.where(matched, tps_asc[safe], 0)

    precision = np.divide(tp, tp + fp, out=np.zeros(grid.size), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros(grid.size), where=(tp + fn) > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(grid.size),
        where=(precision + recall) > 0,
    )

    data = {
        "threshold": grid,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

    if use_amounts:
        # Sort fraud amounts by descending probability; a prefix sum gives
        # caught-fraud dollars for any threshold in O(n log n + len(grid)).
        fraud_amount = np.where(y == 1, amounts, 0.0)
        order = np.argsort(-p, kind="stable")
        cum = np.cumsum(fraud_amount[order])
        total = cum[-1] if cum.size else 0.0
        sorted_desc = -p[order]  # ascending; count of prob >= thr is a prefix
        k = np.searchsorted(sorted_desc, -grid, side="right")
        tp_amount = np.where(k > 0, cum[np.clip(k - 1, 0, None)], 0.0)
        data["tp_amount_sum"] = tp_amount
        data["fn_amount_sum"] = total - tp_amount

    return pd.DataFrame(data)


def build_hybrid_thresholds(
    y_prob,
    shared_thresholds,
    period_days: float = 2.0,
    target_alerts_per_day: tuple[int, ...] = (
        5, 10, 15, 20, 25, 35, 50, 65, 80, 100,
        125, 150, 175, 200, 225, 250, 300, 350, 400,
        500, 600, 800, 1000,
    ),
) -> np.ndarray:
    """Hybrid threshold grid for saturated probability distributions.

    Models whose OOF probabilities compress near 1.0 (e.g. ``xgboost_weighted``
    or ``logistic_regression_balanced``) leave the shared grid's fine low end
    unused and cannot resolve intermediate alert volumes. This helper unions
    three sources **without rounding** (5th-7th decimal differences near 1.0
    survive ``np.unique``):

    - ``shared_thresholds``: the common backbone grid.
    - ``1.0 - np.logspace(-1, -7, 25)``: a fine tail from 0.9 to 0.9999999.
    - ``1.0 - (target * period_days) / n`` for each alert target: exact
      quantile anchors so ``target`` alerts/day over ``period_days`` days is
      resolvable, clamped to [0, 1].

    Returns a sorted, deduplicated, finite float64 array in [0, 1]; typically
    <= ~350 unique points.
    """
    p = np.asarray(y_prob, dtype=float)
    parts = [
        np.asarray(shared_thresholds, dtype=float),
        1.0 - np.logspace(-1, -7, 25),
    ]
    n = p.size
    if n > 0:
        targets = np.asarray(target_alerts_per_day, dtype=float)
        parts.append(1.0 - (targets * period_days) / n)
    grid = np.concatenate(parts)
    grid = grid[np.isfinite(grid)]
    return np.unique(np.clip(grid, 0.0, 1.0))


def business_cost_curve(
    y_true,
    y_prob,
    fp_cost: float = 10.0,
    fn_cost: float = 100.0,
    thresholds=None,
    amounts=None,
) -> tuple[pd.DataFrame, dict]:
    """Total cost per threshold plus the optimal row as a dict.

    Cost model:
    - ``amounts`` provided: a missed fraud costs its transaction amount, so
      ``total_cost = fn_amount_sum + fp * fp_cost`` (``fn_cost`` unused).
    - ``amounts`` None: fixed per-case cost,
      ``total_cost = fn * fn_cost + fp * fp_cost``.

    The optimal row is the minimum ``total_cost``; ties resolve to the lowest
    threshold in the sorted grid, so the choice is deterministic.
    """
    curve = threshold_grid(y_true, y_prob, thresholds=thresholds, amounts=amounts)
    if amounts is not None:
        curve["total_cost"] = curve["fn_amount_sum"] + curve["fp"] * fp_cost
    else:
        curve["total_cost"] = curve["fn"] * fn_cost + curve["fp"] * fp_cost
    best = int(np.argmin(curve["total_cost"].to_numpy()))
    return curve, curve.iloc[best].to_dict()


def payments_cost_curve(
    y_true,
    y_prob,
    amounts,
    *,
    review_cost: float = 10.0,
    chargeback_fee: float = 20.0,
    decline_cost: float = 5.0,
    period_days: float = 2.0,
    thresholds=None,
) -> tuple[pd.DataFrame, dict]:
    """Review-budget-aware payments cost model per threshold.

    Extends ``threshold_grid`` with the operational costs a payments team
    actually incurs at each threshold:

    - ``alerts = tp + fp``; ``reviewed_per_day = alerts / period_days``.
    - ``missed_loss = fn_amount_sum + fn * chargeback_fee`` (missed dollars
      plus a flat chargeback fee per missed fraud).
    - ``review_total = alerts * review_cost``.
    - ``false_decline_total = fp * decline_cost`` (good customers turned
      away).
    - ``total_cost = missed_loss + review_total + false_decline_total``.
    - ``baseline_loss_no_review`` = all fraud dollars + ``n_fraud *
      chargeback_fee`` (what reviewing nothing would cost).
    - ``net_benefit = baseline_loss_no_review - total_cost``: dollars saved
      versus the no-review baseline.

    ``amounts`` is required (missed dollars need per-transaction values).
    The optimal row minimises ``total_cost`` (equivalently maximises
    ``net_benefit``); ties resolve to the lowest threshold via lexsort, so
    the choice is deterministic even for unsorted user thresholds.
    """
    y, p = _validate(y_true, y_prob)
    amounts_arr = np.asarray(amounts, dtype=float)
    if amounts_arr.shape != p.shape:
        raise ValueError("amounts must have the same length as y_true/y_prob.")

    curve = threshold_grid(y, p, thresholds=thresholds, amounts=amounts_arr)

    total_fraud_amount = float(amounts_arr[y == 1].sum())
    n_fraud = int(np.count_nonzero(y == 1))
    baseline_loss_no_review = total_fraud_amount + n_fraud * chargeback_fee

    alerts = curve["tp"] + curve["fp"]
    curve["alerts"] = alerts
    curve["reviewed_per_day"] = alerts / period_days
    curve["missed_loss"] = curve["fn_amount_sum"] + curve["fn"] * chargeback_fee
    curve["review_total"] = alerts * review_cost
    curve["false_decline_total"] = curve["fp"] * decline_cost
    curve["baseline_loss_no_review"] = baseline_loss_no_review
    curve["total_cost"] = (
        curve["missed_loss"] + curve["review_total"] + curve["false_decline_total"]
    )
    curve["net_benefit"] = baseline_loss_no_review - curve["total_cost"]

    costs = curve["total_cost"].to_numpy()
    best = int(np.lexsort((curve["threshold"].to_numpy(), costs))[0])
    return curve, curve.iloc[best].to_dict()


def recall_at_review_budget(curve_df: pd.DataFrame, max_reviews_per_day: float) -> dict:
    """Best-recall row of a cost curve that fits inside a review budget.

    Selects the row maximising ``recall`` subject to
    ``reviewed_per_day <= max_reviews_per_day``; ties break on higher
    ``precision`` first, then lower ``reviewed_per_day``. Expects the output
    of ``payments_cost_curve`` (or any frame carrying ``reviewed_per_day``,
    ``threshold``, ``precision``, ``recall``, ``f1``, ``tp``, ``fp``,
    ``fn``, ``tn``; ``net_benefit`` is passed through when present).

    If no row fits the budget, returns ``{"threshold": None, ...}`` with
    zeroed scores/counts and a ``reason`` field instead of raising.
    """
    required = {
        "reviewed_per_day",
        "threshold",
        "precision",
        "recall",
        "f1",
        "tp",
        "fp",
        "fn",
        "tn",
    }
    missing = required - set(curve_df.columns)
    if missing:
        raise ValueError(
            f"curve_df is missing required columns: {sorted(missing)}."
        )

    fits = curve_df[curve_df["reviewed_per_day"] <= max_reviews_per_day]
    if fits.empty:
        return {
            "threshold": None,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "reviewed_per_day": 0.0,
            "net_benefit": None,
            "reason": "no threshold fits within the review budget",
        }

    best = (
        fits.sort_values(
            ["recall", "precision", "reviewed_per_day"],
            ascending=[False, False, True],
            kind="stable",
        ).iloc[0]
    )
    out = {
        "threshold": float(best["threshold"]),
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "f1": float(best["f1"]),
        "tp": int(best["tp"]),
        "fp": int(best["fp"]),
        "fn": int(best["fn"]),
        "tn": int(best["tn"]),
        "reviewed_per_day": float(best["reviewed_per_day"]),
    }
    if "net_benefit" in curve_df.columns:
        out["net_benefit"] = float(best["net_benefit"])
    return out


def calibration_summary(
    y_true, y_prob, n_bins: int = 10, strategy: str = "quantile"
) -> tuple[float, pd.DataFrame]:
    """Brier score plus the reliability table for a probability model.

    Returns ``(brier, table)`` where ``brier`` is
    ``sklearn.metrics.brier_score_loss`` (lower is better) and ``table`` is
    the reliability curve as a DataFrame with columns
    ``mean_predicted_prob`` and ``fraction_of_positives`` built by
    ``sklearn.calibration.calibration_curve``. A perfectly calibrated model
    has Brier 0.0 and ``fraction_of_positives`` tracking
    ``mean_predicted_prob`` in every bin.
    """
    y, p = _validate(y_true, y_prob)
    brier = float(brier_score_loss(y, p))
    prob_true, prob_pred = calibration_curve(
        y, p, n_bins=n_bins, strategy=strategy
    )
    table = pd.DataFrame(
        {
            "mean_predicted_prob": prob_pred,
            "fraction_of_positives": prob_true,
        }
    )
    return brier, table


def evaluate_oof_threshold_transfer(
    y_true,
    y_prob,
    fold_ids,
    *,
    amounts=None,
    fp_cost: float = 10.0,
    fn_cost: float = 100.0,
    review_cost=None,
    chargeback_fee=None,
    decline_cost=None,
) -> tuple[pd.DataFrame, dict]:
    """Out-of-fold threshold transfer: tune on other folds, evaluate on fold k.

    For every unique fold ``k`` in ``fold_ids`` the optimal operating
    threshold is selected on folds ``!= k`` ONLY, then applied unchanged to
    held-out fold ``k`` to compute the realised precision/recall/F1,
    confusion counts, and cost. This measures how well a threshold chosen
    from other data generalises — no tuning ever touches fold ``k``.

    Cost model: when ``amounts`` and all three payments parameters
    (``review_cost``, ``chargeback_fee``, ``decline_cost``) are provided,
    held-out costs come from ``payments_cost_curve`` (``net_benefit`` is
    populated); otherwise ``business_cost_curve`` is used and ``net_benefit``
    is ``NaN`` (undefined in that model).

    Returns ``(per_fold_df, aggregate_dict)``. ``per_fold_df`` has columns
    ``fold, threshold, tp, fp, fn, tn, precision, recall, f1, total_cost,
    net_benefit``; the aggregate reports fold count, mean precision/recall/
    F1, summed ``total_cost``, and summed ``net_benefit`` (payments model
    only, else ``None``).
    """
    y, p = _validate(y_true, y_prob)
    folds_arr = np.asarray(fold_ids)
    if folds_arr.shape != p.shape:
        raise ValueError("fold_ids must have the same length as y_true/y_prob.")

    amounts_arr = None
    if amounts is not None:
        amounts_arr = np.asarray(amounts, dtype=float)
        if amounts_arr.shape != p.shape:
            raise ValueError("amounts must have the same length as y_true/y_prob.")

    use_payments = (
        amounts_arr is not None
        and review_cost is not None
        and chargeback_fee is not None
        and decline_cost is not None
    )

    rows = []
    for k in np.unique(folds_arr):
        train = folds_arr != k
        held = folds_arr == k

        # Select the threshold on folds != k ONLY.
        if use_payments:
            _, train_best = payments_cost_curve(
                y[train],
                p[train],
                amounts_arr[train],
                review_cost=review_cost,
                chargeback_fee=chargeback_fee,
                decline_cost=decline_cost,
            )
        else:
            _, train_best = business_cost_curve(
                y[train],
                p[train],
                fp_cost=fp_cost,
                fn_cost=fn_cost,
                amounts=amounts_arr[train] if amounts_arr is not None else None,
            )
        thr = float(train_best["threshold"])

        # Evaluate that fixed threshold on held-out fold k ONLY.
        yt = y[held]
        pred = p[held] >= thr
        tp = int(np.count_nonzero(pred & (yt == 1)))
        fp = int(np.count_nonzero(pred & (yt == 0)))
        fn = int(np.count_nonzero(~pred & (yt == 1)))
        tn = int(np.count_nonzero(~pred & (yt == 0)))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )

        missed_mask = held & (y == 1) & ~(p >= thr)
        missed_amount = (
            float(amounts_arr[missed_mask].sum())
            if amounts_arr is not None
            else 0.0
        )
        if use_payments:
            alerts = tp + fp
            total_cost = (
                missed_amount
                + fn * chargeback_fee
                + alerts * review_cost
                + fp * decline_cost
            )
            baseline = float(amounts_arr[held & (y == 1)].sum()) + int(
                np.count_nonzero(yt == 1)
            ) * chargeback_fee
            net_benefit = baseline - total_cost
        elif amounts_arr is not None:
            total_cost = missed_amount + fp * fp_cost
            net_benefit = np.nan
        else:
            total_cost = fn * fn_cost + fp * fp_cost
            net_benefit = np.nan

        rows.append(
            {
                "fold": int(k),
                "threshold": thr,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "total_cost": float(total_cost),
                "net_benefit": float(net_benefit),
            }
        )

    per_fold = pd.DataFrame(rows)
    aggregate = {
        "cost_model": "payments" if use_payments else "business",
        "n_folds": int(len(per_fold)),
        "mean_precision": float(per_fold["precision"].mean()),
        "mean_recall": float(per_fold["recall"].mean()),
        "mean_f1": float(per_fold["f1"].mean()),
        "total_cost": float(per_fold["total_cost"].sum()),
        "net_benefit": (
            float(per_fold["net_benefit"].sum()) if use_payments else None
        ),
    }
    return per_fold, aggregate