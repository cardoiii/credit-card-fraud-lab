"""Threshold, ranking, and business-cost metrics for fraud models.

Pure functions over ``(y_true, y_prob)`` arrays so the marimo notebook can
sweep thresholds instantly without retraining or reloading the raw CSV.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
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