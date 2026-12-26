"""Feature drift detection: PSI, two-sample KS tests, and drift reports.

Helpers work on arbitrary numeric frames (never the raw dataset). PSI bins
come from reference quantiles deduplicated with ``np.unique`` and use
infinite outer edges, so out-of-range current values are counted instead of
dropped. Degenerate/constant inputs return 0.0 rather than dividing by zero.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

REPORT_COLUMNS = ["column", "psi", "status", "ks_stat", "p_value",
                  "ref_mean", "curr_mean", "mean_shift"]


def calculate_psi(reference, current, n_bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index between reference and current samples.

    Bin edges are ``np.quantile`` cuts of the reference, deduplicated with
    ``np.unique``; outer edges are -inf/+inf so out-of-range current values
    land in a bin. Bin proportions are smoothed by ``eps`` before
    normalization, then ``sum((curr_pct - ref_pct) * log(curr_pct / ref_pct))``.
    Constant or near-degenerate inputs (fewer than 2 unique interior edges)
    safely return 0.0.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if ref.size == 0 or cur.size == 0:
        return 0.0

    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1)))
    interior = edges[1:-1]
    if interior.size < 2:
        return 0.0
    edges = np.concatenate(([-np.inf], interior, [np.inf]))

    ref_pct = np.histogram(ref, bins=edges)[0] / ref.size + eps
    cur_pct = np.histogram(cur, bins=edges)[0] / cur.size + eps
    ref_pct = ref_pct / ref_pct.sum()
    cur_pct = cur_pct / cur_pct.sum()
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_status(psi_value: float) -> str:
    """Map a PSI value to its stability bucket.

    ``< 0.10`` -> "stable", ``0.10 <= psi < 0.25`` -> "moderate",
    ``>= 0.25`` -> "significant".
    """
    if psi_value < 0.10:
        return "stable"
    if psi_value < 0.25:
        return "moderate"
    return "significant"


def ks_drift_test(reference, current) -> dict:
    """Two-sample Kolmogorov-Smirnov test between reference and current."""
    result = stats.ks_2samp(np.asarray(reference, dtype=float),
                            np.asarray(current, dtype=float))
    return {"ks_stat": float(result.statistic), "p_value": float(result.pvalue)}


def compute_drift_report(ref_df: pd.DataFrame, curr_df: pd.DataFrame,
                         columns, n_bins: int = 10) -> pd.DataFrame:
    """Per-column drift report, sorted by PSI descending (worst first).

    Columns: ``column, psi, status, ks_stat, p_value, ref_mean, curr_mean,
    mean_shift`` (mean_shift = curr_mean - ref_mean). Raises ``ValueError``
    if a requested column is missing from either frame or either frame is
    empty.
    """
    missing = [c for c in columns
               if c not in ref_df.columns or c not in curr_df.columns]
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if ref_df.empty or curr_df.empty:
        raise ValueError("reference and current frames must not be empty")
    if not columns:
        return pd.DataFrame(columns=REPORT_COLUMNS)

    rows = []
    for col in columns:
        ref = ref_df[col].to_numpy(dtype=float)
        cur = curr_df[col].to_numpy(dtype=float)
        psi = calculate_psi(ref, cur, n_bins=n_bins)
        ks = ks_drift_test(ref, cur)
        ref_mean = float(ref.mean())
        curr_mean = float(cur.mean())
        rows.append({
            "column": col,
            "psi": psi,
            "status": psi_status(psi),
            "ks_stat": ks["ks_stat"],
            "p_value": ks["p_value"],
            "ref_mean": ref_mean,
            "curr_mean": curr_mean,
            "mean_shift": curr_mean - ref_mean,
        })
    report = pd.DataFrame(rows, columns=REPORT_COLUMNS)
    return report.sort_values("psi", ascending=False).reset_index(drop=True)