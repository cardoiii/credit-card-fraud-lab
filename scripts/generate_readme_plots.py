"""Static README figures generated from committed artifacts only.

Reads ``artifacts/*.csv`` and ``artifacts/*.json``, writes PNGs into
``artifacts/figures/``. The raw CSV is never loaded and no model is
retrained -- every pixel comes from the committed experiment outputs in
``artifacts/`` (produced once by ``scripts/run_experiments.py``).

Run with:  uv run python scripts/generate_readme_plots.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: no display, safe for any runner

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = ROOT / "artifacts"
FIGURE_DIR = ARTIFACT_DIR / "figures"

# Mirrors the ``metrics.business_cost_curve`` default (amount-weighted mode).
FP_COST = 10.0

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 10,
    }
)


def load_artifacts() -> dict:
    """Load the committed experiment outputs (no raw CSV, no retraining)."""
    return {
        "eda": json.loads((ARTIFACT_DIR / "eda_summary.json").read_text()),
        "comparison": pd.read_csv(ARTIFACT_DIR / "model_comparison.csv"),
        "curves": pd.read_csv(ARTIFACT_DIR / "pr_curves.csv"),
        "grids": pd.read_csv(ARTIFACT_DIR / "threshold_grids.csv"),
    }


def _save(fig: plt.Figure, name: str) -> None:
    path = FIGURE_DIR / name
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}  ({path.stat().st_size / 1024:.1f} KB)")


def eda_overview(edata: dict) -> None:
    """Fraud rate by hour + log-binned amount distribution (Legit vs Fraud)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)

    hours = np.arange(24)
    rates = np.array([
        edata["fraud_rate_by_hour"][str(h)]["fraud_rate"] or 0.0 for h in hours
    ])
    ax1.bar(hours, rates * 100, color="#d62728", alpha=0.75)
    ax1.axhline(
        edata["fraud_rate"] * 100, ls="--", color="gray", lw=1,
        label=f"overall ({edata['fraud_rate'] * 100:.2f}%)",
    )
    ax1.set_xlabel("Hour of day")
    ax1.set_ylabel("Fraud rate (%)")
    ax1.set_title("Fraud rate by hour of day")
    ax1.legend()

    hist = edata["amount_log_histogram"]
    edges = np.asarray(hist["bin_edges"])
    for cls, color, label in (("0", "#1f77b4", "Legit"), ("1", "#d62728", "Fraud")):
        counts = np.asarray(hist["counts_by_class"][cls])
        ax2.bar(edges[:-1], counts, width=np.diff(edges), align="edge",
                color=color, alpha=0.6, label=label)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Transaction amount ($) — log bins")
    ax2.set_ylabel("Count — log scale")
    ax2.set_title("Amount distribution: Legit vs Fraud")
    ax2.legend()

    _save(fig, "eda_overview.png")


def model_comparison(comparison: pd.DataFrame) -> None:
    """OOF PR-AUC per model, baseline vs K-SMOTEENN, with ±1 fold std."""
    order = [m for m in ("logistic_regression", "decision_tree",
                         "random_forest", "xgboost")]
    width = 0.38
    fig, ax = plt.subplots(figsize=(9.0, 4.5), constrained_layout=True)
    x = np.arange(len(order))
    for offset, mode, color in ((-width / 2, "none", "#4c72b0"),
                                (width / 2, "k_smoteenn", "#dd8452")):
        vals, errs = [], []
        for model in order:
            row = comparison[(comparison["model_name"] == model)
                             & (comparison["resampling"] == mode)]
            vals.append(float(row["pr_auc"].iloc[0]))
            errs.append(float(row["pr_auc_fold_std"].iloc[0]))
        ax.bar(x + offset, vals, width, yerr=errs, capsize=4,
               label=mode, color=color, alpha=0.85)
    ax.set_xticks(x, [m.replace("_", "\n") for m in order])
    ax.set_ylabel("OOF PR-AUC")
    ax.set_title("OOF PR-AUC by model and resampling (bars show ±1 fold std)")
    ax.legend()
    _save(fig, "model_comparison.png")


def pr_curves(curves: pd.DataFrame, comparison: pd.DataFrame,
              fraud_rate: float) -> None:
    """Classic precision-recall curves for the top models + LR baseline.

    The ``threshold``-less anchor row (precision 1.0, recall 0.0) starts each
    curve; x is padded to 1.02 so recall = 1.0 is not clipped.
    """
    keys = comparison["model_key"].head(4).tolist() + ["logistic_regression__none"]
    fig, ax = plt.subplots(figsize=(9.0, 4.5), constrained_layout=True)
    for key in keys:
        curve = curves[curves["model_key"] == key].sort_values("recall")
        ax.plot(curve["recall"], curve["precision"], lw=2, label=key)
    ax.axhline(fraud_rate, ls="--", color="gray", lw=1.2,
               label=f"no-skill baseline ({fraud_rate:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-Recall curves (out-of-fold)")
    ax.legend(fontsize=8)
    _save(fig, "pr_curves.png")


def cost_curve_rf(grids: pd.DataFrame) -> None:
    """Business cost vs decision threshold for Random Forest (no resampling).

    Cost = missed-fraud dollars + $10 per false alert (amount-weighted mode,
    matching ``metrics.business_cost_curve``). The t = 0 row flags every
    transaction and costs millions, so the y-axis is bounded and the spike is
    annotated as off-scale rather than crushing the readable region.
    """
    rows = (grids[grids["model_key"] == "random_forest__none"]
            .sort_values("threshold").reset_index(drop=True))
    thr = rows["threshold"].to_numpy()
    cost = rows["fn_amount_sum"].to_numpy() + rows["fp"].to_numpy() * FP_COST

    fig, ax = plt.subplots(figsize=(9.0, 4.2), constrained_layout=True)
    ax.plot(thr, cost, lw=2, color="#4c72b0")

    # Grid is threshold-sorted, so the first argmin wins ties with the
    # smallest threshold (same convention as the notebook).
    opt_idx = int(cost.argmin())
    default_idx = int(np.argmin(np.abs(thr - 0.5)))
    miss_idx = len(rows) - 1  # threshold 1.0 flags nothing

    for idx, label, color, offset, ha in (
        (opt_idx, "cost-optimal", "#2ca02c", (0, 12), "center"),
        (default_idx, "default 0.50", "#dd8452", (12, -16), "left"),
        (miss_idx, "miss-all", "#d62728", (-12, 8), "right"),
    ):
        ax.scatter([thr[idx]], [cost[idx]], s=45, zorder=3, color=color)
        ax.annotate(f"{label}: ${cost[idx]:,.0f} @ t={thr[idx]:.3f}",
                    (thr[idx], cost[idx]), textcoords="offset points",
                    xytext=offset, ha=ha, fontsize=8)

    ax.set_ylim(0, cost[miss_idx] * 1.25)
    ax.text(0.02, ax.get_ylim()[1] * 0.96,
            f"t = 0 flags everything → ${cost[0]:,.0f} (off scale)",
            fontsize=8, color="gray")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel(f"Business cost ($) = missed-fraud $ + ${FP_COST:.0f} per false alert")
    ax.set_title("Random Forest (no resampling): business cost vs threshold")
    _save(fig, "cost_curve_rf.png")


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    a = load_artifacts()
    eda_overview(a["eda"])
    model_comparison(a["comparison"])
    pr_curves(a["curves"], a["comparison"], a["eda"]["fraud_rate"])
    cost_curve_rf(a["grids"])


if __name__ == "__main__":
    main()