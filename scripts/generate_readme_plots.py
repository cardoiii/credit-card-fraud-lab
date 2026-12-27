"""Static README figures generated from committed artifacts only.

Reads ``artifacts/*.csv`` and ``artifacts/*.json``, writes six PNGs into
``artifacts/figures/``:

- ``eda_overview.png``      fraud rate by relative hour + amount distribution
- ``model_comparison.png``  OOF PR-AUC for all 14 CV runs (7 models x modes)
- ``pr_curves.png``         precision-recall curves for the headline models
- ``payments_pnl_curve.png`` Payments P&L net benefit vs decision threshold
- ``temporal_vs_cv.png``    stratified CV PR-AUC vs out-of-time split PR-AUC
- ``drift_psi.png``         top-15 PSI, balanced Day-1 vs Day-2 cycles + TimeOfDay artifact panel

The raw CSV is never loaded and no model is retrained -- every pixel comes
from the committed experiment outputs in ``artifacts/`` (produced once by
``scripts/run_experiments.py``).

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

# Payments P&L cost model (mirrors the marimo notebook Tab 3 and
# ``metrics.payments_cost_curve``): missed fraud costs its amount plus a
# $20 chargeback fee; every alert costs $10 to review; false declines $5.
REVIEW_COST = 10.0
CHARGEBACK_FEE = 20.0
DECLINE_COST = 5.0

# Drift status palette (mirrors the notebook's Tab 5 colors).
STATUS_COLORS = {"stable": "#27ae60", "moderate": "#f39c12", "significant": "#c0392b"}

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
        "temporal": pd.read_csv(ARTIFACT_DIR / "temporal_comparison.csv"),
        "drift": pd.read_csv(ARTIFACT_DIR / "drift_report.csv"),
        "d1d2_drift": pd.read_csv(ARTIFACT_DIR / "day1_vs_day2_drift.csv"),
    }


def _save(fig: plt.Figure, name: str) -> None:
    path = FIGURE_DIR / name
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}  ({path.stat().st_size / 1024:.1f} KB)")


def eda_overview(edata: dict) -> None:
    """Fraud rate by relative hour + log-binned amount distribution.

    ``Time`` is elapsed seconds since the first transaction, so the hour bins
    are *relative* hours (Time % 86400 // 3600), not verified wall-clock time.
    """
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
    ax1.set_xlabel("Relative hour of day (mod 24h cycle)")
    ax1.set_ylabel("Fraud rate (%)")
    ax1.set_title("Fraud rate by relative hour (mod 24h cycle)\n"
                  "(elapsed time since tx #1 — not wall-clock)")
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
    """OOF PR-AUC for all 14 CV runs, with ±1 fold std.

    ``amount_only_lr`` (Amount as the only feature) is the baseline: it skips
    resampling entirely, so its k_smoteenn run reproduces the none run.
    """
    df = comparison.sort_values("pr_auc", kind="stable").reset_index(drop=True)
    is_baseline = df["model_key"].str.startswith("amount_only_lr")
    colors = np.where(
        is_baseline, "#9e9e9e",
        df["resampling"].map({"none": "#4c72b0", "k_smoteenn": "#dd8452"}),
    )

    fig, ax = plt.subplots(figsize=(9.5, 6.0), constrained_layout=True)
    y = np.arange(len(df))
    ax.barh(y, df["pr_auc"], color=colors, alpha=0.85,
            hatch=["///" if b else "" for b in is_baseline])
    ax.errorbar(df["pr_auc"], y, xerr=df["pr_auc_fold_std"],
                fmt="none", ecolor="black", elinewidth=0.8, capsize=3)
    for yi, v in zip(y, df["pr_auc"]):
        ax.text(v + 0.012, yi, f"{v:.4f}", va="center", fontsize=8)

    labels = [
        f"{name} · {res}{'  [baseline]' if base else ''}"
        for name, res, base in zip(df["model_name"], df["resampling"], is_baseline)
    ]
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.95)
    ax.set_xlabel("OOF PR-AUC (±1 fold std)")
    ax.set_title("OOF PR-AUC — all 14 CV runs (7 models × 2 resampling modes)")

    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(color="#4c72b0", label="no resampling"),
            Patch(color="#dd8452", label="K-SMOTEENN"),
            Patch(color="#9e9e9e", hatch="///",
                  label="amount-only baseline (resampling skipped)"),
        ],
        fontsize=8, loc="lower right",
    )
    ax.text(
        0.0, -0.045,
        "amount_only_lr ignores the resampling mode — its k_smoteenn run is a "
        "duplicate of none (identical OOF predictions), PR-AUC ≈ 0.002.",
        transform=ax.transAxes, fontsize=8, color="gray",
    )
    _save(fig, "model_comparison.png")


def pr_curves(curves: pd.DataFrame, fraud_rate: float) -> None:
    """Precision-recall curves for the headline models + no-skill line.

    x is padded to 1.02 so recall = 1.0 is not clipped.
    """
    keys = [
        "xgboost_weighted__none",
        "random_forest__none",
        "xgboost__k_smoteenn",
        "logistic_regression_balanced__none",
        "amount_only_lr__none",
    ]
    palette = {
        "xgboost_weighted__none": "#1f77b4",
        "random_forest__none": "#ff7f0e",
        "xgboost__k_smoteenn": "#2ca02c",
        "logistic_regression_balanced__none": "#9467bd",
        "amount_only_lr__none": "#7f7f7f",
    }
    fig, ax = plt.subplots(figsize=(9.0, 4.8), constrained_layout=True)
    for key in keys:
        curve = curves[curves["model_key"] == key].sort_values("recall")
        ax.plot(curve["recall"], curve["precision"], lw=2,
                color=palette[key], label=key)
    ax.axhline(fraud_rate, ls="--", color="gray", lw=1.2,
               label=f"no-skill baseline ({fraud_rate:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-Recall curves (out-of-fold)")
    ax.legend(fontsize=8)
    _save(fig, "pr_curves.png")


def payments_pnl_curve(grids: pd.DataFrame) -> None:
    """Payments P&L net benefit vs decision threshold for the top models.

    Mirrors the notebook Tab 3 / ``metrics.payments_cost_curve``:
    ``net = (fraud $ + fraud_count × $20) − [missed-fraud $ + missed × $20
    + alerts × $10 review + false declines × $5]``. The t = 0 row flags every
    transaction (net ≈ −$4.2M), so the y-axis is bounded and the spike is
    annotated as off-scale. Grids are threshold-sorted, so the first argmax
    wins ties with the lowest threshold (same convention as the notebook).
    """
    keys = ["xgboost_weighted__none", "random_forest__none"]
    palette = {"xgboost_weighted__none": "#1f77b4", "random_forest__none": "#ff7f0e"}

    fig, ax = plt.subplots(figsize=(9.0, 4.6), constrained_layout=True)
    max_net = 0.0
    miss_all_net = None
    for key in keys:
        g = (grids[grids["model_key"] == key]
             .sort_values("threshold").reset_index(drop=True))
        baseline = float((g["tp_amount_sum"] + g["fn_amount_sum"]).iloc[0]
                         + (g["tp"] + g["fn"]).iloc[0] * CHARGEBACK_FEE)
        alerts = g["tp"] + g["fp"]
        total = ((g["fn_amount_sum"] + g["fn"] * CHARGEBACK_FEE)
                 + alerts * REVIEW_COST + g["fp"] * DECLINE_COST)
        net = baseline - total

        def_idx = int((g["threshold"] - 0.5).abs().argsort().iloc[0])
        ax.plot(g["threshold"], net, lw=2, color=palette[key],
                label=f"{key}  —  ${net.iloc[def_idx]:,.0f} net @ t = 0.50")

        opt_idx = int(net.to_numpy().argmax())
        ax.scatter([g["threshold"].iloc[opt_idx]], [net.iloc[opt_idx]],
                   s=50, zorder=3, color="#2ca02c")
        # Stagger annotations: RF's optimum sits above XGB-weighted's.
        offset = (0, 14) if key == "random_forest__none" else (0, -22)
        ax.annotate(
            f"optimal ${net.iloc[opt_idx]:,.0f} @ t = {g['threshold'].iloc[opt_idx]:.3f}",
            (g["threshold"].iloc[opt_idx], net.iloc[opt_idx]),
            textcoords="offset points", xytext=offset, ha="center", fontsize=8,
        )
        max_net = max(max_net, float(net.max()))
        miss_all_net = float(net.iloc[-1])  # threshold 1.0 flags nothing

    ax.axvline(0.5, color="gray", ls="-.", lw=1.0)
    ax.axhline(0, color="gray", lw=1.0, label="miss everything → $0 net")
    ax.set_ylim(-60_000, max_net * 1.25)
    ax.text(0.02, 0.96,
            f"t = 0 flags everything → ${miss_all_net:,.0f} (off scale)",
            transform=ax.transAxes, fontsize=8, color="gray")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Payments net benefit ($) — 2-day window")
    ax.set_title("Payments P&L: net benefit vs threshold (top models)\n"
                 "cost = missed-fraud $ + missed × $20 + alerts × $10 + declines × $5")
    ax.legend(fontsize=8, loc="lower left")
    _save(fig, "payments_pnl_curve.png")


def temporal_vs_cv(comparison: pd.DataFrame, temporal: pd.DataFrame) -> None:
    """Stratified 5-fold CV PR-AUC vs out-of-time temporal-split PR-AUC.

    Both sides use ``resampling = none``; the temporal split trains on
    0–36h and tests on 36–48h. Tree models' temporal thresholds were tuned on
    memorized in-sample train predictions (train F1 = 1.0), so their temporal
    numbers are optimistic — the README carries that caveat.
    """
    names = temporal["model_name"].tolist()
    cv_lookup = {row["model_key"]: row["pr_auc"] for _, row in comparison.iterrows()}
    cv_vals = [cv_lookup[f"{name}__none"] for name in names]
    t_vals = temporal["test_pr_auc"].tolist()

    fig, ax = plt.subplots(figsize=(9.5, 4.6), constrained_layout=True)
    x = np.arange(len(names))
    width = 0.38
    ax.bar(x - width / 2, cv_vals, width, color="#2980b9", alpha=0.85,
           label="Stratified 5-fold CV (OOF PR-AUC)")
    ax.bar(x + width / 2, t_vals, width, color="#8e44ad", alpha=0.85,
           label="Temporal test (36–48h) PR-AUC")
    for xi, v in zip(x - width / 2, cv_vals):
        ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", fontsize=8)
    for xi, v in zip(x + width / 2, t_vals):
        ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", fontsize=8)

    n_train = int(temporal["n_train"].iloc[0])
    n_test = int(temporal["n_test"].iloc[0])
    ax.set_xticks(x, [n.replace("_", "\n") for n in names], fontsize=8)
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("PR-AUC")
    ax.set_title(
        f"OOF PR-AUC: stratified CV vs out-of-time split\n"
        f"(train 0–36h: {n_train:,} rows → test 36–48h: {n_test:,} rows; "
        "resampling = none)"
    )
    ax.legend(fontsize=8)
    _save(fig, "temporal_vs_cv.png")


def drift_psi(drift: pd.DataFrame, d1d2: pd.DataFrame) -> None:
    """Two-panel PSI figure built from committed drift reports.

    Left: top-15 PSI features under balanced cycles (Day 1: 0-24h vs Day 2:
    24-48h). Right: the TimeOfDay split-geometry artifact — PSI 5.12 in the
    36h train/test split (hours 0-12 occur twice in train) collapses to
    0.013 under balanced 24h cycles, confirming it is geometry, not drift.
    """
    top = d1d2.sort_values("psi", ascending=False).head(15).reset_index(drop=True)

    fig = plt.figure(figsize=(11.0, 5.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[3, 1.1])

    ax = fig.add_subplot(gs[0])
    y = np.arange(len(top))
    colors = top["status"].map(STATUS_COLORS)
    ax.barh(y, top["psi"], color=colors, alpha=0.9)
    for yi, v in zip(y, top["psi"]):
        ax.text(v + 0.03, yi, f"{v:.2f}", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_yticks(y, top["column"])
    ax.axvline(0.10, color="#f39c12", ls="--", lw=1.2, label="0.10 — moderate")
    ax.axvline(0.25, color="#c0392b", ls="--", lw=1.2, label="0.25 — significant")
    ax.set_xlabel("Population Stability Index (PSI)")
    ax.set_title("Top-15 PSI — balanced cycles: Day 1 (0–24h) vs Day 2 (24–48h)")
    ax.legend(fontsize=8, loc="lower right")

    tod_ax = fig.add_subplot(gs[1])
    tod_split = float(drift.loc[drift["column"] == "TimeOfDay", "psi"].iloc[0])
    tod_balanced = float(d1d2.loc[d1d2["column"] == "TimeOfDay", "psi"].iloc[0])
    tod_labels = ["Temporal split\n(0–36h vs 36–48h)", "Balanced cycles\n(Day 1 vs Day 2)"]
    tod_colors = ["#c0392b", "#27ae60"]
    tod_ax.barh(tod_labels, [tod_split, tod_balanced], color=tod_colors, alpha=0.9)
    for yi, v in enumerate([tod_split, tod_balanced]):
        tod_ax.text(v * 1.4, yi, f"{v:.3f}", va="center", fontsize=8)
    tod_ax.set_xscale("log")
    tod_ax.set_xlim(0.005, 30)
    tod_ax.axvline(0.25, color="#c0392b", ls="--", lw=1.0)
    tod_ax.set_title("TimeOfDay PSI:\nsplit geometry vs balanced cycles", fontsize=9)
    _save(fig, "drift_psi.png")


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    a = load_artifacts()
    eda_overview(a["eda"])
    model_comparison(a["comparison"])
    pr_curves(a["curves"], a["eda"]["fraud_rate"])
    payments_pnl_curve(a["grids"])
    temporal_vs_cv(a["comparison"], a["temporal"])
    drift_psi(a["drift"], a["d1d2_drift"])


if __name__ == "__main__":
    main()