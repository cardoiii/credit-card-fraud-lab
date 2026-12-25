# Interactive fraud-model results explorer (marimo app).
#
# Showcases the committed Tier-2 artifacts produced by ``scripts/run_experiments.py``.
# Nothing is retrained here and the raw CSV is never loaded -- every number below is
# computed live from the artifact files in ``artifacts/``.
#
# Pass 1 scope: app shell, header + thesis + KPI strip, tab container, Tab 1 (EDA &
# data limits), Tab 2 (models & temporal split), and placeholder Tabs 3-6.
#
# Run with:  uv run marimo run notebooks/fraud_explorer.py

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")

with app.setup:
    import json
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    import marimo as mo

    try:  # marimo provides __file__; guard for exotic runtimes anyway.
        artifact_dir = Path(__file__).resolve().parent.parent / "artifacts"
    except NameError:  # pragma: no cover
        artifact_dir = Path("artifacts")
    if not (artifact_dir / "model_comparison.csv").exists():
        artifact_dir = Path("artifacts")

    REQUIRED_ARTIFACTS = [
        "eda_summary.json",
        "experiment_meta.json",
        "model_comparison.csv",
        "threshold_grids.csv",
        "fold_metrics.csv",
        "temporal_comparison.csv",
        "pr_curves.csv",
    ]

    # Business-cost model for the derived Tab 2 metrics (mirrors metrics.py).
    PERIOD_DAYS = 2.0
    REVIEW_COST = 10.0
    CHARGEBACK_FEE = 20.0
    DECLINE_COST = 5.0

    def money(x: float) -> str:
        return f"${x:,.0f}"

    def recall_at_budget(rows: pd.DataFrame, budget: float) -> float:
        """Best recall achievable at <= ``budget`` reviews/day (metrics.py rule).

        ``rows`` must be one model_key's grid (any order). reviewed_per_day is
        (tp + fp) / PERIOD_DAYS; among fitting thresholds pick max recall, then
        max precision, then fewest reviews (stable sort). Returns 0.0 if none fit.
        """
        reviewed = (rows["tp"] + rows["fp"]).to_numpy(dtype=float) / PERIOD_DAYS
        mask = reviewed <= budget
        if not mask.any():
            return 0.0
        sub = rows[mask].copy()
        sub["_rpd"] = reviewed[mask]
        sub = sub.sort_values(
            ["recall", "precision", "_rpd"],
            ascending=[False, False, True],
            kind="stable",
        )
        return float(sub["recall"].iloc[0])


@app.cell
def load_data():
    missing = [n for n in REQUIRED_ARTIFACTS if not (artifact_dir / n).exists()]
    mo.stop(
        bool(missing),
        mo.callout(
            mo.md(
                "**Artifacts missing.** Looked in `" + str(artifact_dir) + "` for:\n\n"
                + "\n".join(f"- `{m}`" for m in missing)
                + "\n\nGenerate them with `uv run python scripts/run_experiments.py`."
            ),
            kind="warn",
        ),
    )

    edata = json.loads((artifact_dir / "eda_summary.json").read_text(encoding="utf-8"))
    meta = json.loads((artifact_dir / "experiment_meta.json").read_text(encoding="utf-8"))
    comparison = pd.read_csv(artifact_dir / "model_comparison.csv")
    grids = pd.read_csv(artifact_dir / "threshold_grids.csv")
    folds = pd.read_csv(artifact_dir / "fold_metrics.csv")
    temporal = pd.read_csv(artifact_dir / "temporal_comparison.csv")
    curves = pd.read_csv(artifact_dir / "pr_curves.csv")

    # Per-model_key business metrics derived from threshold_grids.csv (mirrors metrics.py).
    derived = []
    for key, g in grids.groupby("model_key"):
        g = g.sort_values("threshold").reset_index(drop=True)
        baseline = float(
            (g["tp_amount_sum"] + g["fn_amount_sum"]).iloc[0]
            + (g["tp"] + g["fn"]).iloc[0] * CHARGEBACK_FEE
        )
        alerts = g["tp"] + g["fp"]
        total = (
            (g["fn_amount_sum"] + g["fn"] * CHARGEBACK_FEE)
            + alerts * REVIEW_COST
            + g["fp"] * DECLINE_COST
        )
        net = baseline - total
        best = int(net.idxmax())
        derived.append(
            {
                "model_key": key,
                "best_net_threshold": float(g["threshold"].iloc[best]),
                "payments_net_benefit": float(net.iloc[best]),
                "recall_at_100_per_day": recall_at_budget(g, 100.0),
                "recall_at_500_per_day": recall_at_budget(g, 500.0),
            }
        )
    derived = pd.DataFrame(derived)

    cv_table = comparison.merge(derived, on="model_key", how="left")
    cv_table = cv_table.sort_values("pr_auc", ascending=False).reset_index(drop=True)

    kpis = {
        "clean_rows": int(edata["clean_rows"]),
        "duplicates_removed": int(edata["duplicates_removed"]),
        "fraud_rate": float(edata["fraud_rate"]),
        "best_pr_auc": float(comparison["pr_auc"].max()),
        "best_net_benefit": float(derived["payments_net_benefit"].max()),
        "cv_runtime_min": float(meta["runtime_seconds"]) / 60.0,
        "naive_accuracy": 1.0 - float(edata["fraud_rate"]),
    }
    return comparison, curves, cv_table, edata, folds, kpis, temporal


@app.cell
def header(kpis):
    mo.md(
        f"""
        # Credit-Card Fraud Model Explorer

        **Thesis.** Fraud is only {kpis["fraud_rate"]:.2%} of traffic, so accuracy is a trap:
        predicting "no fraud" everywhere scores {kpis["naive_accuracy"]:.2%} while catching
        nothing. We judge models by **recall under a review budget** and **payments net
        benefit** — never raw accuracy.

        Every number below is computed live from the committed artifacts in `artifacts/`;
        nothing is retrained here and the raw CSV is never loaded.
        """
    )


@app.cell
def kpi_strip(kpis):
    mo.hstack(
        [
            mo.stat(label="Clean Rows", value=f"{kpis['clean_rows']:,}"),
            mo.stat(label="Duplicates Removed", value=f"{kpis['duplicates_removed']:,}"),
            mo.stat(label="Fraud Rate", value=f"{kpis['fraud_rate']:.3%}"),
            mo.stat(label="Best OOF PR-AUC", value=f"{kpis['best_pr_auc']:.3f}"),
            mo.stat(label="Best Net Benefit", value=money(kpis["best_net_benefit"])),
            mo.stat(label="CV Runtime", value=f"{kpis['cv_runtime_min']:.1f} min"),
        ],
        widths="equal",
    )


@app.cell
def tab1_hour_fig(edata):
    by_hour = edata["fraud_rate_by_hour"]
    hours = sorted(by_hour, key=int)
    rates = [by_hour[h]["fraud_rate"] for h in hours]
    hour_fig, hour_ax = plt.subplots(figsize=(7.5, 3.6))
    hour_ax.bar([int(h) for h in hours], rates, color="#c0392b", alpha=0.85)
    hour_ax.set_xlabel("Relative Hour (Time mod 86400, in 0-23)")
    hour_ax.set_ylabel("Fraud Rate")
    hour_ax.set_title("Fraud Rate by Relative Hour (24h cycle)")
    hour_ax.set_xticks(range(0, 24, 2))
    plt.close(hour_fig)
    return (hour_fig,)


@app.cell
def tab1_amount_fig(edata):
    hist = edata["amount_log_histogram"]
    edges = np.asarray(hist["bin_edges"], dtype=float)
    centers = np.sqrt(edges[:-1] * edges[1:])
    legit = np.asarray(hist["counts_by_class"]["0"], dtype=float)
    fraud = np.asarray(hist["counts_by_class"]["1"], dtype=float)
    amount_fig, amount_ax = plt.subplots(figsize=(7.5, 3.6))
    amount_ax.bar(centers, np.maximum(legit, 0.5), width=centers * 0.85,
                  color="#2980b9", alpha=0.6, label="legit")
    amount_ax.bar(centers, np.maximum(fraud, 0.5), width=centers * 0.85,
                  color="#c0392b", alpha=0.85, label="fraud")
    amount_ax.set_xscale("log")
    amount_ax.set_yscale("log")
    amount_ax.set_xlabel("Amount (log-spaced bins)")
    amount_ax.set_ylabel("Count (log)")
    amount_ax.set_title("Amount Distribution - Legit vs Fraud")
    amount_ax.legend()
    plt.close(amount_fig)
    return (amount_fig,)


@app.cell
def tab1_content(amount_fig, hour_fig):
    tab1_content = mo.vstack(
        [
            mo.md("## Tab 1 - EDA & Data Limits"),
            mo.hstack([hour_fig, amount_fig], widths="equal"),
            mo.callout(
                mo.md(
                    "**`Time` is elapsed seconds, not wall-clock.** It counts seconds since the "
                    "first transaction across a ~48-hour window. \"Relative Hour\" is "
                    "`Time mod 86400` mapped to 0-23 - a position in the 24-hour cycle of the "
                    "collection window, so it repeats across the two days and is *not* the actual "
                    "time of day."
                ),
                kind="info",
            ),
            mo.callout(
                mo.md(
                    "**Anonymized features, no identities.** `V1`-`V28` are PCA-transformed and "
                    "anonymized; `Amount` is the only raw monetary feature. There are no cardholder "
                    "or merchant IDs, so velocity / spending-pattern features cannot be built."
                ),
                kind="info",
            ),
        ]
    )
    return (tab1_content,)


@app.cell
def pr_ms(comparison, curves):
    keys = sorted(set(curves["model_key"]))
    top_keys = (
        comparison.sort_values("pr_auc", ascending=False)["model_key"].head(4).tolist()
    )
    defaults = list(
        dict.fromkeys(
            k
            for k in top_keys + ["logistic_regression_balanced__none", "amount_only_lr__none"]
            if k in keys
        )
    )
    pr_ms = mo.ui.multiselect(keys, value=defaults, label="Models to compare (PR curves)")
    return (pr_ms,)


@app.cell
def pr_fig(curves, edata, pr_ms):
    selected = pr_ms.value or []
    pr_curve_fig, pr_ax = plt.subplots(figsize=(8.5, 4.5))
    for p_key in selected:
        curve = curves[curves["model_key"] == p_key].sort_values("recall")
        pr_ax.plot(curve["recall"], curve["precision"], lw=2, label=p_key)
    pr_ax.axhline(
        edata["fraud_rate"], ls="--", color="gray", lw=1.2,
        label=f"no-skill ({edata['fraud_rate']:.4f})",
    )
    pr_ax.set_xlabel("Recall")
    pr_ax.set_ylabel("Precision")
    pr_ax.set_title("Precision-Recall Curves")
    pr_ax.set_xlim(0, 1.02)
    pr_ax.set_ylim(0, 1.02)
    pr_ax.legend(fontsize=8, loc="lower left")
    plt.close(pr_curve_fig)
    return (pr_curve_fig,)


@app.cell
def cv_table_widget(cv_table):
    cv_cols = [
        "model_name", "resampling", "pr_auc", "roc_auc", "recall", "precision", "f1",
        "recall_at_100_per_day", "recall_at_500_per_day", "payments_net_benefit",
        "best_net_threshold",
    ]
    cv_table_widget = mo.ui.table(
        cv_table[cv_cols],
        label="CV results - click a header to sort",
        show_search=True,
        show_download=True,
        max_height=420,
    )
    return (cv_table_widget,)


@app.cell
def grouped_fig(comparison):
    g_order = (
        comparison.groupby("model_name")["pr_auc"].max().sort_values(ascending=False).index.tolist()
    )
    g_x = np.arange(len(g_order))
    g_width = 0.38
    g_fig, g_ax = plt.subplots(figsize=(9.0, 4.2))
    for g_offset, g_resampling, g_color in [
        (-g_width / 2, "none", "#2980b9"),
        (g_width / 2, "k_smoteenn", "#e67e22"),
    ]:
        g_vals, g_errs = [], []
        for g_name in g_order:
            g_row = comparison[
                (comparison["model_name"] == g_name) & (comparison["resampling"] == g_resampling)
            ]
            g_vals.append(float(g_row["pr_auc"].iloc[0]))
            g_errs.append(float(g_row["pr_auc_fold_std"].iloc[0]))
        g_ax.bar(g_x + g_offset, g_vals, g_width, yerr=g_errs, capsize=3,
                 label=g_resampling, color=g_color, alpha=0.85)
    g_ax.set_xticks(g_x)
    g_ax.set_xticklabels(g_order, rotation=30, ha="right", fontsize=8)
    g_ax.set_ylabel("OOF PR-AUC")
    g_ax.set_title("PR-AUC by Model & Resampling (bars = fold mean, whiskers = fold std)")
    g_ax.legend(fontsize=9)
    plt.close(g_fig)
    return (g_fig,)


@app.cell
def strip_fig(folds):
    s_order = folds.groupby("model_name")["pr_auc"].max().sort_values(ascending=False).index.tolist()
    s_pos = {s_name: i for i, s_name in enumerate(s_order)}
    rng = np.random.default_rng(0)
    s_fig, s_ax = plt.subplots(figsize=(9.0, 4.2))
    for s_resampling, s_color, s_offset in [
        ("none", "#2980b9", -0.13),
        ("k_smoteenn", "#e67e22", 0.13),
    ]:
        for s_name in s_order:
            sub = folds[
                (folds["model_name"] == s_name) & (folds["resampling"] == s_resampling)
            ]
            xs = s_pos[s_name] + s_offset + rng.uniform(-0.06, 0.06, len(sub))
            s_ax.scatter(xs, sub["pr_auc"], s=28, color=s_color, alpha=0.75,
                         label=s_resampling if s_name == s_order[0] else None)
    s_ax.set_xticks(range(len(s_order)))
    s_ax.set_xticklabels(s_order, rotation=30, ha="right", fontsize=8)
    s_ax.set_ylabel("PR-AUC (per fold)")
    s_ax.set_title("Per-Fold PR-AUC Spread (5 folds per model)")
    s_ax.legend(fontsize=9)
    plt.close(s_fig)
    return (s_fig,)


@app.cell
def temporal_table(temporal):
    tt_cols = [
        "model_name", "n_train", "n_test", "threshold",
        "test_precision", "test_recall", "test_f1", "test_roc_auc", "test_pr_auc",
        "test_net_benefit",
    ]
    temporal_table = mo.ui.table(
        temporal[tt_cols],
        label="Temporal split - train 0-36h, test 36-48h",
        show_search=True,
        show_download=True,
    )
    return (temporal_table,)


@app.cell
def temporal_fig(comparison, temporal):
    cv_none = comparison[comparison["resampling"] == "none"].set_index("model_name")["pr_auc"]
    names = temporal["model_name"].tolist()
    tf_x = np.arange(len(names))
    tf_fig, tf_ax = plt.subplots(figsize=(9.0, 4.2))
    tf_ax.bar(
        tf_x - 0.19, [float(cv_none[n]) for n in names], 0.38,
        label="CV OOF PR-AUC (none)", color="#2980b9", alpha=0.85,
    )
    tf_ax.bar(
        tf_x + 0.19, temporal["test_pr_auc"].astype(float), 0.38,
        label="Temporal test PR-AUC", color="#8e44ad", alpha=0.85,
    )
    tf_ax.set_xticks(tf_x)
    tf_ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    tf_ax.set_ylabel("PR-AUC")
    tf_ax.set_title("Stratified CV vs Temporal Test (resampling = none)")
    tf_ax.legend(fontsize=9)
    plt.close(tf_fig)
    return (tf_fig,)


@app.cell
def tab2_content(
    cv_table_widget,
    g_fig,
    pr_curve_fig,
    pr_ms,
    s_fig,
    temporal,
    temporal_table,
    tf_fig,
):
    memorized = temporal.loc[temporal["train_f1"] >= 0.99, "model_name"].tolist()
    items = [
        mo.md("## Tab 2 - Models & Temporal Split"),
        cv_table_widget,
        mo.hstack([g_fig, s_fig], widths="equal"),
        mo.md("### Stratified CV vs Temporal Split (train 0-36h -> test 36-48h)"),
        temporal_table,
        tf_fig,
    ]
    if memorized:
        items.append(
            mo.callout(
                mo.md(
                    "**Candid caveat - the temporal split leaks in-sample thresholds.** The tree "
                    "models' thresholds were selected on train predictions, so their train F1 is "
                    "1.0 (" + ", ".join(memorized) + "). Their temporal test numbers are "
                    "optimistic; the stratified-CV columns above are the honest comparison."
                ),
                kind="warn",
            )
        )
    items += [
        mo.md("### Precision-Recall Overlay (out-of-fold)"),
        pr_ms,
        pr_curve_fig,
    ]
    tab2_content = mo.vstack(items)
    return (tab2_content,)


@app.cell
def tab3_content():
    tab3_content = mo.md(
        "## Tab 3 - Calibration\n\n"
        "_Placeholder - Pass 2 will render reliability diagrams from `calibration_curves.csv`._"
    )
    return (tab3_content,)


@app.cell
def tab4_content():
    tab4_content = mo.md(
        "## Tab 4 - Threshold Drift\n\n"
        "_Placeholder - Pass 2 will visualize score / threshold drift from `drift_report.csv`._"
    )
    return (tab4_content,)


@app.cell
def tab5_content():
    tab5_content = mo.md(
        "## Tab 5 - Feature Importance\n\n"
        "_Placeholder - Pass 2 will plot importances from `feature_importance.csv`._"
    )
    return (tab5_content,)


@app.cell
def tab6_content():
    tab6_content = mo.md(
        "## Tab 6 - OOS Thresholds\n\n"
        "_Placeholder - Pass 2 will show out-of-sample threshold selection from "
        "`oos_thresholds.csv`._"
    )
    return (tab6_content,)


@app.cell
def tabs(
    tab1_content,
    tab2_content,
    tab3_content,
    tab4_content,
    tab5_content,
    tab6_content,
):
    mo.ui.tabs(
        {
            "1. EDA & Data Limits": tab1_content,
            "2. Models & Temporal Split": tab2_content,
            "3. Calibration": tab3_content,
            "4. Threshold Drift": tab4_content,
            "5. Feature Importance": tab5_content,
            "6. OOS Thresholds": tab6_content,
        }
    )


if __name__ == "__main__":
    app.run()
