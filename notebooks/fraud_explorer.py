# Interactive fraud-model results explorer (marimo app).
#
# Showcases artifacts produced by ``scripts/run_experiments.py``: EDA, model
# comparison, fold stability, PR curves, and an instant threshold / business-cost
# simulator. All numbers are computed live from the committed CSV/JSON artifacts
# -- nothing is retrained here and the raw CSV is never loaded.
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

    edata = json.loads((artifact_dir / "eda_summary.json").read_text())
    meta = json.loads((artifact_dir / "experiment_meta.json").read_text())
    comparison = pd.read_csv(artifact_dir / "model_comparison.csv")
    folds = pd.read_csv(artifact_dir / "fold_metrics.csv")
    curves = pd.read_csv(artifact_dir / "pr_curves.csv").dropna(subset=["threshold"])
    grids = pd.read_csv(artifact_dir / "threshold_grids.csv")

    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "font.size": 10,
        }
    )

    AMOUNT_MODE = "Transaction Amount (actual missed-fraud $)"
    FIXED_MODE = "Fixed Cost per Missed Fraud"

    def money(x: float) -> str:
        return f"${x:,.0f}"

    def new_axes(*subplots, figsize=(9.0, 4.2), **kw):
        """Close stale figures (slider re-runs) and return a fresh figure."""
        plt.close("all")
        return plt.subplots(*subplots, figsize=figsize, constrained_layout=True, **kw)

    def pick_threshold(rows: pd.DataFrame, slider_value: float) -> int:
        """Index of the grid row closest to the slider value."""
        thr = rows["threshold"].to_numpy()
        idx = int(np.searchsorted(thr, slider_value))
        idx = min(max(idx, 0), len(rows) - 1)
        if idx > 0 and abs(thr[idx - 1] - slider_value) < abs(thr[idx] - slider_value):
            idx -= 1
        return idx

    def cost_column(rows: pd.DataFrame, fp_cost: float, fn_cost: float, amount_mode: bool) -> np.ndarray:
        if amount_mode:
            return rows["fn_amount_sum"].to_numpy() + rows["fp"].to_numpy() * fp_cost
        return rows["fn"].to_numpy() * fn_cost + rows["fp"].to_numpy() * fp_cost


@app.cell
def title():
    mo.md("""
    # Credit Card Fraud Detection — Model Explorer

    Leakage-free 5-fold cross-validation over 283k transactions, comparing four
    classifiers with and without K-Means-SMOTE + Edited-Nearest-Neighbour
    resampling. All results below are read from precomputed artifacts.
    """)


@app.cell
def executive_summary():
    pivot = comparison.pivot(index="model_name", columns="resampling", values="pr_auc")
    best = comparison.iloc[0]
    lines = []
    for _model in pivot.index:
        delta = pivot.loc[_model, "k_smoteenn"] - pivot.loc[_model, "none"]
        sign = "+" if delta >= 0 else ""
        lines.append(f"- **{_model}**: PR-AUC {sign}{delta:.3f} with resampling")
    mo.md(
        "## Key finding\n"
        f"The baseline **{best['model_name']}** ({best['resampling']}) leads at "
        f"**PR-AUC {best['pr_auc']:.4f}** (ROC-AUC {best['roc_auc']:.4f}).\n"
        "K-SMOTEENN resampling helps some models and distorts others:\n"
        + "\n".join(lines)
        + "\n\nTree models benefit from the balanced synthetic view, while "
        "Logistic Regression's probability calibration degrades under resampling."
    )


@app.cell
def kpi_strip():
    ds = meta["dataset"]
    ver = meta["versions"]
    _stats = mo.hstack(
        [
            mo.stat(f"{ds['clean_rows']:,}", label="Clean Transactions"),
            mo.stat(f"{ds['duplicates_removed']:,}", label="Duplicates Removed"),
            mo.stat(f"{ds['fraud_rate'] * 100:.2f}%", label="Fraud Rate"),
            mo.stat(f"{comparison['pr_auc'].max():.4f}", label="Best OOF PR-AUC"),
            mo.stat(f"{meta['runtime_seconds'] / 60:.1f} min", label="CV Runtime"),
        ],
        justify="start",
        wrap=True,
    )
    caption = mo.md(
        f"*Python {ver['python']} · pandas {ver['pandas']} · numpy {ver['numpy']} · "
        f"scikit-learn {ver['scikit-learn']} · imbalanced-learn {ver['imbalanced-learn']} · "
        f"xgboost {ver['xgboost']} · {meta['cli']['n_splits']}-fold CV*"
    )
    mo.vstack([_stats, caption])


@app.cell
def eda_section():
    mo.md("""
    ## Exploratory Data Analysis
    """)


@app.cell
def eda_plots():
    _fig, (_ax1, _ax2) = new_axes(1, 2, figsize=(11.0, 4.2))

    hours = np.arange(24)
    rates = np.array([
        edata["fraud_rate_by_hour"][str(h)]["fraud_rate"] or 0.0 for h in hours
    ])
    _ax1.bar(hours, rates * 100, color="#d62728", alpha=0.75)
    _ax1.axhline(edata["fraud_rate"] * 100, ls="--", color="gray", lw=1,
                 label=f"overall ({edata['fraud_rate'] * 100:.2f}%)")
    _ax1.set_xlabel("Hour of day")
    _ax1.set_ylabel("Fraud rate (%)")
    _ax1.set_title("Fraud rate by hour of day")
    _ax1.legend()

    edges = np.asarray(edata["amount_log_histogram"]["bin_edges"])
    for cls, _color, label in (("0", "#1f77b4", "Legit"), ("1", "#d62728", "Fraud")):
        counts = np.asarray(edata["amount_log_histogram"]["counts_by_class"][cls])
        _ax2.bar(edges[:-1], counts, width=np.diff(edges), align="edge",
                 color=_color, alpha=0.6, label=label)
    _ax2.set_xscale("log")
    _ax2.set_yscale("log")
    _ax2.set_xlabel("Transaction amount ($) — log bins")
    _ax2.set_ylabel("Count — log scale")
    _ax2.set_title("Amount distribution: Legit vs Fraud")
    _ax2.legend()
    _fig


@app.cell
def comparison_section():
    mo.md("""
    ## Model Comparison & Fold Stability
    """)


@app.cell
def comparison_table():
    cols = [
        "model_name", "resampling", "pr_auc", "roc_auc",
        "precision", "recall", "f1", "pr_auc_fold_std", "optimal_threshold",
    ]
    table = comparison[cols].copy()
    for col in cols[2:]:
        table[col] = table[col].round(4)
    mo.ui.table(
        table,
        selection=None,
        show_data_types=False,
        show_download=True,
        label="Sorted by PR-AUC (click headers to sort)",
    )


@app.cell
def pr_auc_bars():
    order = [m for m in ("logistic_regression", "decision_tree", "random_forest", "xgboost")
             if m in set(comparison["model_name"])]
    width = 0.38
    _fig, _ax = new_axes(figsize=(9.0, 4.5))
    x = np.arange(len(order))
    for offset, _mode, _color in ((-width / 2, "none", "#4c72b0"),
                                  (width / 2, "k_smoteenn", "#dd8452")):
        vals, errs = [], []
        for _model in order:
            row = comparison[(comparison["model_name"] == _model)
                             & (comparison["resampling"] == _mode)]
            vals.append(float(row["pr_auc"].iloc[0]))
            errs.append(float(row["pr_auc_fold_std"].iloc[0]))
        _ax.bar(x + offset, vals, width, yerr=errs, capsize=4,
                label=_mode, color=_color, alpha=0.85)
    _ax.set_xticks(x, [m.replace("_", "\n") for m in order])
    _ax.set_ylabel("OOF PR-AUC")
    _ax.set_title("OOF PR-AUC by model and resampling (bars show ±1 fold std)")
    _ax.legend()
    _fig


@app.cell
def fold_stability():
    _fig, _ax = new_axes(figsize=(9.0, 4.2))
    markers = {"logistic_regression": "o", "decision_tree": "s",
               "random_forest": "^", "xgboost": "D"}
    rng = np.random.default_rng(0)
    for _key, grp in folds.groupby("model_key"):
        _model = grp["model_name"].iloc[0]
        _mode = grp["resampling"].iloc[0]
        jitter = rng.uniform(-0.09, 0.09, len(grp))
        _ax.scatter(grp["fold"].to_numpy() + jitter, grp["pr_auc"].to_numpy(),
                    marker=markers.get(_model, "o"), alpha=0.7,
                    label=f"{_model} · {_mode}")
        _ax.hlines(grp["pr_auc"].mean(), grp["fold"].min() - 0.4, grp["fold"].max() + 0.4,
                   colors="gray", lw=0.8, alpha=0.6)
    _ax.set_xlabel("CV fold")
    _ax.set_ylabel("Fold PR-AUC")
    _ax.set_title("Per-fold PR-AUC (fold-to-fold variance)")
    _ax.legend(fontsize=8, ncol=2)
    _fig


@app.cell
def pr_section():
    mo.md("""
    ## Precision-Recall Curves
    """)


@app.cell
def pr_selector():
    _keys = sorted(set(curves["model_key"]))
    top_keys = comparison["model_key"].head(4).tolist()
    _default = [k for k in top_keys + ["logistic_regression__none"] if k in _keys]
    pr_selector = mo.ui.multiselect(_keys, value=_default, label="Models to compare")
    pr_selector
    return (pr_selector,)


@app.cell
def pr_plot(pr_selector):
    selected = pr_selector.value or []
    _fig, _ax = new_axes(figsize=(9.0, 4.5))
    for _key in selected:
        curve = curves[curves["model_key"] == _key]
        _ax.plot(curve["threshold"], curve["recall"], lw=2, label=_key)
    _ax.axhline(edata["fraud_rate"], ls="--", color="gray", lw=1.2,
                label=f"no-skill baseline ({edata['fraud_rate']:.4f})")
    _ax.set_xlabel("Decision threshold")
    _ax.set_ylabel("Recall")
    _ax.set_title("Precision-Recall trade-off (recall vs threshold)")
    _ax.set_xlim(0, 1.02)
    _ax.set_ylim(0, 1.02)
    _ax.legend(fontsize=8, ncol=2)
    _fig


@app.cell
def simulator_section():
    mo.md("""
    ## Threshold & Business-Cost Simulator

    Pick a model and cost assumptions; every readout below is an exact row from
    the precomputed threshold grid, so it responds instantly.
    """)


@app.cell
def model_dropdown():
    _keys = list(grids["model_key"].unique())
    _default = comparison.iloc[0]["model_key"]
    model_dropdown = mo.ui.dropdown(
        options=_keys, value=_default if _default in _keys else _keys[0],
        label="Model",
    )
    model_dropdown
    return (model_dropdown,)


@app.cell
def cost_mode_radio():
    cost_mode_radio = mo.ui.radio(
        options=[AMOUNT_MODE, FIXED_MODE],
        value=AMOUNT_MODE,
        label="Cost model",
    )
    cost_mode_radio
    return (cost_mode_radio,)


@app.cell
def fp_cost_slider():
    fp_cost_slider = mo.ui.slider(0, 100, 1, 10, show_value=True,
                                  label="Cost per false alert — review / customer friction ($)")
    fp_cost_slider
    return (fp_cost_slider,)


@app.cell
def fn_cost_slider():
    fn_cost_slider = mo.ui.slider(50, 1000, 25, 100, show_value=True,
                                  label="Fixed cost per missed fraud ($)")
    fn_cost_slider
    return (fn_cost_slider,)


@app.cell
def threshold_slider():
    threshold_slider = mo.ui.slider(0.0001, 0.99, 0.005, 0.5, show_value=True,
                                    label="Decision threshold")
    threshold_slider
    return (threshold_slider,)


@app.cell
def simulator_kpis(
    cost_mode_radio,
    fn_cost_slider,
    fp_cost_slider,
    model_dropdown,
    threshold_slider,
):
    _key = model_dropdown.value
    _rows = grids[grids["model_key"] == _key].sort_values("threshold").reset_index(drop=True)
    _amount_mode = cost_mode_radio.value == AMOUNT_MODE
    _rows = _rows.assign(total_cost=cost_column(_rows, fp_cost_slider.value, fn_cost_slider.value, _amount_mode))
    _sel_idx = pick_threshold(_rows, threshold_slider.value)
    _opt_idx = int(_rows["total_cost"].to_numpy().argmin())
    _sel, opt = _rows.iloc[_sel_idx], _rows.iloc[_opt_idx]
    _stats = mo.hstack(
        [
            mo.stat(money(_sel["total_cost"]), label=f"Cost @ {_sel['threshold']:.4f}"),
            mo.stat(f"{money(opt['total_cost'])} @ {opt['threshold']:.4f}",
                    label="Optimal cost / threshold"),
            mo.stat(money(_sel["tp_amount_sum"]), label="Caught fraud ($)"),
            mo.stat(money(_sel["fn_amount_sum"]), label="Missed fraud ($)"),
            mo.stat(f"{int(_sel['tp'] + _sel['fp']):,}", label="Alert volume (TP+FP)"),
            mo.stat(f"{_sel['precision']:.3f}", label="Precision"),
            mo.stat(f"{_sel['recall']:.3f}", label="Recall"),
            mo.stat(f"{_sel['f1']:.3f}", label="F1"),
        ],
        justify="start",
        wrap=True,
    )
    note = mo.md(
        f"*{_key} — grid snapped to threshold {_sel['threshold']:.4f}; "
        f"cost-optimal threshold is {opt['threshold']:.4f}.*"
    )
    mo.vstack([_stats, note])


@app.cell
def simulator_plots(
    cost_mode_radio,
    fn_cost_slider,
    fp_cost_slider,
    model_dropdown,
    threshold_slider,
):
    _key = model_dropdown.value
    _rows = grids[grids["model_key"] == _key].sort_values("threshold").reset_index(drop=True)
    _amount_mode = cost_mode_radio.value == AMOUNT_MODE
    _rows = _rows.assign(total_cost=cost_column(_rows, fp_cost_slider.value, fn_cost_slider.value, _amount_mode))
    _sel_idx = pick_threshold(_rows, threshold_slider.value)
    _opt_idx = int(_rows["total_cost"].to_numpy().argmin())
    _sel = _rows.iloc[_sel_idx]

    _fig, (_ax1, _ax2) = new_axes(1, 2, figsize=(11.0, 4.2))

    _ax1.plot(_rows["threshold"], _rows["total_cost"], lw=2, color="#4c72b0")
    _ax1.axvline(_rows["threshold"].iloc[_opt_idx], color="#2ca02c", ls="-", lw=1.5,
                 label=f"optimal ({_rows['threshold'].iloc[_opt_idx]:.4f})")
    _ax1.axvline(_sel["threshold"], color="#d62728", ls="--", lw=1.5,
                 label=f"selected ({_sel['threshold']:.4f})")
    _ax1.scatter([_rows["threshold"].iloc[_opt_idx]], [_rows["total_cost"].iloc[_opt_idx]],
                 color="#2ca02c", zorder=5)
    _ax1.set_xlabel("Decision threshold")
    _ax1.set_ylabel("Total cost ($)")
    _ax1.set_title("Business cost vs threshold")
    _ax1.legend(fontsize=8)

    matrix = np.array([[_sel["tn"], _sel["fp"]], [_sel["fn"], _sel["tp"]]], dtype=float)
    im = _ax2.imshow(np.log1p(matrix), cmap="Blues")
    for (r, c), name in zip([(0, 0), (0, 1), (1, 0), (1, 1)], ["TN", "FP", "FN", "TP"]):
        _ax2.text(c, r, f"{name}\n{int(matrix[r, c]):,}", ha="center", va="center",
                  fontsize=11, color="white" if matrix[r, c] > matrix.max() / 2 else "black")
    _ax2.set_xticks([0, 1], ["Predicted legit", "Predicted fraud"])
    _ax2.set_yticks([0, 1], ["Actual legit", "Actual fraud"])
    _ax2.set_title(f"Confusion matrix @ threshold {_sel['threshold']:.4f}")
    _ax2.grid(False)
    _fig.colorbar(im, ax=_ax2, fraction=0.046, pad=0.04)
    _fig


@app.cell
def methodology_callout():
    mo.callout(
        mo.md(
            "### Methodology\n"
            "- **Leakage-free CV**: `StratifiedKFold` with `StandardScaler`, K-Means-SMOTE, "
            "and ENN fitted strictly *inside* `imblearn.pipeline.Pipeline` folds — the test "
            "fold is never seen by any transformer or resampler.\n"
            "- **Why resampling is a mixed bag**: balancing clusters lets tree ensembles "
            "(Random Forest, XGBoost) and single Decision Trees find stronger fraud signal "
            "(PR-AUC gains), but resampling re-weights the training prior, so Logistic "
            "Regression's calibrated probabilities drift and its PR-AUC drops.\n"
            "- **Next steps**: XGBoost `scale_pos_weight` as a cheaper alternative to SMOTE, "
            "probability calibration (CalibratedClassifierCV), and downstream relational "
            "modelling on the 3NF schema in `sql/`."
        ),
        kind="info",
        title="Methodology & next steps",
    )


if __name__ == "__main__":
    app.run()
