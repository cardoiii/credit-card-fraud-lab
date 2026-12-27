# Credit Card Fraud Detection Lab

End-to-end fraud-detection lab on the [Kaggle MLG-ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 European cardholder transactions, **473 fraud (0.167%)**. The point of this repo is not a leaderboard score: it is a rigorous, artifact-backed treatment of extreme class imbalance — leakage-free evaluation, a temporal holdout, payments-P&L threshold economics, drift monitoring, and an interactive marimo explorer that runs without the raw data.

Every number below is pulled from committed artifacts in `artifacts/`; viewing the results never requires the dataset.

## Executive summary

- **Best out-of-fold PR-AUC: 0.8410** (`xgboost__none`), with `xgboost_weighted__none` (0.8402) and `random_forest__none` (0.8342) close behind. Under 0.17% fraud, ranking quality (PR-AUC) and money (P&L) are the metrics that matter — not accuracy.
- **Finding 1 — XGBoost stability diagnostic.** At the ~530:1 class imbalance, the default `max_delta_step=0` let float32 logits underflow (~3×10⁻³⁹) on CV folds 1–3, silently destabilizing training and corrupting the temporal inner-CV fold selection. Setting `max_delta_step=1` on every XGBoost builder lifted CV `xgboost__none` from PR-AUC 0.7598 to **0.8410** — now #1 overall, trained in 8.2 s, ~23× faster than Random Forest (191.4 s) — and temporal `xgboost` test PR-AUC from 0.6785 to **0.8003**.
- **Finding 2 — K-SMOTEENN is not a free win.** Resampling lowered out-of-fold PR-AUC on every ensemble and linear model (XGBoost 0.8410 → 0.8173, weighted XGBoost 0.8402 → 0.8193, Random Forest 0.8342 → 0.8174, LR 0.7425 → 0.5956, balanced LR 0.7131 → 0.5985) and improved only Decision Tree (0.5724 → 0.6238).
- **Finding 3 — inner-CV temporal thresholds + balanced-cycle drift.** Temporal decision thresholds are now chosen by a 3-fold stratified inner CV *inside* the 0–36 h training window and applied unchanged to 36–48 h: `xgboost_weighted` leads the test window on PR-AUC (**0.8012**), F1 (**0.8269**), and net benefit (**$12,895.58**) at t = 0.498. The TimeOfDay drift spike is confirmed as split geometry — PSI collapses from 5.125 to **0.0131** under balanced Day-1 vs Day-2 cycles — while V1/V3/V28/V25/V11 stay significant under both windows and V15/V5 surface in the balanced check.
- **Payments P&L at the default 0.50 threshold:** the leader is `xgboost_weighted__none` at **$47,344.01** net benefit vs a $68,051.39 do-nothing baseline. `xgboost__none` posts the highest net on the whole grid (**$47,439.06** at its own optimum, t = 0.25). The top three models (XGBoost, weighted XGBoost, Random Forest) sit within ~$174 of each other at their optima — *which one "wins" depends on the evaluation threshold* (see the discrepancy note in the P&L section).
- **Honest limits:** PCA-anonymized features block adverse-action explanations and velocity features; `Time` is elapsed seconds, not verified wall-clock; chargeback labels mature 30–90 days later in production. Details in [Data & caveats](#data--caveats).

## Data & caveats

| | |
| --- | --- |
| Source | [Credit Card Fraud Detection — MLG, Université Libre de Bruxelles](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| Raw rows | 284,807 (two days of European cardholder transactions, Sep 2013) |
| After cleaning | 283,726 — 1,081 exact duplicates dropped, 0 nulls |
| Fraud cases | 473 (**0.167%**) |
| Features | 28 PCA-anonymized columns (V1–V28) + `Amount`, engineered `TimeOfDay = Time % 86400` + cyclical sin/cos encodings (32 features) |

EDA findings baked into the pipeline: fraud rate peaks at hour 2 (1.45%) and hour 4 (1.04%) — roughly 6–9× the daily average — and fraudulent amounts skew large (median $22.00, q95 $365.00, max $25,691.16, vs legitimate median $9.82).

![EDA overview](artifacts/figures/eda_overview.png)

**Caveats we refuse to paper over:**

1. **`Time` is elapsed seconds, not verified wall-clock.** The dataset documents monotonic seconds since the first transaction, spanning ~48 h; we cannot verify it maps to real calendar hours. `TimeOfDay` is therefore a synthetic clock, and any "hourly risk window" language is illustrative, not operational.
2. **The TimeOfDay drift spike (PSI ≈ 5.12) is largely a split-geometry artifact.** The temporal split at 36 h compares a 0–36 h reference window against a ~12 h current window; `TimeOfDay = Time % 86400` wraps mid-window, so the PSI blow-up reflects window geometry more than genuine behavioral drift. The balanced Day-1 vs Day-2 check confirms this: PSI collapses from 5.125 to **0.0131** when both windows cover full 24 h cycles (see Drift monitoring).
3. **PCA anonymization blocks explainability and velocity features.** V1–V28 are principal components and the dataset has no card/merchant IDs — so adverse-action explanations ("why was this declined?") and velocity features (transactions per card per hour) are impossible here, even though both are first-order requirements in production fraud detection.
4. **Label lag.** Chargeback labels mature 30–90 days after a transaction in the real world; a production retraining/monitoring loop must wait for label maturity, which this dataset's static labels cannot simulate.

## Methodology — leakage-free by construction

- **5-fold `StratifiedKFold`** (random_state 42); every CV metric is out-of-fold.
- **Scaling inside folds only:** `StandardScaler` on `Time`, `Amount`, `TimeOfDay` is fitted per training fold.
- **Resampling inside folds only:** `imblearn.pipeline.Pipeline` guarantees `fit_resample` never sees validation rows. Strategy: `KMeansSMOTE` (20 clusters, `cluster_balance_threshold=0.005`) followed by `EditedNearestNeighbours` — "K-SMOTEENN".
- **14 configurations:** Logistic Regression, Decision Tree, Random Forest, XGBoost × {baseline, K-SMOTEENN}, plus class-weighted XGBoost and an amount-only LR sanity check. The CV stage takes ≈ 691 s (~11.5 min); the full experiment (temporal split, calibration, SHAP, drift) ≈ 1,363.5 s (~22.7 min).

## Cross-validated results — all 14 configurations

Sorted by PR-AUC. Metrics are out-of-fold aggregates; the "Optimal t" column is the threshold that minimizes the **legacy business-cost metric** (not the payments-P&L — see the scope note in the P&L section).

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | Brier | Optimal t | Runtime (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| xgboost__none | **0.8410** | **0.9807** | 0.8575 | 0.9395 | 0.7886 | 0.000401 | 0.2837 | 8.2 |
| xgboost_weighted__none | 0.8402 | 0.9787 | **0.8619** | 0.9106 | 0.8182 | 0.000418 | 0.6548 | 8.3 |
| random_forest__none | 0.8342 | 0.9509 | 0.8561 | **0.9486** | 0.7801 | 0.000419 | 0.2650 | 191.4 |
| xgboost_weighted__k_smoteenn | 0.8193 | 0.9484 | 0.8335 | 0.8710 | 0.7992 | 0.000494 | 0.0932 | 13.9 |
| random_forest__k_smoteenn | 0.8174 | 0.9375 | 0.8314 | 0.9318 | 0.7505 | 0.000452 | 0.2800 | 255.0 |
| xgboost__k_smoteenn | 0.8173 | 0.9619 | 0.8417 | 0.9198 | 0.7759 | 0.000455 | 0.2116 | 12.8 |
| logistic_regression__none | 0.7425 | 0.9734 | 0.7153 | 0.8627 | 0.6110 | 0.000704 | 0.0300 | 2.1 |
| logistic_regression_balanced__none | 0.7131 | 0.9784 | 0.1060 | 0.0563 | **0.9049** | 0.024252 | 0.999991 | 3.7 |
| decision_tree__k_smoteenn | 0.6238 | 0.8625 | 0.7867 | 0.8596 | 0.7252 | 0.000656 | 1.0000 | 117.0 |
| logistic_regression_balanced__k_smoteenn | 0.5985 | 0.9387 | 0.2710 | 0.1633 | 0.7949 | 0.005871 | 0.9937 | 5.1 |
| logistic_regression__k_smoteenn | 0.5956 | 0.9379 | 0.2688 | 0.1619 | 0.7907 | 0.005916 | 0.9938 | 4.4 |
| decision_tree__none | 0.5724 | 0.8803 | 0.7563 | 0.7516 | 0.7611 | 0.000818 | 1.0000 | 67.8 |
| amount_only_lr__none | 0.0020 | 0.5128 | 0.0000 | 0.0000 | 0.0000 | 0.001666 | 0.6292 | 0.9 |
| amount_only_lr__k_smoteenn | 0.0020 | 0.5128 | 0.0000 | 0.0000 | 0.0000 | 0.001666 | 0.6292 | 0.8 |

![Model comparison](artifacts/figures/model_comparison.png)

![Precision-Recall curves](artifacts/figures/pr_curves.png)

Reading notes:

- **ROC-AUC can flatter a useless classifier:** `logistic_regression_balanced__none` posts ROC-AUC 0.9784 with precision 0.0563 — it flags nearly everything. That is why PR-AUC (and the P&L section) are the metrics that matter under extreme imbalance; `xgboost__none` still leads on ROC-AUC (0.9807) anyway.
- **Resampling hurts almost everything:** K-SMOTEENN lowered out-of-fold PR-AUC on every ensemble and linear model and improved only Decision Tree (0.5724 → 0.6238) — see Finding 2 in the executive summary.
- **Amount-only LR is at chance** (PR-AUC 0.0020) — the sanity check that `Amount` alone carries no signal. Resampling is intentionally skipped for this baseline (covered by `tests/test_modeling.py::test_amount_only_lr_skips_resampling`), so its two rows are identical.

## Temporal holdout — does any of this survive a time shift?

Train on the first 36 h (191,528 rows), test on the remaining ~12 h (92,198 rows). Decision thresholds are selected by a 3-fold stratified inner CV **inside** the 0–36 h training window (out-of-fold payments P&L), the model is refit once on the full train side, and the chosen threshold is applied **unchanged** to the 36–48 h test window — so the test columns are honest out-of-sample numbers.

| Model | Tuned t | Train F1 | Test PR-AUC | Test ROC-AUC | Test Precision | Test Recall | Test F1 | Test net benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| amount_only_lr | 0.096184 | 0.0000 | 0.0017 | 0.4230 | 0.0000 | 0.0000 | 0.0000 | −$15.00 |
| decision_tree | 1.000000 | 0.7475 | 0.4057 | 0.8331 | 0.6080 | 0.6667 | 0.6360 | $9,762.20 |
| logistic_regression | 0.047384 | 0.7438 | 0.6951 | 0.9709 | 0.4715 | **0.7982** | 0.5928 | $11,707.70 |
| logistic_regression_balanced | 0.999958 | 0.7858 | 0.7621 | 0.9806 | 0.7658 | 0.7456 | 0.7556 | $12,614.35 |
| random_forest | 0.270000 | 0.8547 | 0.7925 | 0.9420 | 0.8750 | 0.7368 | 0.8000 | $12,451.09 |
| xgboost | 0.089659 | 0.8741 | 0.8003 | 0.9751 | 0.8056 | 0.7632 | 0.7838 | $12,711.58 |
| xgboost_weighted | 0.498011 | 0.8801 | **0.8012** | **0.9808** | **0.9149** | 0.7544 | **0.8269** | **$12,895.58** |

![Temporal vs CV](artifacts/figures/temporal_vs_cv.png)

Reading notes:

- **Inner-CV thresholds close the train/test gap.** The previous version tuned thresholds on the memorized training window (tree models hit train F1 = 1.0 and optimistic test numbers, e.g. `xgboost` 0.6785). With inner-CV selection the train F1 gap narrows and honest test PR-AUC improves: `xgboost` 0.6785 → **0.8003**.
- `xgboost_weighted` leads the test window on PR-AUC (**0.8012**), F1 (**0.8269**), precision (0.9149), and net benefit (**$12,895.58**); `logistic_regression` wins on test recall (0.7982). CV and temporal rankings disagree — exactly why both evaluations are reported.

## Payments P&L & threshold economics

Detection framed as money, not accuracy. Per-transaction economics: **$10** to review a flagged transaction, **$20** chargeback fee per missed fraud, **$5** per false decline. The do-nothing baseline (review nothing, absorb every fraud) is **$68,051.39**. Each model's score is swept over a per-model hybrid threshold grid — a 280-point shared backbone, a fine tail near 1.0 (`1.0 − logspace(−1, −7, 25)`), and alert-rate quantiles targeting 5–1000 alerts/day over the 2-day review period — giving **326 thresholds per model**, written at full float precision (no rounding).

| Model | Net benefit @ 0.50 | Optimal net benefit | Optimal t |
| --- | ---: | ---: | ---: |
| amount_only_lr (both) | −$15.00 | $0.00 | 0.6300 |
| decision_tree__none | $42,006.24 | $42,006.24 (plateau, see footnote) | 0.0001 |
| decision_tree__k_smoteenn | $39,207.75 | $39,207.75 (plateau, see footnote) | 0.0001 |
| logistic_regression__none | $32,164.89 | $44,934.66 | 0.0350 |
| logistic_regression__k_smoteenn | $14,210.82 | $30,583.58 | 0.9958 |
| logistic_regression_balanced__none | −$53,941.56 | $45,653.83 | 1.0000 |
| logistic_regression_balanced__k_smoteenn | $14,393.21 | $30,643.58 | 0.9958 |
| random_forest__none | $45,095.98 | $47,265.66 | 0.2650 |
| random_forest__k_smoteenn | $39,743.54 | $46,690.95 | 0.2800 |
| xgboost__none | $47,003.83 | **$47,439.06** | 0.2500 |
| xgboost__k_smoteenn | $43,043.92 | $45,854.61 | 0.2100 |
| xgboost_weighted__none | **$47,344.01** | $47,359.01 | 0.5150 |
| xgboost_weighted__k_smoteenn | $44,505.43 | $46,359.98 | 0.0950 |

![Payments P&L vs threshold](artifacts/figures/payments_pnl_curve.png)

> **Discrepancy flag.** At the default 0.50 threshold, `xgboost_weighted__none` leads net benefit (**$47,344.01**) — **not** Random Forest ($45,095.98). But `xgboost__none` posts the highest net on the whole grid (**$47,439.06** at its own optimum, t = 0.25), with weighted XGBoost ($47,359.01 at t = 0.515) and Random Forest ($47,265.66 at t = 0.265) close behind. The top three models sit within ~$174 of each other at their optima — any claim that one model "wins" Payments Net Benefit depends on the evaluation threshold.

> **Footnote — the decision-tree threshold plateau.** Decision-tree scores are coarse (near-binary leaf values), so their P&L is flat across essentially the entire grid: `decision_tree__none` shares one classification across 325 of its 326 thresholds (tp = 360, fp = 119, fn = 113, net = $42,006.24), and `decision_tree__k_smoteenn` across 325 (tp = 343, fp = 56, fn = 130, net = $39,207.75). The only change-point is t = 0.0 — flag everything (tp = 473, fp = 283,253, net = −$4,185,473.61). Read the plateau as "threshold tuning is meaningless for a coarsely-scored tree", not as robustness.

> **Scope note.** The money figures above come from `threshold_grids.csv` / the P&L curve only. They are deliberately *not* mixed with the legacy `total_cost` column in `model_comparison.csv` (an older business-cost metric, e.g. `xgboost__none` $14,824.01, RF $14,915.73 at their optima); that column answers a different question and should not be read as P&L.

## Drift monitoring

Two reference windows are monitored with PSI + Kolmogorov–Smirnov on `Amount`, `TimeOfDay`, and V1–V28: the temporal split (first 36 h vs 36 h → end, ~12 h) and **balanced Day-1 vs Day-2 cycles** (first 24 h, 144,236 rows vs second 24 h, 139,490 rows).

- **Temporal split (0–36 h → 36–48 h):** **15 stable / 9 moderate / 6 significant**. Significant: `TimeOfDay` (PSI 5.12 — a split-geometry artifact, see caveat 2), `V1` (1.09), `V3` (0.82), `V28` (0.58), `V11` (0.36), `V25` (0.26); the moderate band is led by `V15` (0.22) and `V12` (0.22).
- **Balanced Day-1 vs Day-2:** **15 stable / 7 moderate / 8 significant**. `TimeOfDay` collapses to **0.0131** (stable) and `Amount` to 0.0023 — confirming the temporal spike is window geometry, not behavioral drift. What remains is genuine feature shift: `V1` (1.57), `V3` (1.43), `V28` (1.05), `V25` (0.44), `V15` (0.40), `V5` (0.35), `V22` (0.34), `V11` (0.31). V1/V3/V28 are significant under both windows; V15 and V5 surface only in the balanced check.

![Drift PSI](artifacts/figures/drift_psi.png)

## Interactive explorer (marimo)

`notebooks/fraud_explorer.py` is a reactive marimo app with six tabs. It loads the committed artifacts only — no retraining, no raw CSV — so the threshold and review-budget sliders respond instantaneously:

1. **EDA & Data Limits**
2. **Models & Temporal Split**
3. **Economics & Review Budget**
4. **Calibration & Explainability**
5. **Drift & Monitoring**
6. **Governance & Real Data**

```bash
uv run marimo edit notebooks/fraud_explorer.py
```

<img src="artifacts/figures/fraud_explorer_demo.gif" alt="Interactive marimo explorer adjusting the Daily Review Budget slider and updating P&L curves and the confusion matrix" width="560" />

## SQL data layer

`sql/CreditCardTransactionArchitecture.sql` is a **conceptual** 11-table 3NF SQL Server design for the same domain (DDL never executed against a live server; it is a learning/portfolio artifact). Two deliberate security flags are documented in `sql/README.md`: the design includes a `CVV_Code` column and a plaintext `Card_Number VARCHAR(20)` — both would violate PCI DSS in any real system and exist here only to illustrate what *not* to store. Analytical queries are planned as `sql/02_analytical_queries.sql` (fraud-rate rollups, hourly risk windows, review-queue analytics) and are not yet committed.

## Repository layout

```
├── artifacts/                  # committed experiment outputs (JSON/CSV) + README figures
│   └── figures/                # six static charts embedded above
├── notebooks/
│   └── fraud_explorer.py       # interactive marimo explorer (6 tabs)
├── scripts/
│   ├── run_experiments.py      # full CV + temporal + drift sweep (~23 min; artifacts already committed)
│   └── generate_readme_plots.py # rebuild README figures from artifacts/
├── sql/                        # conceptual 3NF SQL Server DDL + ERD notes + security flags
├── src/credit_card_fraud_lab/
│   ├── data.py                 # load, dedupe, feature engineering
│   ├── modeling.py             # leakage-free CV pipelines, K-SMOTEENN, temporal split
│   ├── metrics.py              # PR/ROC curves, threshold grids, payments P&L
│   └── drift.py                # PSI / KS drift reports
└── tests/                      # pytest suite (data, modeling, metrics, drift, export)
```

## Quick start

```bash
git clone <repo-url> && cd credit-card-fraud-lab
uv sync
```

1. Download the [dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place `creditcard.csv` at `data/raw/creditcard.csv` (gitignored — never committed).
2. Run the tests: `uv run pytest` (92 tests, no dataset required).
3. Explore results without any data: `uv run marimo edit notebooks/fraud_explorer.py`, or just read `artifacts/`.
4. (Optional) Regenerate everything: `uv run python scripts/run_experiments.py` (~23 min), then `uv run python scripts/generate_readme_plots.py`.

## Environment

Python 3.15 · pandas 3.1 · numpy 2.5 · scikit-learn 1.10 · imbalanced-learn 0.14 · xgboost 3.4 · marimo 0.26 — pinned in `uv.lock`.

## Next steps

- **OOS threshold transfer:** `artifacts/oos_thresholds.csv` stores per-fold out-of-sample thresholds — e.g. `xgboost_weighted__none` ranges 0.558–0.794 across folds while Decision Tree folds all land at 1.0 — quantifying how much a tuned threshold moves between folds, the basis for choosing one deployable policy threshold (explorer Tab 3).
- **Commit `sql/02_analytical_queries.sql`** (planned, not yet in the repo): fraud-rate rollups, hourly risk windows, and review-queue analytics against the 3NF design.
- **Label-lag simulation:** model the 30–90 day chargeback maturity curve so retraining cadence and alert queues reflect real label availability.
- **Serving sketch:** batch scoring + alert queue with the P&L threshold as a configurable policy knob.