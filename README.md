# Credit Card Fraud Detection Lab

End-to-end fraud-detection lab on the [Kaggle MLG-ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 European cardholder transactions, **473 fraud (0.167%)**. The point of this repo is not a leaderboard score: it is a rigorous, artifact-backed treatment of extreme class imbalance — leakage-free evaluation, a temporal holdout, payments-P&L threshold economics, drift monitoring, and an interactive marimo explorer that runs without the raw data.

Every number below is pulled from committed artifacts in `artifacts/`; viewing the results never requires the dataset.

## Executive summary

- **Best out-of-fold PR-AUC: 0.8399** (`xgboost_weighted__none`), with `random_forest__none` close behind (0.8342). Under 0.17% fraud, ranking quality (PR-AUC) and money (P&L) are the metrics that matter — not accuracy.
- **Payments P&L at the default 0.50 threshold:** the leader is `xgboost_weighted__none` at **$47,001.94** net benefit vs a $68,051.39 do-nothing baseline. `random_forest__none` posts the highest net on the whole grid (**$47,265.66** at its own optimum, t = 0.265). The two are effectively tied at the top — and *which one "wins" depends on whether you compare at the default threshold or at each model's own optimum* (see the discrepancy note in the P&L section).
- **Temporal holdout (train ≤ 36 h, test > 36 h):** `logistic_regression_balanced` posts the best test net benefit ($12,404.03) and `random_forest` the best test PR-AUC (0.7925). All tree models memorize the training window (train F1 = 1.0), so their tuned thresholds do not transfer cleanly.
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
2. **The TimeOfDay drift spike (PSI ≈ 5.12) is largely a split-geometry artifact.** The temporal split at 36 h compares a 0–36 h reference window against a ~12 h current window; `TimeOfDay = Time % 86400` wraps mid-window, so the PSI blow-up reflects window geometry more than genuine behavioral drift.
3. **PCA anonymization blocks explainability and velocity features.** V1–V28 are principal components and the dataset has no card/merchant IDs — so adverse-action explanations ("why was this declined?") and velocity features (transactions per card per hour) are impossible here, even though both are first-order requirements in production fraud detection.
4. **Label lag.** Chargeback labels mature 30–90 days after a transaction in the real world; a production retraining/monitoring loop must wait for label maturity, which this dataset's static labels cannot simulate.

## Methodology — leakage-free by construction

- **5-fold `StratifiedKFold`** (random_state 42); every CV metric is out-of-fold.
- **Scaling inside folds only:** `StandardScaler` on `Time`, `Amount`, `TimeOfDay` is fitted per training fold.
- **Resampling inside folds only:** `imblearn.pipeline.Pipeline` guarantees `fit_resample` never sees validation rows. Strategy: `KMeansSMOTE` (20 clusters, `cluster_balance_threshold=0.005`) followed by `EditedNearestNeighbours` — "K-SMOTEENN".
- **14 configurations:** Logistic Regression, Decision Tree, Random Forest, XGBoost × {baseline, K-SMOTEENN}, plus class-weighted XGBoost and an amount-only LR sanity check. The CV stage takes ≈ 684 s (~11.4 min); the full experiment (temporal split, calibration, SHAP, drift) ≈ 1,257 s (~21 min).

## Cross-validated results — all 14 configurations

Sorted by PR-AUC. Metrics are out-of-fold aggregates; the optimal threshold minimizes the payments-P&L cost on the threshold grid.

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | Brier | Optimal t | Runtime (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| xgboost_weighted__none | **0.8399** | 0.9760 | **0.8591** | 0.9121 | 0.8118 | 0.000409 | 0.2483 | 8.0 |
| random_forest__none | 0.8342 | 0.9509 | 0.8561 | **0.9486** | 0.7801 | 0.000419 | 0.2650 | 190.9 |
| xgboost__k_smoteenn | 0.8188 | 0.9586 | 0.8365 | 0.8961 | 0.7844 | 0.000473 | 0.0299 | 12.7 |
| random_forest__k_smoteenn | 0.8174 | 0.9375 | 0.8314 | 0.9318 | 0.7505 | 0.000452 | 0.2800 | 250.1 |
| xgboost_weighted__k_smoteenn | 0.8062 | 0.9425 | 0.8155 | 0.8542 | 0.7801 | 0.000554 | 0.0593 | 12.8 |
| xgboost__none | 0.7598 | 0.9453 | 0.8104 | 0.8750 | 0.7548 | 0.000561 | 0.2682 | 8.0 |
| logistic_regression__none | 0.7425 | 0.9734 | 0.7153 | 0.8627 | 0.6110 | 0.000704 | 0.0300 | 2.1 |
| logistic_regression_balanced__none | 0.7131 | **0.9784** | 0.1060 | 0.0563 | **0.9049** | 0.024252 | 1.0000 | 3.7 |
| decision_tree__k_smoteenn | 0.6238 | 0.8625 | 0.7867 | 0.8596 | 0.7252 | 0.000656 | 1.0000 | 117.6 |
| logistic_regression_balanced__k_smoteenn | 0.5985 | 0.9387 | 0.2710 | 0.1633 | 0.7949 | 0.005871 | 0.9937 | 5.0 |
| logistic_regression__k_smoteenn | 0.5956 | 0.9379 | 0.2688 | 0.1619 | 0.7907 | 0.005916 | 0.9938 | 4.4 |
| decision_tree__none | 0.5724 | 0.8803 | 0.7563 | 0.7516 | 0.7611 | 0.000818 | 1.0000 | 66.9 |
| amount_only_lr__none | 0.0020 | 0.5128 | 0.0000 | 0.0000 | 0.0000 | 0.001666 | 0.6292 | 0.9 |
| amount_only_lr__k_smoteenn | 0.0020 | 0.5128 | 0.0000 | 0.0000 | 0.0000 | 0.001666 | 0.6292 | 0.9 |

![Model comparison](artifacts/figures/model_comparison.png)

![Precision-Recall curves](artifacts/figures/pr_curves.png)

Reading notes:

- The **highest ROC-AUC is `logistic_regression_balanced__none` (0.9784)** — but with precision 0.0563. ROC-AUC flatters models under extreme imbalance; PR-AUC and the P&L section do not.
- **Resampling helps some models, hurts others:** K-SMOTEENN lifts XGBoost (PR-AUC 0.7598 → 0.8188) but *lowers* Logistic Regression (0.7425 → 0.5956).
- **Amount-only LR is at chance** (PR-AUC 0.0020) — the sanity check that `Amount` alone carries no signal. Resampling is intentionally skipped for this baseline (covered by `tests/test_modeling.py::test_amount_only_lr_skips_resampling`), so its two rows are identical.

## Temporal holdout — does any of this survive a time shift?

Train on the first 36 h (191,528 rows), test on the remaining ~12 h (92,198 rows). Thresholds are tuned on the training window only, then applied to the test window.

| Model | Tuned t | Train F1 | Test PR-AUC | Test ROC-AUC | Test Precision | Test Recall | Test F1 | Test net benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| amount_only_lr | 0.0787 | 0.0000 | 0.0017 | 0.4230 | 0.0000 | 0.0000 | 0.0000 | −$15.00 |
| decision_tree | 1.0000 | 1.0000 | 0.4057 | 0.8331 | 0.6080 | 0.6667 | 0.6360 | $9,762.20 |
| logistic_regression | 0.0264 | 0.7143 | 0.6951 | 0.9709 | 0.3419 | 0.8158 | 0.4819 | $10,657.65 |
| logistic_regression_balanced | 1.0000 | 0.8040 | 0.7621 | **0.9806** | **0.8989** | 0.7018 | 0.7882 | **$12,404.03** |
| random_forest | 0.5700 | 1.0000 | **0.7925** | 0.9420 | 0.9863 | 0.6316 | 0.7701 | $9,625.09 |
| xgboost | 0.9265 | 1.0000 | 0.6785 | 0.9009 | 0.8750 | 0.6754 | 0.7624 | $10,212.97 |
| xgboost_weighted | 1.0000 | 1.0000 | 0.7864 | 0.9733 | 0.9863 | 0.6316 | 0.7701 | $11,195.25 |

![Temporal vs CV](artifacts/figures/temporal_vs_cv.png)

Reading notes:

- **Tree models memorize the training window** (train F1 = 1.0 for DT, RF, XGBoost, XGBoost-weighted), so their tuned thresholds are unreliable out-of-sample. The honest fix is inner-CV threshold selection inside the temporal split — a listed next step, not something this run claims to have solved.
- `logistic_regression_balanced` wins on test net benefit ($12,404.03); `random_forest` wins on test PR-AUC (0.7925). CV and temporal rankings disagree — exactly why both evaluations are reported.

## Payments P&L & threshold economics

Detection framed as money, not accuracy. Per-transaction economics: **$10** to review a flagged transaction, **$20** chargeback fee per missed fraud, **$5** per false decline. The do-nothing baseline (review nothing, absorb every fraud) is **$68,051.39**. Each model's score is swept over a 280-point threshold grid (geomspace 1e-4 → 0.05, plus linspace 0 → 1).

| Model | Net benefit @ 0.50 | Optimal net benefit | Optimal t |
| --- | ---: | ---: | ---: |
| amount_only_lr (both) | −$15.00 | $0.00 | 0.6300 |
| decision_tree__none | $42,006.24 | $42,006.24 (plateau, see footnote) | ≥ 0.0001 |
| decision_tree__k_smoteenn | $39,207.75 | $39,207.75 | 0.0001 |
| logistic_regression__none | $32,164.89 | $44,934.66 | 0.0350 |
| logistic_regression__k_smoteenn | $14,210.82 | $30,478.58 | 0.9950 |
| logistic_regression_balanced__none | −$53,941.56 | $44,049.15 | 0.9950 |
| logistic_regression_balanced__k_smoteenn | $14,393.21 | $30,448.58 | 0.9950 |
| random_forest__none | $45,095.98 | **$47,265.66** | 0.2650 |
| random_forest__k_smoteenn | $39,743.54 | $46,690.95 | 0.2800 |
| xgboost__none | $41,536.22 | $41,725.87 | 0.2400 |
| xgboost__k_smoteenn | $43,590.47 | $46,493.37 | 0.0300 |
| xgboost_weighted__none | **$47,001.94** | $47,121.38 | 0.2450 |
| xgboost_weighted__k_smoteenn | $42,200.31 | $44,026.31 | 0.0550 |

![Payments P&L vs threshold](artifacts/figures/payments_pnl_curve.png)

> **Discrepancy flag.** At the default 0.50 threshold, `xgboost_weighted__none` leads net benefit ($47,001.94) — **not** Random Forest ($45,095.98). RF only takes the lead at its own cost-optimal threshold ($47,265.66 at t = 0.265, vs $47,121.38 for xgboost_weighted at t = 0.245). Any claim that "RF leads the default Payments Net Benefit" is contradicted by the artifacts; the honest framing is that the top two models are within ~$265 of each other and the winner depends on the evaluation threshold.

> **Footnote — the decision-tree threshold plateau.** Decision-tree scores are coarse (near-binary leaf values), so its P&L is flat across essentially the entire grid: every threshold in [0.0001, 1.0] yields the identical classification (tp = 360, fp = 119, net = $42,006.24). The only change-points are t = 0.0 — flag everything (tp = 473, fp = 283,253, net = −$4,185,473.61) — and t = 0.0001. Read the plateau as "threshold tuning is meaningless for a coarsely-scored tree", not as robustness.

> **Scope note.** The money figures above come from `threshold_grids.csv` / the P&L curve only. They are deliberately *not* mixed with the legacy `total_cost` column in `model_comparison.csv` (an older business-cost metric, e.g. RF $14,915.73 at its optimum); that column answers a different question and should not be read as P&L.

## Drift monitoring

Reference window = first 36 h, current window = 36 h → end (~12 h). PSI + Kolmogorov–Smirnov on `Amount`, `TimeOfDay`, and V1–V28: **15 stable / 9 moderate / 6 significant**. The significant features are `TimeOfDay` (PSI 5.12 — a split-geometry artifact, see caveat 2), `V1` (1.09), `V3` (0.82), `V28` (0.58), `V11` (0.36), `V25` (0.26); the moderate band is led by `V15` (0.22) and `V12` (0.22).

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

<!-- Placeholder: record a short GIF of the tab 3 review-budget slider and embed it here. -->

## SQL data layer

`sql/CreditCardTransactionArchitecture.sql` is a **conceptual** 11-table 3NF SQL Server design for the same domain (DDL never executed against a live server; it is a learning/portfolio artifact). Two deliberate security flags are documented in `sql/README.md`: the design includes a `CVV_Code` column and a plaintext `Card_Number VARCHAR(20)` — both would violate PCI DSS in any real system and exist here only to illustrate what *not* to store. Analytical queries are planned as `sql/02_analytical_queries.sql` (fraud-rate rollups, hourly risk windows, review-queue analytics) and are not yet committed.

## Repository layout

```
├── artifacts/                  # committed experiment outputs (JSON/CSV) + README figures
│   └── figures/                # six static charts embedded above
├── notebooks/
│   └── fraud_explorer.py       # interactive marimo explorer (6 tabs)
├── scripts/
│   ├── run_experiments.py      # full CV + temporal + drift sweep (~21 min; artifacts already committed)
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
2. Run the tests: `uv run pytest` (89 tests, no dataset required).
3. Explore results without any data: `uv run marimo edit notebooks/fraud_explorer.py`, or just read `artifacts/`.
4. (Optional) Regenerate everything: `uv run python scripts/run_experiments.py` (~21 min), then `uv run python scripts/generate_readme_plots.py`.

## Environment

Python 3.15 · pandas 3.1 · numpy 2.5 · scikit-learn 1.10 · imbalanced-learn 0.14 · xgboost 3.4 · marimo 0.26 — pinned in `uv.lock`.

## Next steps

- **Inner-CV temporal thresholds:** select decision thresholds with nested CV inside the temporal split instead of tuning on the (memorized) training window, so the temporal numbers stop depending on overfit thresholds.
- **Commit `sql/02_analytical_queries.sql`** (planned, not yet in the repo): fraud-rate rollups, hourly risk windows, and review-queue analytics against the 3NF design.
- **Label-lag simulation:** model the 30–90 day chargeback maturity curve so retraining cadence and alert queues reflect real label availability.
- **Serving sketch:** batch scoring + alert queue with the P&L threshold as a configurable policy knob.