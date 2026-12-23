# Credit Card Fraud Detection Lab

End-to-end fraud-detection project on the [Kaggle MLG-ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 transactions, only **0.17% fraud** — built around the two things that actually matter in extreme class imbalance: **leakage-free evaluation** and **business-cost threshold analysis**.

Everything you see below is reproducible from committed artifacts: the raw data is never required to view the results, and every number in this README is pulled directly from `artifacts/`.

## Results at a glance

- **Best model:** Random Forest (no resampling) — OOF **PR-AUC 0.8342**, ROC-AUC 0.9509, F1 0.8561
- **At its cost-optimal threshold (0.265):** catches **78.0%** of fraud with **94.9% precision** → **$14,916** business cost vs **$57,997** if you miss everything
- **Teaching moment:** Logistic Regression has the *highest* ROC-AUC (0.9734) but only 0.7425 PR-AUC — ROC-AUC flatters models under extreme imbalance; PR-AUC and cost analysis don't
- **Resampling helps some models, hurts others:** K-SMOTEENN lifts XGBoost (0.7598 → 0.8188) but *lowers* Logistic Regression (0.7425 → 0.5956)

![Model comparison](artifacts/figures/model_comparison.png)

![Precision-Recall curves](artifacts/figures/pr_curves.png)

## Dataset

| | |
| --- | --- |
| Source | [Credit Card Fraud Detection — MLG, Université Libre de Bruxelles](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| Raw rows | 284,807 (2-year European cardholder transactions, Sep 2013) |
| After cleaning | 283,726 — 1,081 exact duplicates dropped, 0 nulls |
| Fraud cases | 473 (**0.167%**) |
| Features | 28 PCA-anonymized columns (V1–V28) + `Amount`, engineered `TimeOfDay = Time % 86400` with sin/cos cyclical encodings (32 features total) |

EDA findings baked into the pipeline: fraud rate peaks at **hour 2 (1.45%)** and **hour 4 (1.04%)** — roughly 6–9× the daily average — and fraudulent transactions skew toward larger amounts.

![EDA overview](artifacts/figures/eda_overview.png)

## Methodology — leakage-free by construction

- **5-fold `StratifiedKFold`** (random_state 42); every metric is out-of-fold.
- **Scaling inside folds only:** a scikit-learn `Pipeline` fits `StandardScaler` on `Time`, `Amount`, `TimeOfDay` per training fold.
- **Resampling inside folds only:** `imblearn.pipeline.Pipeline` guarantees `fit_resample` never sees validation rows. Strategy: `KMeansSMOTE` (20 clusters, `cluster_balance_threshold=0.005`) followed by `EditedNearestNeighbours` — "K-SMOTEENN".
- **Models:** Logistic Regression, Decision Tree, Random Forest, XGBoost × {baseline, K-SMOTEENN} = 8 configurations, ~34 minutes total runtime.

| Model | Resampling | PR-AUC | ROC-AUC | F1 | Recall | Precision | Optimal t | Cost ($) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | none | **0.8342** | 0.9509 | **0.8561** | 0.7801 | **0.9486** | 0.2650 | **14,916** |
| XGBoost | K-SMOTEENN | 0.8188 | **0.9586** | 0.8365 | **0.7844** | 0.8961 | 0.0299 | 15,490 |
| Random Forest | K-SMOTEENN | 0.8174 | 0.9375 | 0.8314 | 0.7505 | 0.9318 | 0.2800 | 15,440 |
| XGBoost | none | 0.7598 | 0.9453 | 0.8104 | 0.7548 | 0.8750 | 0.2682 | 20,163 |
| Logistic Regression | none | 0.7425 | 0.9734 | 0.7153 | 0.6110 | 0.8627 | 0.0300 | 16,575 |
| Decision Tree | K-SMOTEENN | 0.6238 | 0.8625 | 0.7867 | 0.7252 | 0.8596 | 1.0000 | 22,534 |
| Logistic Regression | K-SMOTEENN | 0.5956 | 0.9379 | 0.2688 | 0.7907 | 0.1619 | 0.9938 | 29,809 |
| Decision Tree | none | 0.5724 | 0.8803 | 0.7563 | 0.7611 | 0.7516 | 1.0000 | 19,590 |

*PR-AUC / ROC-AUC / F1 / recall / precision are out-of-fold aggregates; optimal threshold minimizes business cost; sorted by PR-AUC.*

## Business cost: where the threshold slider earns its keep

Framing detection as money, not accuracy: **cost = dollars in missed fraud + $10 per false alert**. Sweeping the decision threshold over 280 points for the best model:

| Policy | Threshold | Cost |
| --- | ---: | ---: |
| Cost-optimal | 0.265 | **$14,916** |
| Default 0.50 | 0.500 | $17,085 |
| Miss everything | 1.000 | $57,997 |

Lowering the threshold from 0.50 to 0.265 buys ~$2.2K in savings — the kind of number a fraud-ops team can act on.

![Business cost vs threshold](artifacts/figures/cost_curve_rf.png)

## Interactive explorer (marimo)

`notebooks/fraud_explorer.py` is a reactive marimo app that loads the committed artifacts (no retraining, no raw CSV), so the threshold and cost sliders respond instantly:

```bash
uv run marimo edit notebooks/fraud_explorer.py
```

## SQL data layer

`sql/` holds a conceptual 3NF SQL Server design for the same domain: 11-table DDL, ERD notes, and analytical queries (fraud-rate rollups, hourly risk windows). It is a learning/portfolio artifact, not a production design.

## Repository layout

```
├── artifacts/            # committed experiment outputs (JSON/CSV) + README figures
│   └── figures/          # static charts embedded above
├── notebooks/
│   └── fraud_explorer.py # interactive marimo explorer
├── scripts/
│   ├── run_experiments.py    # full CV experiment sweep (~34 min; artifacts already committed)
│   └── generate_readme_plots.py  # rebuild README figures from artifacts/
├── sql/                  # 3NF SQL Server DDL + ERD notes + analytical queries
├── src/credit_card_fraud_lab/
│   ├── data.py           # load, dedupe, feature engineering
│   ├── modeling.py       # leakage-free CV pipelines, K-SMOTEENN, 4 model families
│   └── metrics.py        # PR/ROC curves, cost analysis, threshold grids
└── tests/                # pytest suite (data, modeling, metrics, export)
```

## Quick start

```bash
git clone <repo-url> && cd credit-card-fraud-lab
uv sync
```

1. Download the [dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place `creditcard.csv` at `data/raw/creditcard.csv` (gitignored — never committed).
2. Run the tests: `uv run pytest` (41 tests, no dataset required).
3. Explore results without any data: `uv run marimo edit notebooks/fraud_explorer.py` or just read `artifacts/`.
4. (Optional) Regenerate everything: `uv run python scripts/run_experiments.py` (~34 min), then `uv run python scripts/generate_readme_plots.py`.

## Environment

Python 3.15 · pandas 3.1 · numpy 2.5 · scikit-learn 1.10 · imbalanced-learn 0.14 · xgboost 3.4 · marimo 0.26 — pinned in `uv.lock`.

## Next steps

- Probability calibration (isotonic/Platt) so thresholds map to real expected costs
- SHAP feature attribution for the fraud-ops review workflow
- Unsupervised anomaly detection (Isolation Forest, autoencoder) as a complement to supervised models
- Drift monitoring and a lightweight serving sketch (batch scoring + alert queue)