# Credit Card Fraud Lab — Agent Instructions

## Environment & Commands
- Python package root: `src/credit_card_fraud_lab/` (editable install via `uv`).
- Package & tool runner: use `uv run ...` for Python, marimo, and pytest commands.
- Installed stack: Python 3.15, marimo 0.26+, pandas 3.1+, numpy 2.5+, scikit-learn 1.10+, imbalanced-learn 0.14+, xgboost 3.4+, matplotlib 3.11+, pytest 9.2+.
- Run `uv run pytest` after modifying anything under `src/` or `tests/`.
- Run `uv run marimo check notebooks/fraud_explorer.py` after editing the marimo notebook (if supported), or verify syntax with `uv run python -m py_compile notebooks/fraud_explorer.py`.

## Data Safety Rules
- Raw dataset path: `data/raw/creditcard.csv` (~150.8 MB, gitignored).
- Never read the entire CSV into context or print full dataframes. Inspect schema, dtypes, nulls, and `head(5)` only.
- Never commit raw data, processed datasets, `.venv/`, or large serialized model files.

## Architecture & Modeling Conventions
- Put reusable data loading, feature engineering, CV pipelines, and evaluation helpers in `src/credit_card_fraud_lab/`:
  - `data.py`: load CSV, check nulls, drop duplicate rows (expect 1,081 duplicates in MLG-ULB dataset), engineer `TimeOfDay = Time % 86400` (and optional cyclical sin/cos encodings if requested).
  - `modeling.py`: leakage-free `StratifiedKFold` pipelines scaling `Time` and `Amount` inside each fold, supporting imbalanced-learn resampling (`KMeansSMOTE` + `EditedNearestNeighbours` / K-SMOTEENN) and comparing Logistic Regression, Decision Tree, Random Forest, and XGBoost.
  - `metrics.py`: precision, recall, F1, ROC-AUC, PR-AUC (average precision), confusion matrix, PR curve points, and business-cost threshold analysis.
- Put interactive presentation UI in `notebooks/fraud_explorer.py` (pure-Python marimo notebook): keep heavy cross-validation training out of reactive UI callbacks; prefer loading precomputed JSON/CSV artifacts from `artifacts/` so threshold and cost sliders respond instantaneously.
- Optional SQL portfolio artifacts (11-table 3NF SQL Server DDL, ERD notes, analytical queries) belong in `sql/`.

## Editing Discipline
- Make small, single-purpose edits (one module or test file at a time).
- Do not modify `pyproject.toml` or `uv.lock` without explicit approval.
- Keep docstrings concise and flag any scikit-learn 1.10 / imbalanced-learn 0.14 API deprecation or incompatibility clearly.