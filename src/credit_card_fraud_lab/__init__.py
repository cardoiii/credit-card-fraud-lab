"""Credit card fraud lab: data loading, modeling, and evaluation helpers."""

from credit_card_fraud_lab.data import (
    DEFAULT_RAW_PATH,
    drop_duplicates,
    engineer_time,
    load_data,
    prepare,
    schema_report,
    split_features_target,
)
from credit_card_fraud_lab.drift import (
    calculate_psi,
    compute_drift_report,
    ks_drift_test,
    psi_status,
)
from credit_card_fraud_lab.metrics import (
    business_cost_curve,
    calibration_summary,
    evaluate_at_threshold,
    evaluate_oof_threshold_transfer,
    payments_cost_curve,
    pr_curve_points,
    recall_at_review_budget,
    threshold_grid,
)
from credit_card_fraud_lab.modeling import (
    DEFAULT_SCALE_CANDIDATES,
    build_model_registry,
    build_pipeline,
    compare_models,
    make_preprocessor,
    run_cv_experiment,
)

__all__ = [
    "DEFAULT_RAW_PATH",
    "DEFAULT_SCALE_CANDIDATES",
    "build_model_registry",
    "build_pipeline",
    "business_cost_curve",
    "calculate_psi",
    "calibration_summary",
    "compare_models",
    "compute_drift_report",
    "drop_duplicates",
    "engineer_time",
    "evaluate_at_threshold",
    "evaluate_oof_threshold_transfer",
    "ks_drift_test",
    "load_data",
    "make_preprocessor",
    "payments_cost_curve",
    "prepare",
    "pr_curve_points",
    "psi_status",
    "recall_at_review_budget",
    "run_cv_experiment",
    "schema_report",
    "split_features_target",
    "threshold_grid",
    "main",
]


def main() -> None:
    print("Hello from credit-card-fraud-lab!")