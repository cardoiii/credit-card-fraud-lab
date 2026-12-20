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
from credit_card_fraud_lab.metrics import (
    business_cost_curve,
    evaluate_at_threshold,
    pr_curve_points,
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
    "compare_models",
    "drop_duplicates",
    "engineer_time",
    "evaluate_at_threshold",
    "load_data",
    "make_preprocessor",
    "prepare",
    "pr_curve_points",
    "run_cv_experiment",
    "schema_report",
    "split_features_target",
    "threshold_grid",
    "main",
]


def main() -> None:
    print("Hello from credit-card-fraud-lab!")