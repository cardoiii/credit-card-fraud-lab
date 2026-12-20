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

__all__ = [
    "DEFAULT_RAW_PATH",
    "business_cost_curve",
    "drop_duplicates",
    "engineer_time",
    "evaluate_at_threshold",
    "load_data",
    "prepare",
    "pr_curve_points",
    "schema_report",
    "split_features_target",
    "threshold_grid",
    "main",
]


def main() -> None:
    print("Hello from credit-card-fraud-lab!")