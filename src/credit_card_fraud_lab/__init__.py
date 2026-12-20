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

__all__ = [
    "DEFAULT_RAW_PATH",
    "drop_duplicates",
    "engineer_time",
    "load_data",
    "prepare",
    "schema_report",
    "split_features_target",
    "main",
]


def main() -> None:
    print("Hello from credit-card-fraud-lab!")