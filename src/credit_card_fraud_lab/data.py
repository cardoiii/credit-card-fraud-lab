"""Data loading, cleaning, and time-feature engineering helpers.

All helpers are pure functions returning new objects; nothing is mutated
in place (pandas 3 copy-on-write friendly).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_RAW_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "creditcard.csv"
SECONDS_PER_DAY = 86400


def load_data(path: Path | str = DEFAULT_RAW_PATH) -> pd.DataFrame:
    """Load the raw credit card fraud CSV from disk."""
    return pd.read_csv(path)


def schema_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a per-column report of dtype, null count, and unique count."""
    report = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "null_count": df.isna().sum(),
            "n_unique": df.nunique(dropna=True),
        }
    )
    report.insert(0, "column", df.columns)
    return report


def drop_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop duplicate rows. Returns (cleaned_df, n_removed)."""
    cleaned = df.drop_duplicates().copy()
    return cleaned, int(len(df) - len(cleaned))


def engineer_time(
    df: pd.DataFrame,
    add_cyclical: bool = False,
    drop_raw_time: bool = False,
) -> pd.DataFrame:
    """Add ``TimeOfDay = Time % 86400`` (and optional sin/cos encodings).

    Returns a clean copy; the input frame is never mutated.
    """
    out = df.copy()
    out["TimeOfDay"] = out["Time"] % SECONDS_PER_DAY
    if add_cyclical:
        angle = 2 * np.pi * out["TimeOfDay"] / SECONDS_PER_DAY
        out["TimeSin"] = np.sin(angle)
        out["TimeCos"] = np.cos(angle)
    if drop_raw_time:
        out = out.drop(columns=["Time"])
    return out


def split_features_target(
    df: pd.DataFrame, target_col: str = "Class"
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a frame into (features, target), preserving column order."""
    if target_col not in df.columns:
        raise KeyError(f"Target column {target_col!r} not found in DataFrame.")
    features = df.drop(columns=[target_col]).copy()
    target = df[target_col].copy()
    return features, target


def prepare(
    path: Path | str = DEFAULT_RAW_PATH,
    add_cyclical: bool = False,
    drop_raw_time: bool = False,
) -> pd.DataFrame:
    """Load the raw CSV, drop duplicates, and engineer time features."""
    df = load_data(path)
    df, _n_removed = drop_duplicates(df)
    return engineer_time(df, add_cyclical=add_cyclical, drop_raw_time=drop_raw_time)