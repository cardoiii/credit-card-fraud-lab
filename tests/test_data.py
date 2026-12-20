"""Tests for credit_card_fraud_lab.data using small synthetic frames only.

Never reads data/raw/creditcard.csv; the real-CSV checks are manual.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_card_fraud_lab.data import (
    SECONDS_PER_DAY,
    drop_duplicates,
    engineer_time,
    load_data,
    prepare,
    schema_report,
    split_features_target,
)


def make_frame() -> pd.DataFrame:
    """Tiny synthetic frame: 2 duplicate rows, one null, times spanning a day."""
    return pd.DataFrame(
        {
            "Time": [0.0, 3600.0, 86400.0, 90000.0, 3600.0, 0.0, np.nan],
            "V1": [1.0, -2.0, 3.0, 4.0, -2.0, 1.0, np.nan],
            "Class": [0, 0, 1, 0, 0, 0, 1],
        }
    )


class TestLoadData:
    def test_loads_csv_from_disk(self, tmp_path):
        frame = make_frame()
        csv_path = tmp_path / "mini.csv"
        frame.to_csv(csv_path, index=False)
        loaded = load_data(csv_path)
        pd.testing.assert_frame_equal(loaded, frame)


class TestSchemaReport:
    def test_detects_nulls_and_dtypes(self):
        report = schema_report(make_frame())
        assert list(report["column"]) == ["Time", "V1", "Class"]
        assert report.loc[report["column"] == "Time", "null_count"].item() == 1
        assert report.loc[report["column"] == "V1", "null_count"].item() == 1
        assert report.loc[report["column"] == "Class", "null_count"].item() == 0
        assert report.loc[report["column"] == "Class", "dtype"].item() == "int64"

    def test_unique_counts(self):
        report = schema_report(make_frame())
        assert report.loc[report["column"] == "Class", "n_unique"].item() == 2


class TestDropDuplicates:
    def test_returns_cleaned_frame_and_removed_count(self):
        cleaned, n_removed = drop_duplicates(make_frame())
        assert n_removed == 2
        assert len(cleaned) == 5

    def test_no_duplicates_returns_zero(self):
        frame = pd.DataFrame({"a": [1, 2, 3]})
        cleaned, n_removed = drop_duplicates(frame)
        assert n_removed == 0
        assert len(cleaned) == 3

    def test_input_not_mutated(self):
        frame = make_frame()
        drop_duplicates(frame)
        assert len(frame) == 7


class TestEngineerTime:
    def test_time_of_day_wraparound(self):
        out = engineer_time(pd.DataFrame({"Time": [0.0, 86399.0, 86400.0, 90000.0, 2 * 86400 + 5.0]}))
        assert list(out["TimeOfDay"]) == [0.0, 86399.0, 0.0, 3600.0, 5.0]

    def test_no_cyclical_columns_by_default(self):
        out = engineer_time(pd.DataFrame({"Time": [100.0]}))
        assert list(out.columns) == ["Time", "TimeOfDay"]

    def test_cyclical_range_and_values(self):
        out = engineer_time(
            pd.DataFrame({"Time": [0.0, SECONDS_PER_DAY / 4, SECONDS_PER_DAY / 2]}),
            add_cyclical=True,
        )
        assert out["TimeSin"].between(-1.0, 1.0).all()
        assert out["TimeCos"].between(-1.0, 1.0).all()
        # Quarter-day: sin = 1, cos ~ 0; half-day: sin ~ 0, cos = -1.
        assert out["TimeSin"].iloc[0] == pytest.approx(0.0)
        assert out["TimeCos"].iloc[0] == pytest.approx(1.0)
        assert out["TimeSin"].iloc[1] == pytest.approx(1.0)
        assert out["TimeCos"].iloc[1] == pytest.approx(0.0, abs=1e-12)
        assert out["TimeSin"].iloc[2] == pytest.approx(0.0, abs=1e-12)
        assert out["TimeCos"].iloc[2] == pytest.approx(-1.0)

    def test_returns_copy_without_mutating_input(self):
        frame = pd.DataFrame({"Time": [5.0]})
        out = engineer_time(frame)
        assert "TimeOfDay" in out.columns
        assert "TimeOfDay" not in frame.columns

    def test_drop_raw_time(self):
        out = engineer_time(pd.DataFrame({"Time": [5.0], "V1": [1.0]}), drop_raw_time=True)
        assert "Time" not in out.columns
        assert "TimeOfDay" in out.columns

    def test_raw_time_kept_by_default(self):
        out = engineer_time(pd.DataFrame({"Time": [5.0], "V1": [1.0]}))
        assert "Time" in out.columns


class TestSplitFeaturesTarget:
    def test_splits_features_and_target(self):
        frame = make_frame()
        features, target = split_features_target(frame)
        assert list(features.columns) == ["Time", "V1"]
        pd.testing.assert_series_equal(target, frame["Class"])

    def test_custom_target_column(self):
        frame = pd.DataFrame({"a": [1, 2], "y": [0, 1]})
        features, target = split_features_target(frame, target_col="y")
        assert list(features.columns) == ["a"]
        assert target.tolist() == [0, 1]

    def test_missing_target_raises(self):
        with pytest.raises(KeyError, match="nope"):
            split_features_target(make_frame(), target_col="nope")


class TestPrepare:
    def test_end_to_end_on_synthetic_csv(self, tmp_path):
        csv_path = tmp_path / "mini.csv"
        make_frame().to_csv(csv_path, index=False)
        out = prepare(csv_path)
        # 2 duplicate rows removed (7 -> 5).
        assert len(out) == 5
        assert "TimeOfDay" in out.columns
        assert out["TimeOfDay"].iloc[0] == 0.0