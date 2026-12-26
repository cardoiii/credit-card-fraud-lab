"""Synthetic tests for the drift detection helpers (no raw dataset)."""

import numpy as np
import pandas as pd
import pytest

import credit_card_fraud_lab as lab
from credit_card_fraud_lab import drift
from credit_card_fraud_lab import (
    calculate_psi,
    compute_drift_report,
    ks_drift_test,
    psi_status,
)


def test_package_reexports_drift_helpers():
    assert lab.calculate_psi is drift.calculate_psi
    assert lab.psi_status is drift.psi_status
    assert lab.ks_drift_test is drift.ks_drift_test
    assert lab.compute_drift_report is drift.compute_drift_report


def test_identical_distributions_are_stable():
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, 5000)
    cur = rng.normal(0.0, 1.0, 5000)  # same distribution, different sample

    psi = calculate_psi(ref, cur)
    assert psi < 0.10
    assert psi_status(psi) == "stable"

    # Identical arrays -> exactly zero.
    assert calculate_psi(ref, ref) == pytest.approx(0.0, abs=1e-12)


def test_strong_shift_is_significant_with_small_ks_pvalue():
    rng = np.random.default_rng(7)
    ref = rng.normal(0.0, 1.0, 5000)
    cur = rng.normal(2.0, 1.0, 5000)  # 2-sigma mean shift

    psi = calculate_psi(ref, cur)
    assert psi >= 0.25
    assert psi_status(psi) == "significant"

    ks = ks_drift_test(ref, cur)
    assert 0.0 <= ks["ks_stat"] <= 1.0
    assert ks["p_value"] < 0.001


def test_constant_and_degenerate_inputs_return_safe_zero():
    rng = np.random.default_rng(0)

    # Constant reference with drifting current: no unique interior edges.
    psi = calculate_psi(np.ones(1000), rng.normal(0.0, 1.0, 1000))
    assert psi == 0.0
    assert np.isfinite(psi)

    # Both constant and identical.
    assert calculate_psi(np.ones(100), np.ones(100)) == 0.0

    # Sparse/tied values (few unique levels) collapse to < 2 interior edges.
    psi_sparse = calculate_psi(rng.integers(0, 3, 2000), rng.integers(0, 3, 2000))
    assert np.isfinite(psi_sparse)
    assert psi_sparse >= 0.0

    # Empty input is handled safely rather than raising ZeroDivisionError.
    assert calculate_psi(np.array([]), np.array([])) == 0.0


def test_out_of_range_current_values_are_counted_not_dropped():
    rng = np.random.default_rng(3)
    ref = rng.normal(0.0, 1.0, 3000)
    inside = rng.normal(0.0, 1.0, 3000)
    # 2500 in-range values plus 500 far beyond the reference support.
    outside = np.concatenate([inside[:2500], np.full(500, 10.0)])

    psi_outside = calculate_psi(ref, outside)
    assert np.isfinite(psi_outside)
    # If out-of-range values were dropped, the report would look in-range;
    # counting them must push PSI above the in-range case.
    assert psi_outside > calculate_psi(ref, inside)

    # A current sample entirely beyond the reference support is significant.
    assert psi_status(calculate_psi(ref, np.full(3000, 10.0))) == "significant"


@pytest.mark.parametrize(
    "psi_value, expected",
    [
        (0.0, "stable"),
        (0.099, "stable"),
        (0.10, "moderate"),
        (0.2499, "moderate"),
        (0.25, "significant"),
        (1.5, "significant"),
    ],
)
def test_psi_status_boundaries(psi_value, expected):
    assert psi_status(psi_value) == expected


def _report_frames(rng, n=2000):
    ref = pd.DataFrame({
        "stable_col": rng.normal(0.0, 1.0, n),
        "shifted_col": rng.normal(0.0, 1.0, n),
    })
    curr = pd.DataFrame({
        "stable_col": rng.normal(0.0, 1.0, n),
        "shifted_col": rng.normal(3.0, 1.0, n),
    })
    return ref, curr


def test_compute_drift_report_columns_and_sorting():
    rng = np.random.default_rng(11)
    ref, curr = _report_frames(rng)

    report = compute_drift_report(ref, curr, ["stable_col", "shifted_col"])

    assert list(report.columns) == ["column", "psi", "status", "ks_stat",
                                    "p_value", "ref_mean", "curr_mean",
                                    "mean_shift"]
    assert report["psi"].is_monotonic_decreasing
    assert report["column"].iloc[0] == "shifted_col"

    row = report[report["column"] == "shifted_col"].iloc[0]
    assert row["status"] == "significant"
    assert row["mean_shift"] == pytest.approx(row["curr_mean"] - row["ref_mean"])
    assert row["p_value"] < 0.001


def test_compute_drift_report_handles_constant_column():
    rng = np.random.default_rng(13)
    ref, curr = _report_frames(rng)
    ref["flat_col"] = 1.0
    curr["flat_col"] = 1.0

    report = compute_drift_report(ref, curr, ["flat_col", "shifted_col"])
    flat_row = report[report["column"] == "flat_col"].iloc[0]
    assert flat_row["psi"] == 0.0
    assert flat_row["status"] == "stable"
    assert np.isfinite(report[["psi", "ks_stat", "p_value"]]).all().all()


def test_compute_drift_report_missing_column_raises():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="missing"):
        compute_drift_report(df, df, ["a", "b"])


def test_compute_drift_report_missing_from_current_only_raises():
    ref = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    curr = pd.DataFrame({"b": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="missing"):
        compute_drift_report(ref, curr, ["a"])


def test_compute_drift_report_empty_frame_raises():
    empty = pd.DataFrame({"a": pd.Series(dtype=float)})
    full = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="empty"):
        compute_drift_report(empty, full, ["a"])
    with pytest.raises(ValueError, match="empty"):
        compute_drift_report(full, empty, ["a"])