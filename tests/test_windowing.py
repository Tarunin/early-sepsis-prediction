"""Unit tests for sepsis_features.windowing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sepsis_features.cohort import load_cohort
from sepsis_features.config import load_config
from sepsis_features.windowing import (
    BIN_COL,
    DEFAULT_BIN_MINUTES,
    MINUTES_COL,
    STAY_ID_COL,
    WINDOW_END_COL,
    WINDOW_START_COL,
    assign_time_bins,
    compute_true_length,
    filter_to_window,
)

FIXTURE_CONFIG = Path(__file__).parent.parent / "config.yaml"


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def cohort() -> pd.DataFrame:
    cfg = load_config(FIXTURE_CONFIG)
    return load_cohort(cfg.paths.cohort_csv)


@pytest.fixture
def tiny_cohort() -> pd.DataFrame:
    """Three stays with 3h / 5h / 21h windows — exercises min, mid, max bins."""
    start = pd.Timestamp("2180-01-01 00:00:00")
    return pd.DataFrame(
        {
            STAY_ID_COL: [100, 200, 300],
            WINDOW_START_COL: [start, start, start],
            WINDOW_END_COL: [
                start + pd.Timedelta(hours=3),
                start + pd.Timedelta(hours=5),
                start + pd.Timedelta(hours=21),
            ],
        }
    )


# --------------------------------------------------------------------------- #
# compute_true_length
# --------------------------------------------------------------------------- #


def test_compute_true_length_tiny_cohort(tiny_cohort: pd.DataFrame) -> None:
    tl = compute_true_length(tiny_cohort)
    assert list(tl.index) == [100, 200, 300]
    assert list(tl.values) == [3, 5, 21]
    assert tl.dtype == np.int64


def test_compute_true_length_fixture_in_expected_range(cohort: pd.DataFrame) -> None:
    """Fixture windows are 3–21h per PRD §6.1, so true_length is in [3, 21]."""
    tl = compute_true_length(cohort)
    assert tl.min() >= 3
    assert tl.max() <= 21
    assert len(tl) == len(cohort)
    assert tl.index.is_unique


def test_compute_true_length_matches_obs_hours(cohort: pd.DataFrame) -> None:
    """obs_hours is the upstream-reported duration; ours must agree with it.

    This is a cheap cross-check that the windowing module is reading the
    same windows the cohort was built from (i.e. we're not, e.g., picking
    up window_start = intime vs admittime confusion).
    """
    tl = compute_true_length(cohort)
    merged = cohort.set_index(STAY_ID_COL)[["obs_hours"]].join(tl)
    assert (merged["obs_hours"] == merged["true_length"]).all()


def test_compute_true_length_honors_bin_minutes(tiny_cohort: pd.DataFrame) -> None:
    """30-minute bins double the count."""
    tl = compute_true_length(tiny_cohort, bin_minutes=30)
    assert list(tl.values) == [6, 10, 42]


def test_compute_true_length_raises_on_duplicate_stay_id(tiny_cohort: pd.DataFrame) -> None:
    dup = pd.concat([tiny_cohort, tiny_cohort.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate stay_id"):
        compute_true_length(dup)


# --------------------------------------------------------------------------- #
# filter_to_window
# --------------------------------------------------------------------------- #


def test_filter_to_window_drops_beyond_window(tiny_cohort: pd.DataFrame) -> None:
    events = pd.DataFrame(
        {
            STAY_ID_COL: [100, 100, 100, 200, 300],
            MINUTES_COL: [0, 180, 181, 300, 1260],  # last is 21h exactly → kept
        }
    )
    out = filter_to_window(events, tiny_cohort)
    kept_pairs = list(zip(out[STAY_ID_COL], out[MINUTES_COL]))
    assert kept_pairs == [(100, 0), (100, 180), (200, 300), (300, 1260)]


def test_filter_to_window_drops_unknown_stay_id(tiny_cohort: pd.DataFrame) -> None:
    events = pd.DataFrame({STAY_ID_COL: [100, 999], MINUTES_COL: [0, 0]})
    out = filter_to_window(events, tiny_cohort)
    assert list(out[STAY_ID_COL]) == [100]


def test_filter_to_window_drops_nan_and_negative_minutes(tiny_cohort: pd.DataFrame) -> None:
    events = pd.DataFrame(
        {
            STAY_ID_COL: [100, 100, 100],
            MINUTES_COL: [np.nan, -1, 30],
        }
    )
    out = filter_to_window(events, tiny_cohort)
    assert list(out[MINUTES_COL]) == [30]


def test_filter_to_window_preserves_other_columns(tiny_cohort: pd.DataFrame) -> None:
    events = pd.DataFrame(
        {
            STAY_ID_COL: [100, 100],
            MINUTES_COL: [0, 60],
            "vital_name": ["HR", "HR"],
            "valuenum": [80.0, 85.0],
        }
    )
    out = filter_to_window(events, tiny_cohort)
    assert list(out.columns) == [STAY_ID_COL, MINUTES_COL, "vital_name", "valuenum"]
    assert list(out["valuenum"]) == [80.0, 85.0]


# --------------------------------------------------------------------------- #
# assign_time_bins
# --------------------------------------------------------------------------- #


def test_assign_time_bins_basic_formula(tiny_cohort: pd.DataFrame) -> None:
    """bin = min(minutes // 60, true_length − 1), clipped ≥ 0."""
    events = pd.DataFrame(
        {
            STAY_ID_COL: [100, 100, 100, 100, 100, 300, 300],
            MINUTES_COL: [0, 59, 60, 120, 179, 0, 1260],
        }
    )
    out = assign_time_bins(events, tiny_cohort)
    assert list(out[BIN_COL]) == [0, 0, 1, 2, 2, 0, 20]
    assert out[BIN_COL].dtype == np.int64


def test_assign_time_bins_clamps_beyond_window(tiny_cohort: pd.DataFrame) -> None:
    """An event beyond window (minutes=300 for a 3h stay) clamps to last bin."""
    events = pd.DataFrame({STAY_ID_COL: [100, 100], MINUTES_COL: [0, 300]})
    out = assign_time_bins(events, tiny_cohort)
    assert list(out[BIN_COL]) == [0, 2]


def test_assign_time_bins_drops_unknown_stay_id(tiny_cohort: pd.DataFrame) -> None:
    events = pd.DataFrame({STAY_ID_COL: [100, 999, 200], MINUTES_COL: [0, 0, 0]})
    out = assign_time_bins(events, tiny_cohort)
    assert list(out[STAY_ID_COL]) == [100, 200]


def test_assign_time_bins_drops_nan_minutes(tiny_cohort: pd.DataFrame) -> None:
    events = pd.DataFrame({STAY_ID_COL: [100, 100], MINUTES_COL: [np.nan, 30]})
    out = assign_time_bins(events, tiny_cohort)
    assert list(out[MINUTES_COL]) == [30]
    assert list(out[BIN_COL]) == [0]


def test_assign_time_bins_raises_on_missing_column(tiny_cohort: pd.DataFrame) -> None:
    bad = pd.DataFrame({STAY_ID_COL: [100], "other": [0]})
    with pytest.raises(KeyError, match=MINUTES_COL):
        assign_time_bins(bad, tiny_cohort)


def test_assign_time_bins_bins_are_in_range_on_fixture(cohort: pd.DataFrame) -> None:
    """End-to-end: synthesize uniform events at 0, 60, 120, ... min per stay,
    run filter + assign, and confirm every bin is in [0, true_length − 1].
    """
    rows = []
    for _, row in cohort.iterrows():
        stay_id = int(row[STAY_ID_COL])
        dur_min = int((row[WINDOW_END_COL] - row[WINDOW_START_COL]).total_seconds() / 60)
        for m in range(0, dur_min + DEFAULT_BIN_MINUTES, DEFAULT_BIN_MINUTES):
            rows.append((stay_id, m))
    events = pd.DataFrame(rows, columns=[STAY_ID_COL, MINUTES_COL])

    filtered = filter_to_window(events, cohort)
    binned = assign_time_bins(filtered, cohort)

    tl = compute_true_length(cohort)
    per_stay_max_bin = binned.groupby(STAY_ID_COL)[BIN_COL].max()
    assert (per_stay_max_bin.values <= (tl.loc[per_stay_max_bin.index].values - 1)).all()
    assert (binned[BIN_COL] >= 0).all()
