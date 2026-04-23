"""Tests for :mod:`sepsis_features.cohort`.

Runs the 12 integrity checks against the synthetic fixtures and exercises
the ``window_too_short`` exclusion by constructing a perturbed cohort.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sepsis_features.cohort import (
    EXCLUSION_WINDOW_TOO_SHORT,
    REQUIRED_COLUMNS,
    build_cohort_clean,
    check_age_present_and_valid,
    check_gender_valid,
    check_lead_preserved,
    check_splits_present_and_valid,
    check_window_duration_range,
    identify_short_window_stays,
    load_cohort,
    run_all_checks,
)
from sepsis_features.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_COHORT = PROJECT_ROOT / "tests" / "fixtures" / "data" / "cohort.csv"


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def cfg():
    return load_config(PROJECT_ROOT / "config.yaml")


@pytest.fixture(scope="module")
def cohort() -> pd.DataFrame:
    return load_cohort(FIXTURE_COHORT)


# --------------------------------------------------------------------------- #
# Schema + column contract
# --------------------------------------------------------------------------- #


def test_load_cohort_has_all_required_columns(cohort: pd.DataFrame) -> None:
    for col in REQUIRED_COLUMNS:
        assert col in cohort.columns, f"missing required column: {col}"


def test_datetime_columns_parsed(cohort: pd.DataFrame) -> None:
    for col in ("intime", "outtime", "window_start", "window_end"):
        assert pd.api.types.is_datetime64_any_dtype(cohort[col]), f"{col} not parsed as datetime"


def test_load_cohort_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_cohort(tmp_path / "ghost.csv")


# --------------------------------------------------------------------------- #
# All 12 checks pass on the fixtures
# --------------------------------------------------------------------------- #


def test_fixtures_pass_all_12_integrity_checks(cohort: pd.DataFrame, cfg) -> None:
    results = run_all_checks(cohort, cfg)
    assert len(results) == 12
    failures = [(r.name, r.detail) for r in results if not r.passed]
    assert not failures, f"expected 12/12 pass on fixtures; failures: {failures}"


# --------------------------------------------------------------------------- #
# Static per-stay features (age + gender) — individual check behavior
# --------------------------------------------------------------------------- #


def test_age_present_and_valid_passes_on_fixtures(cohort: pd.DataFrame) -> None:
    result = check_age_present_and_valid(cohort)
    assert result.passed, result.detail


def test_age_present_and_valid_flags_nulls(cohort: pd.DataFrame) -> None:
    perturbed = cohort.copy()
    perturbed.loc[perturbed.index[0], "age"] = np.nan
    result = check_age_present_and_valid(perturbed)
    assert not result.passed
    assert "null" in result.detail.lower()


def test_age_present_and_valid_flags_out_of_range(cohort: pd.DataFrame) -> None:
    """Values below 18 or above 120 must fail even with no nulls."""
    perturbed = cohort.copy()
    perturbed.loc[perturbed.index[0], "age"] = 17  # below floor
    perturbed.loc[perturbed.index[1], "age"] = 150  # above ceiling
    result = check_age_present_and_valid(perturbed)
    assert not result.passed
    assert "2 stays" in result.detail


def test_gender_valid_passes_on_fixtures(cohort: pd.DataFrame) -> None:
    result = check_gender_valid(cohort)
    assert result.passed, result.detail


def test_gender_valid_flags_nulls(cohort: pd.DataFrame) -> None:
    perturbed = cohort.copy()
    perturbed["gender"] = perturbed["gender"].astype(object)
    perturbed.loc[perturbed.index[0], "gender"] = None
    result = check_gender_valid(perturbed)
    assert not result.passed
    assert "null" in result.detail.lower()


def test_gender_valid_flags_unexpected_values(cohort: pd.DataFrame) -> None:
    perturbed = cohort.copy()
    perturbed["gender"] = perturbed["gender"].astype(object)
    perturbed.loc[perturbed.index[0], "gender"] = "U"  # not in {M, F}
    result = check_gender_valid(perturbed)
    assert not result.passed
    assert "'U'" in result.detail or "U" in result.detail


# --------------------------------------------------------------------------- #
# Individual check behavior (negative tests)
# --------------------------------------------------------------------------- #


def test_window_duration_check_flags_short_windows(cohort: pd.DataFrame) -> None:
    """Shrink a few windows below 3h and confirm the check fails with the correct count."""
    perturbed = cohort.copy()
    # Shrink the first 3 rows to 2h windows.
    perturbed.loc[:2, "window_end"] = perturbed.loc[:2, "window_start"] + pd.Timedelta(hours=2)
    perturbed.loc[:2, "obs_hours"] = 2
    result = check_window_duration_range(perturbed, min_h=3, max_h=21)
    assert not result.passed
    assert "3 stays" in result.detail


def test_lead_preserved_check_flags_leak(cohort: pd.DataFrame) -> None:
    """Push a positive's window_end past (onset − lead) and confirm detection."""
    perturbed = cohort.copy()
    pos_idx = perturbed.index[perturbed["label"] == 1][0]
    onset = perturbed.at[pos_idx, "intime"] + pd.Timedelta(
        hours=float(perturbed.at[pos_idx, "time_to_sepsis_hrs"])
    )
    perturbed.at[pos_idx, "window_end"] = onset - pd.Timedelta(hours=1)  # only 1h of lead

    result = check_lead_preserved(perturbed, lead_h=3)
    assert not result.passed
    assert "1 positives" in result.detail


def test_splits_check_flags_subject_leakage(cohort: pd.DataFrame, cfg) -> None:
    """Move one subject's stays into two splits and confirm the (5) sub-check fails."""
    perturbed = cohort.copy()
    # Find a subject with >1 stay and flip one of their stays to a different split.
    multi = perturbed.groupby("subject_id").size()
    multi_subject = int(multi[multi > 1].index[0])
    idxs = perturbed.index[perturbed["subject_id"] == multi_subject].tolist()
    other_split = "test" if perturbed.at[idxs[0], "split"] != "test" else "val"
    perturbed.at[idxs[1], "split"] = other_split

    result = check_splits_present_and_valid(perturbed, cfg)
    assert not result.passed
    assert "subject_id leakage" in result.detail or "appear in >1 split" in result.detail


def test_splits_check_flags_unexpected_value(cohort: pd.DataFrame, cfg) -> None:
    perturbed = cohort.copy()
    perturbed.at[perturbed.index[0], "split"] = "holdout"  # not in {train, val, test}
    result = check_splits_present_and_valid(perturbed, cfg)
    assert not result.passed
    assert "unexpected values" in result.detail


# --------------------------------------------------------------------------- #
# Exclusion emission
# --------------------------------------------------------------------------- #


def test_identify_short_window_stays_on_clean_fixture_is_empty(cohort: pd.DataFrame) -> None:
    """Fixtures have all windows ≥ 3h by construction, so nothing is short."""
    out = identify_short_window_stays(cohort, min_hours=3)
    assert out.empty
    assert list(out.columns) == ["stay_id", "reason", "detail"]


def test_identify_short_window_stays_on_perturbed_cohort(cohort: pd.DataFrame) -> None:
    """Shrink 4 rows to 2h windows and confirm they're all flagged."""
    perturbed = cohort.copy()
    perturbed.loc[:3, "window_end"] = perturbed.loc[:3, "window_start"] + pd.Timedelta(hours=2)
    out = identify_short_window_stays(perturbed, min_hours=3)
    assert len(out) == 4
    assert (out["reason"] == EXCLUSION_WINDOW_TOO_SHORT).all()
    assert list(out.columns) == ["stay_id", "reason", "detail"]


def test_build_cohort_clean_drops_short_windows(cohort: pd.DataFrame, cfg) -> None:
    """Inject short windows, then confirm they don't survive the clean step."""
    perturbed = cohort.copy()
    perturbed.loc[:4, "window_end"] = perturbed.loc[:4, "window_start"] + pd.Timedelta(hours=2)
    short_ids = set(perturbed.loc[:4, "stay_id"])

    clean, excluded = build_cohort_clean(perturbed, cfg)

    assert len(clean) + len(excluded) == len(perturbed)
    assert set(excluded["stay_id"]) == short_ids
    assert not set(clean["stay_id"]) & short_ids
    # Column order of clean is preserved.
    assert list(clean.columns) == list(cohort.columns)


def test_build_cohort_clean_on_fixture_is_noop(cohort: pd.DataFrame, cfg) -> None:
    """Fixtures construct to PRD; clean should keep everyone."""
    clean, excluded = build_cohort_clean(cohort, cfg)
    assert len(clean) == len(cohort)
    assert excluded.empty
