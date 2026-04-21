"""Tests for :mod:`sepsis_features.splits`.

Checks the validation report, the stay-id getters, and the leakage/ratio
negative cases via perturbations of the synthetic fixture cohort.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from sepsis_features.cohort import check_splits_present_and_valid, load_cohort
from sepsis_features.config import load_config
from sepsis_features.splits import (
    SPLIT_COLUMN,
    get_test_stay_ids,
    get_train_stay_ids,
    get_val_stay_ids,
    positive_rates,
    split_counts,
    validate_splits,
    validate_splits_summary,
)


# --------------------------------------------------------------------------- #
# Shared perturbations — reused by negative tests and the consistency test
# --------------------------------------------------------------------------- #


def _identity(cohort: pd.DataFrame) -> pd.DataFrame:
    return cohort.copy()


def _perturb_unexpected_value(cohort: pd.DataFrame) -> pd.DataFrame:
    perturbed = cohort.copy()
    perturbed.at[perturbed.index[0], SPLIT_COLUMN] = "holdout"
    return perturbed


def _perturb_subject_leakage(cohort: pd.DataFrame) -> pd.DataFrame:
    perturbed = cohort.copy()
    counts = perturbed.groupby("subject_id").size()
    multi_subject = int(counts[counts > 1].index[0])
    idxs = perturbed.index[perturbed["subject_id"] == multi_subject].tolist()
    other = "test" if perturbed.at[idxs[0], SPLIT_COLUMN] != "test" else "val"
    perturbed.at[idxs[1], SPLIT_COLUMN] = other
    return perturbed


def _perturb_bad_ratio(cohort: pd.DataFrame) -> pd.DataFrame:
    perturbed = cohort.copy()
    test_rows = perturbed.index[perturbed[SPLIT_COLUMN] == "test"].tolist()[:5]
    perturbed.loc[test_rows, SPLIT_COLUMN] = "train"
    return perturbed

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_COHORT = PROJECT_ROOT / "tests" / "fixtures" / "data" / "cohort.csv"


@pytest.fixture(scope="module")
def cfg():
    return load_config(PROJECT_ROOT / "config.yaml")


@pytest.fixture(scope="module")
def cohort() -> pd.DataFrame:
    return load_cohort(FIXTURE_COHORT)


# --------------------------------------------------------------------------- #
# Getters
# --------------------------------------------------------------------------- #


def test_stay_id_getters_partition_cohort(cohort: pd.DataFrame) -> None:
    train = get_train_stay_ids(cohort)
    val = get_val_stay_ids(cohort)
    test = get_test_stay_ids(cohort)

    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
    assert train | val | test == set(cohort["stay_id"].astype(int).tolist())


def test_stay_id_counts_roughly_70_10_20(cohort: pd.DataFrame) -> None:
    """Ratios roughly match 70/10/20 without pinning exact fixture counts.

    Partition-completeness (train ∪ val ∪ test == cohort, disjoint) is
    covered by :func:`test_stay_id_getters_partition_cohort`; here we just
    assert the rough sizes so that tweaks to ``generate_fixtures.py`` don't
    silently break unrelated tests.
    """
    n = len(cohort)
    n_train = len(get_train_stay_ids(cohort))
    n_val = len(get_val_stay_ids(cohort))
    n_test = len(get_test_stay_ids(cohort))

    assert n_train + n_val + n_test == n
    assert 0.60 * n <= n_train <= 0.80 * n, f"train={n_train}/{n}"
    assert 0.05 * n <= n_val <= 0.15 * n, f"val={n_val}/{n}"
    assert 0.10 * n <= n_test <= 0.30 * n, f"test={n_test}/{n}"


def test_stay_id_getters_are_ints(cohort: pd.DataFrame) -> None:
    train = get_train_stay_ids(cohort)
    assert all(isinstance(sid, int) for sid in train)


def test_stay_id_getters_raise_on_missing_split_column(cohort: pd.DataFrame) -> None:
    without_split = cohort.drop(columns=[SPLIT_COLUMN])
    with pytest.raises(KeyError, match="split"):
        get_train_stay_ids(without_split)


def test_split_counts_returns_canonical_order(cohort: pd.DataFrame) -> None:
    counts = split_counts(cohort)
    assert list(counts.keys()) == ["train", "val", "test"]
    assert sum(counts.values()) == len(cohort)


def test_positive_rate_spread_below_tolerance(cohort: pd.DataFrame, cfg) -> None:
    """Per-split positive rates spread must be < config tolerance, not exactly equal.

    Pinning each rate to 20% would break if the fixture composition shifts.
    The meaningful invariant is PRD §6.2 stratification: spread < tolerance.
    """
    rates = positive_rates(cohort)
    spread = max(rates.values()) - min(rates.values())
    assert spread < cfg.splits.tolerance.positive_rate_spread, (
        f"positive rates={rates}, spread={spread:.3f} ≥ tolerance "
        f"{cfg.splits.tolerance.positive_rate_spread}"
    )


# --------------------------------------------------------------------------- #
# validate_splits: all 5 sub-checks pass on the fixture
# --------------------------------------------------------------------------- #


def test_validate_splits_returns_five_rows_all_passing(cohort: pd.DataFrame, cfg) -> None:
    results = validate_splits(cohort, cfg)
    assert len(results) == 5
    failures = [(r.name, r.detail) for r in results if not r.passed]
    assert not failures, f"expected all 5 to pass; got failures: {failures}"


def test_validate_splits_summary_passes(cohort: pd.DataFrame, cfg) -> None:
    result = validate_splits_summary(cohort, cfg)
    assert result.passed, result.detail


# --------------------------------------------------------------------------- #
# validate_splits: negative cases
# --------------------------------------------------------------------------- #


def test_validate_splits_flags_unexpected_value(cohort: pd.DataFrame, cfg) -> None:
    results = validate_splits(_perturb_unexpected_value(cohort), cfg)
    failed = {r.name: r for r in results if not r.passed}
    assert "split_values_in_expected_set" in failed
    assert "holdout" in failed["split_values_in_expected_set"].detail


def test_validate_splits_flags_nulls(cohort: pd.DataFrame, cfg) -> None:
    perturbed = cohort.copy()
    perturbed.at[perturbed.index[0], SPLIT_COLUMN] = None
    results = validate_splits(perturbed, cfg)
    failed = {r.name for r in results if not r.passed}
    assert "split_no_nulls" in failed


def test_validate_splits_flags_subject_leakage(cohort: pd.DataFrame, cfg) -> None:
    results = validate_splits(_perturb_subject_leakage(cohort), cfg)
    failed = {r.name for r in results if not r.passed}
    assert any("leakage" in name for name in failed)


def test_validate_splits_flags_bad_ratios(cohort: pd.DataFrame, cfg) -> None:
    results = validate_splits(_perturb_bad_ratio(cohort), cfg)
    failed = {r.name for r in results if not r.passed}
    assert any("ratios" in name for name in failed)


def test_validate_splits_flags_missing_column(cohort: pd.DataFrame, cfg) -> None:
    perturbed = cohort.drop(columns=[SPLIT_COLUMN])
    results = validate_splits(perturbed, cfg)
    assert len(results) == 1
    assert not results[0].passed
    assert "missing" in results[0].detail.lower()


# --------------------------------------------------------------------------- #
# Consistency: the 1-row summary and the 5-row detail must always agree
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "perturb, expected_pass",
    [
        (_identity, True),
        (_perturb_unexpected_value, False),
        (_perturb_subject_leakage, False),
        (_perturb_bad_ratio, False),
    ],
    ids=["fixture", "bad_value", "subject_leakage", "bad_ratio"],
)
def test_split_validators_agree_on_verdict(
    cohort: pd.DataFrame,
    cfg,
    perturb,
    expected_pass: bool,
) -> None:
    """The packed summary and the expanded detail must never disagree.

    ``check_splits_present_and_valid`` (cohort.py, 1 row of the 10-check
    integrity report) and ``validate_splits`` (splits.py, 5 rows for
    ``02_validate_splits.py``) compute the same 5 sub-conditions and
    should produce an identical pass/fail verdict. If this test breaks,
    one of the two functions drifted — they are the same contract viewed
    at different verbosity.
    """
    case = perturb(cohort)
    summary = check_splits_present_and_valid(case, cfg)
    detail_all = all(r.passed for r in validate_splits(case, cfg))
    assert summary.passed == detail_all, (
        f"summary.passed={summary.passed} but detail_all={detail_all}; "
        f"summary.detail={summary.detail!r}"
    )
    assert summary.passed is expected_pass, (
        f"expected pass={expected_pass} on perturbation; got "
        f"summary.passed={summary.passed}, detail={summary.detail!r}"
    )
