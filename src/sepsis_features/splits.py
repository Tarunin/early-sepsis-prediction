"""Split validation and training-stay selection.

The cohort's ``split`` column is assigned UPSTREAM (see PRD §6.2) and this
pipeline validates it; it does not recompute. The helpers here are the
single authorized source of train/val/test stay IDs for every downstream
module.

Critical governance rule (see ``.cursorrules``)
-----------------------------------------------
**Any imputation statistic must be computed over the rows returned by
:func:`get_train_stay_ids`**, never over a locally filtered subset. If a
feature extractor writes ``cohort[cohort["split"] == "train"]`` inline, it
is in violation: the selection logic may drift, leakage may silently
return, and validation metrics will hide the damage.

Clinical note:
    Training-split statistics include the per-feature mean used as a
    fallback for leading NaNs in vitals (PRD §5.1) and the per-lab mean
    used when a stay has zero measurements (PRD §5.2). Computing these
    over val/test leaks the evaluation labels' marginal distribution
    into the feature preprocessing — an easy-to-miss form of data leakage.
"""

from __future__ import annotations

import logging

import pandas as pd

from sepsis_features.cohort import CheckResult, check_splits_present_and_valid
from sepsis_features.config import Config

log = logging.getLogger(__name__)

SPLIT_COLUMN: str = "split"
SPLIT_VALUES: tuple[str, str, str] = ("train", "val", "test")


def _assert_split_column(cohort: pd.DataFrame) -> None:
    """Raise KeyError with a descriptive message if the split column is missing."""
    if SPLIT_COLUMN not in cohort.columns:
        raise KeyError(
            f"cohort is missing the '{SPLIT_COLUMN}' column; found columns: {sorted(cohort.columns)}. "
            "Splits are sourced upstream from cohort.csv (PRD §6.2) — this pipeline does not recompute them."
        )


def get_train_stay_ids(cohort: pd.DataFrame) -> set[int]:
    """Return the stay_ids assigned to the training split.

    Clinical note:
        **Use this for every imputation-statistic computation.** Do NOT
        write ``cohort[cohort["split"] == "train"]`` inline in feature
        extractors — doing so decouples the selection logic from this
        module and creates a silent leakage risk (see ``.cursorrules``).

    Args:
        cohort: cohort DataFrame with a validated ``split`` column.

    Returns:
        Set of int stay_ids where ``split == "train"``.

    Raises:
        KeyError: if the ``split`` column is missing.
    """
    _assert_split_column(cohort)
    return set(cohort.loc[cohort[SPLIT_COLUMN] == "train", "stay_id"].astype(int).tolist())


def get_val_stay_ids(cohort: pd.DataFrame) -> set[int]:
    """Return the stay_ids assigned to the validation split."""
    _assert_split_column(cohort)
    return set(cohort.loc[cohort[SPLIT_COLUMN] == "val", "stay_id"].astype(int).tolist())


def get_test_stay_ids(cohort: pd.DataFrame) -> set[int]:
    """Return the stay_ids assigned to the test split."""
    _assert_split_column(cohort)
    return set(cohort.loc[cohort[SPLIT_COLUMN] == "test", "stay_id"].astype(int).tolist())


def split_counts(cohort: pd.DataFrame) -> dict[str, int]:
    """Return a mapping of split name → row count (for logging / manifest)."""
    _assert_split_column(cohort)
    counts = cohort[SPLIT_COLUMN].value_counts().to_dict()
    # Always include all 3 keys in canonical order, even if one split is empty.
    return {name: int(counts.get(name, 0)) for name in SPLIT_VALUES}


def positive_rates(cohort: pd.DataFrame) -> dict[str, float]:
    """Return per-split positive rate (``mean(label == 1)``).

    Useful for logging after ``validate_splits`` passes — the logged rates
    should all be within ``tolerance.positive_rate_spread`` of each other.
    """
    _assert_split_column(cohort)
    rates = cohort.groupby(SPLIT_COLUMN)["label"].mean().to_dict()
    return {name: float(rates.get(name, float("nan"))) for name in SPLIT_VALUES}


def validate_splits(cohort: pd.DataFrame, cfg: Config) -> list[CheckResult]:
    """Validate the ``split`` column per PRD §6.2.

    Returns a list of per-sub-condition :class:`CheckResult` rows (one per
    rule) so the ``02_validate_splits.py`` script can print a readable table.

    Sub-conditions (PRD §6.2):
        1. ``split`` column present, every value ∈ {train, val, test}
        2. No nulls in ``split``
        3. Ratios within ±tolerance.ratio_abs of target
        4. Positive-rate spread across splits < tolerance.positive_rate_spread
        5. No subject-level leakage (no subject_id in >1 split)

    The cohort integrity check (``cohort.check_splits_present_and_valid``)
    packs all 5 into one CheckResult row; this function expands them into 5
    rows so the ``02_validate_splits.py`` CLI shows a detailed table.
    """
    splits_cfg = cfg.splits
    expected = set(splits_cfg.expected_values)
    ratio_tol = splits_cfg.tolerance.ratio_abs
    spread_tol = splits_cfg.tolerance.positive_rate_spread
    group_col = splits_cfg.group_by
    results: list[CheckResult] = []

    # (1) column exists + value domain
    if SPLIT_COLUMN not in cohort.columns:
        return [
            CheckResult(
                "split_column_present",
                False,
                f"missing `{SPLIT_COLUMN}` column; found: {sorted(cohort.columns)}",
            )
        ]
    bad_values = set(cohort[SPLIT_COLUMN].dropna().unique()) - expected
    results.append(
        CheckResult(
            "split_values_in_expected_set",
            not bad_values,
            f"values ⊆ {sorted(expected)}" if not bad_values else f"unexpected values: {sorted(bad_values)}",
        )
    )

    # (2) no nulls
    n_null = int(cohort[SPLIT_COLUMN].isna().sum())
    results.append(
        CheckResult(
            "split_no_nulls",
            n_null == 0,
            "0 nulls" if n_null == 0 else f"{n_null} null split values",
        )
    )

    # (3) ratios within tolerance
    total = len(cohort)
    ratios = {name: (cohort[SPLIT_COLUMN] == name).sum() / total for name in expected}
    ratio_violations = {
        name: round(ratios[name] - splits_cfg.target_ratios[name], 4)
        for name in expected
        if abs(ratios[name] - splits_cfg.target_ratios[name]) > ratio_tol
    }
    ratio_summary = ", ".join(f"{name}={ratios[name]:.2%}" for name in SPLIT_VALUES)
    results.append(
        CheckResult(
            f"split_ratios_within_{ratio_tol:.0%}",
            not ratio_violations,
            f"{ratio_summary} (targets {splits_cfg.target_ratios})"
            if not ratio_violations
            else f"violations: {ratio_violations} (observed {ratio_summary})",
        )
    )

    # (4) positive-rate spread
    pos = cohort.groupby(SPLIT_COLUMN)["label"].mean()
    if pos.empty:
        results.append(CheckResult("split_positive_rate_spread", False, "cohort is empty"))
    else:
        spread = float(pos.max() - pos.min())
        rate_summary = ", ".join(f"{name}={pos.get(name, float('nan')):.2%}" for name in SPLIT_VALUES)
        results.append(
            CheckResult(
                f"split_positive_rate_spread_lt_{spread_tol:.0%}",
                spread < spread_tol,
                f"spread {spread:.2%} ({rate_summary})"
                if spread < spread_tol
                else f"spread {spread:.2%} ≥ {spread_tol:.0%} ({rate_summary})",
            )
        )

    # (5) no subject-level leakage
    per_subject = cohort.groupby(group_col)[SPLIT_COLUMN].nunique()
    leaked = per_subject[per_subject > 1]
    results.append(
        CheckResult(
            f"no_{group_col}_leakage_across_splits",
            leaked.empty,
            f"every {group_col} in exactly one split"
            if leaked.empty
            else f"{len(leaked)} {group_col}s appear in >1 split: {list(leaked.index[:5])}"
            + ("..." if len(leaked) > 5 else ""),
        )
    )

    return results


def validate_splits_summary(cohort: pd.DataFrame, cfg: Config) -> CheckResult:
    """Single-row summary of :func:`validate_splits`.

    Thin wrapper around :func:`~sepsis_features.cohort.check_splits_present_and_valid`
    so the cohort integrity check and ``02_validate_splits.py`` stay consistent.
    """
    return check_splits_present_and_valid(cohort, cfg)
