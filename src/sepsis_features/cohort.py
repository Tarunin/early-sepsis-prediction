"""Cohort loading, integrity checks, and exclusion emission.

This module is the single source of truth for everything PRD §3 + §6.1
asks of the cohort table: schema validation, per-row integrity assertions,
and the two-stage clean-cohort flow described in the CURSOR_PROMPT --help
text.

Two-stage flow (intentional)
----------------------------
1. ``cohort_integrity_check.py --data-dir data/raw`` runs :func:`run_all_checks`
   against the **raw** cohort.csv. On real data this is expected to **fail**
   the ``window_duration_in_[3,21]h`` check because the upstream SQL left
   ~20 positive stays with 2–3h windows (see PRD §5.1). That failure is the
   signal.

2. ``scripts/01_build_cohort.py`` calls :func:`build_cohort_clean` to drop
   those short-window stays (and any zero-vitals stays flagged downstream)
   into ``excluded_stays.parquet``, writing the survivors to
   ``cohort_clean.parquet``.

3. ``cohort_integrity_check.py --data-dir data/processed`` re-runs the
   same 10 checks against ``cohort_clean.parquet`` and passes.

Clinical note:
    We enforce integrity **twice** on purpose. The raw-cohort run catches
    violations of the upstream SQL contract (age<18, LOS<4h, no lead, etc.);
    the processed-cohort run catches logic bugs in build_cohort_clean that
    would otherwise silently ship an invalid table to the feature extractors.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from sepsis_features.config import Config

log = logging.getLogger(__name__)

REQUIRED_COLUMNS: list[str] = [
    "stay_id",
    "subject_id",
    "hadm_id",
    "intime",
    "outtime",
    "age",
    "gender",
    "label",
    "time_to_sepsis_hrs",
    "window_start",
    "window_end",
    "obs_hours",
    "split",
]

# Reason strings written to excluded_stays.parquet. Keep synchronized with
# PRD §5.1 exclusion categories.
EXCLUSION_WINDOW_TOO_SHORT: str = "window_too_short"
EXCLUSION_NO_VITALS: str = "no_vitals"


@dataclass
class CheckResult:
    """One row of the integrity-check report."""

    name: str
    passed: bool
    detail: str


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def load_cohort(path: Path | str) -> pd.DataFrame:
    """Read a cohort CSV with parsed datetime columns.

    Args:
        path: Path to ``cohort.csv`` (raw or processed). Accepts ``str`` or
            ``Path``; coerced internally.

    Returns:
        A DataFrame with datetime columns already parsed. The ``split`` column
        (if present) is left as ``str`` / object dtype.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"cohort.csv not found: {path}")

    df = pd.read_csv(path)
    for col in ("intime", "outtime", "window_start", "window_end"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df


def _hours_between(start: pd.Series, end: pd.Series) -> pd.Series:
    return (end - start).dt.total_seconds() / 3600.0


# --------------------------------------------------------------------------- #
# Individual integrity checks (PRD §3 + §6.1 + §6.2)
# --------------------------------------------------------------------------- #


def check_schema(cohort: pd.DataFrame) -> CheckResult:
    """All PRD §3 cohort columns must be present."""
    missing = [col for col in REQUIRED_COLUMNS if col not in cohort.columns]
    if missing:
        return CheckResult(
            "schema_columns_present",
            False,
            f"missing columns: {missing}; found: {sorted(cohort.columns)}",
        )
    return CheckResult(
        "schema_columns_present",
        True,
        f"{len(cohort)} rows, all {len(REQUIRED_COLUMNS)} required columns present",
    )


def check_unique_stay_ids(cohort: pd.DataFrame) -> CheckResult:
    """`stay_id` is the primary key across every downstream artifact (.cursorrules)."""
    n_dupes = int(cohort["stay_id"].duplicated().sum())
    return CheckResult(
        "stay_id_unique",
        n_dupes == 0,
        "no duplicates" if n_dupes == 0 else f"{n_dupes} duplicated stay_id rows",
    )


def check_age(cohort: pd.DataFrame, min_age: int) -> CheckResult:
    """PRD §6.1 exclusion 1: age ≥ 18."""
    under_age = int((cohort["age"] < min_age).sum())
    return CheckResult(
        f"age_ge_{min_age}",
        under_age == 0,
        f"all ages ≥ {min_age}" if under_age == 0 else f"{under_age} stays with age < {min_age}",
    )


def check_age_present_and_valid(cohort: pd.DataFrame) -> CheckResult:
    """PRD §3: ``age`` is an int in ``[18, 120]`` with zero nulls.

    Stricter than :func:`check_age` — the latter only guards the lower
    bound from PRD §6.1's exclusion rule. ``aggregates.py`` passes ``age``
    straight through as a static feature with **no imputation**, so any
    null or out-of-range value would land in the training matrix
    unchanged and either crash the model or train on garbage. This check
    is the tripwire that catches either failure mode upstream.
    """
    n_null = int(cohort["age"].isna().sum())
    invalid = (cohort["age"] < 18) | (cohort["age"] > 120)
    n_invalid = int(invalid.fillna(False).sum())
    passed = n_null == 0 and n_invalid == 0
    detail = (
        f"all {len(cohort)} stays have age ∈ [18, 120]"
        if passed
        else f"{n_null} null ages, {n_invalid} stays with age ∉ [18, 120]"
    )
    return CheckResult("age_present_and_valid", passed, detail)


def check_gender_valid(cohort: pd.DataFrame) -> CheckResult:
    """PRD §3: ``gender`` is a non-null string in ``{'M', 'F'}``.

    ``aggregates.py`` encodes gender as a single binary ``gender_M``
    column (M → 1, F → 0). A null or unexpected value (e.g. 'U',
    'Unknown') would silently map to 0 under a naive ``== 'M'``
    comparison, which would misrepresent the stay in the training matrix.
    Fail loudly here so an upstream cohort regen that loosens the domain
    can't silently leak into the features.
    """
    n_null = int(cohort["gender"].isna().sum())
    bad_values = sorted(set(cohort["gender"].dropna().unique()) - {"M", "F"})
    passed = n_null == 0 and not bad_values
    detail = (
        f"all {len(cohort)} stays have gender ∈ {{M, F}}"
        if passed
        else f"{n_null} null gender; unexpected values: {bad_values}"
    )
    return CheckResult("gender_valid", passed, detail)


def check_icu_los(cohort: pd.DataFrame, min_hours: int) -> CheckResult:
    """PRD §6.1 exclusion 2: ICU LOS ≥ 4h."""
    los_h = _hours_between(cohort["intime"], cohort["outtime"])
    short = int((los_h < min_hours).sum())
    return CheckResult(
        f"icu_los_ge_{min_hours}h",
        short == 0,
        f"all LOS ≥ {min_hours}h" if short == 0 else f"{short} stays with LOS < {min_hours}h",
    )


def check_time_to_sepsis_range(cohort: pd.DataFrame, min_tts: int, max_tts: int) -> CheckResult:
    """PRD §6.1 exclusions 3+4: positives must have tts ∈ [min_tts, max_tts]."""
    positives = cohort[cohort["label"] == 1]
    tts = pd.to_numeric(positives["time_to_sepsis_hrs"], errors="coerce")
    n_null = int(tts.isna().sum())
    n_out = int(((tts < min_tts) | (tts > max_tts)).sum())
    passed = n_null == 0 and n_out == 0
    detail = (
        f"{len(positives)} positives, all tts ∈ [{min_tts}, {max_tts}]"
        if passed
        else f"{n_null} positives with null tts, {n_out} positives with tts ∉ [{min_tts}, {max_tts}]"
    )
    return CheckResult(f"tts_in_[{min_tts},{max_tts}]_for_positives", passed, detail)


def check_tts_null_for_negatives(cohort: pd.DataFrame) -> CheckResult:
    """PRD §3: time_to_sepsis_hrs must be null for negatives."""
    negatives = cohort[cohort["label"] == 0]
    n_non_null = int(pd.to_numeric(negatives["time_to_sepsis_hrs"], errors="coerce").notna().sum())
    return CheckResult(
        "tts_null_for_negatives",
        n_non_null == 0,
        f"all {len(negatives)} negatives have null tts"
        if n_non_null == 0
        else f"{n_non_null} negatives have non-null tts",
    )


def check_window_start_equals_intime(cohort: pd.DataFrame) -> CheckResult:
    """PRD §6.1: window_start == intime for every stay."""
    n_mismatch = int((cohort["intime"] != cohort["window_start"]).sum())
    return CheckResult(
        "window_start_eq_intime",
        n_mismatch == 0,
        "all match" if n_mismatch == 0 else f"{n_mismatch} stays with window_start != intime",
    )


def check_window_duration_range(cohort: pd.DataFrame, min_h: int, max_h: int) -> CheckResult:
    """PRD §6.1: window duration ∈ [min_h, max_h].

    On the raw cohort this is expected to **fail** for the ~20 short-window
    positives Tarun's SQL emitted (PRD §5.1 ``window_too_short`` exclusion).
    After ``build_cohort_clean`` drops them, the same check against
    ``cohort_clean.parquet`` passes.
    """
    dur_h = _hours_between(cohort["window_start"], cohort["window_end"])
    n_out = int(((dur_h < min_h) | (dur_h > max_h)).sum())
    return CheckResult(
        f"window_duration_in_[{min_h},{max_h}]h",
        n_out == 0,
        f"all {len(cohort)} durations ∈ [{min_h}h, {max_h}h]"
        if n_out == 0
        else f"{n_out} stays with window duration ∉ [{min_h}h, {max_h}h]",
    )


def check_lead_preserved(cohort: pd.DataFrame, lead_h: int) -> CheckResult:
    """PRD §6.1: window_end + lead_h ≤ intime + tts for every positive.

    Clinical note:
        The anti-leakage rule. If window_end is even one minute past
        (onset − lead_h), the model can see features that post-date the
        event it is supposed to predict — the entire study would be
        invalid. Do not relax this.
    """
    positives = cohort[cohort["label"] == 1]
    if positives.empty:
        return CheckResult(f"lead_preserved_for_positives_({lead_h}h)", True, "no positives to check")

    tts_h = pd.to_numeric(positives["time_to_sepsis_hrs"], errors="coerce")
    onset = positives["intime"] + pd.to_timedelta(tts_h, unit="h")
    lead_delta = pd.to_timedelta(lead_h, unit="h")
    n_bad = int((positives["window_end"] + lead_delta > onset).sum())
    return CheckResult(
        f"lead_preserved_for_positives_({lead_h}h)",
        n_bad == 0,
        f"all {len(positives)} positives preserve {lead_h}h lead"
        if n_bad == 0
        else f"{n_bad} positives have window_end within {lead_h}h of sepsis onset",
    )


def check_splits_present_and_valid(cohort: pd.DataFrame, cfg: Config) -> CheckResult:
    """Validate the upstream-assigned ``split`` column against PRD §6.2.

    Runs 5 sub-conditions and packs the result into one row of the report;
    passes only if all 5 pass. See PRD §6.2 for rationale on each threshold.
    """
    splits_cfg = cfg.splits
    expected = set(splits_cfg.expected_values)
    targets = splits_cfg.target_ratios
    ratio_tol = splits_cfg.tolerance.ratio_abs
    spread_tol = splits_cfg.tolerance.positive_rate_spread
    group_col = splits_cfg.group_by

    subchecks: list[str] = []

    if "split" not in cohort.columns:
        return CheckResult(
            "splits_present_and_valid",
            False,
            "FAIL (1): `split` column not found on cohort",
        )

    bad_values = set(cohort["split"].dropna().unique()) - expected
    sub1 = not bad_values
    subchecks.append(
        f"(1) values ⊆ {sorted(expected)}" if sub1 else f"(1) FAIL: unexpected values {sorted(bad_values)}"
    )

    n_null = int(cohort["split"].isna().sum())
    sub2 = n_null == 0
    subchecks.append("(2) 0 nulls" if sub2 else f"(2) FAIL: {n_null} null split values")

    total = len(cohort)
    ratios = {name: (cohort["split"] == name).sum() / total for name in expected}
    ratio_violations = {
        name: round(ratios[name] - targets[name], 4)
        for name in expected
        if abs(ratios[name] - targets[name]) > ratio_tol
    }
    sub3 = not ratio_violations
    ratio_str = ", ".join(f"{name}={ratios[name]:.2%}" for name in ("train", "val", "test"))
    subchecks.append(
        f"(3) ratios {ratio_str} within ±{ratio_tol:.0%}"
        if sub3
        else f"(3) FAIL: ratios outside ±{ratio_tol:.0%}: {ratio_violations}"
    )

    pos_rates = cohort.groupby("split")["label"].mean()
    if pos_rates.empty:
        sub4 = False
        subchecks.append("(4) FAIL: cannot compute positive rates (empty cohort)")
    else:
        spread = float(pos_rates.max() - pos_rates.min())
        sub4 = spread < spread_tol
        rate_str = ", ".join(
            f"{name}={pos_rates.get(name, float('nan')):.2%}" for name in ("train", "val", "test")
        )
        subchecks.append(
            f"(4) pos-rate spread {spread:.2%} < {spread_tol:.0%} ({rate_str})"
            if sub4
            else f"(4) FAIL: pos-rate spread {spread:.2%} ≥ {spread_tol:.0%} ({rate_str})"
        )

    per_subject = cohort.groupby(group_col)["split"].nunique()
    leaked = per_subject[per_subject > 1]
    sub5 = leaked.empty
    subchecks.append(
        f"(5) no {group_col} leakage across splits"
        if sub5
        else f"(5) FAIL: {len(leaked)} {group_col}s appear in >1 split"
    )

    return CheckResult(
        "splits_present_and_valid", sub1 and sub2 and sub3 and sub4 and sub5, "; ".join(subchecks)
    )


def run_all_checks(cohort: pd.DataFrame, cfg: Config) -> list[CheckResult]:
    """Run every integrity check in the canonical order and return the results."""
    excl = cfg.cohort_regeneration.exclusions
    win = cfg.window
    return [
        check_schema(cohort),
        check_unique_stay_ids(cohort),
        check_age(cohort, min_age=excl.min_age),
        check_age_present_and_valid(cohort),
        check_gender_valid(cohort),
        check_icu_los(cohort, min_hours=excl.min_icu_los_hours),
        check_time_to_sepsis_range(
            cohort, min_tts=excl.min_time_to_sepsis_hrs, max_tts=excl.max_time_to_sepsis_hrs
        ),
        check_tts_null_for_negatives(cohort),
        check_window_start_equals_intime(cohort),
        check_window_duration_range(cohort, min_h=win.min_duration_hours, max_h=win.max_duration_hours),
        check_lead_preserved(cohort, lead_h=win.lead_time_hours),
        check_splits_present_and_valid(cohort, cfg),
    ]


# --------------------------------------------------------------------------- #
# Exclusion emission
# --------------------------------------------------------------------------- #


def identify_short_window_stays(cohort: pd.DataFrame, min_hours: int) -> pd.DataFrame:
    """Return the rows with (window_end − window_start) < min_hours.

    Output columns: ``stay_id``, ``reason``, ``detail``. Suitable for a direct
    concat into ``excluded_stays.parquet``.

    Clinical note:
        This is the ``window_too_short`` branch of PRD §5.1. The upstream
        SQL allowed a slightly looser ``time_to_sepsis_hrs`` floor than we
        wanted; we correct it here rather than mutating the upstream query.
    """
    dur_h = _hours_between(cohort["window_start"], cohort["window_end"])
    short = cohort.loc[dur_h < min_hours, ["stay_id"]].copy()
    short["reason"] = EXCLUSION_WINDOW_TOO_SHORT
    short["detail"] = dur_h[dur_h < min_hours].round(2).astype(str) + "h"
    return short.reset_index(drop=True)


def build_cohort_clean(cohort: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the raw cohort into (surviving stays, excluded stays).

    This is step 2 of the two-stage integrity flow. Only the
    ``window_too_short`` exclusion is applied here; ``no_vitals`` and other
    downstream exclusions get appended to the same ``excluded_stays`` frame
    by the vitals extractor when it runs.

    Args:
        cohort: raw cohort DataFrame (as returned by :func:`load_cohort`).
        cfg: loaded :class:`~sepsis_features.config.Config`.

    Returns:
        Tuple ``(cohort_clean, excluded)``. ``cohort_clean`` preserves the
        input column order; ``excluded`` has columns ``[stay_id, reason, detail]``.
    """
    min_h = cfg.window.min_duration_hours
    excluded = identify_short_window_stays(cohort, min_hours=min_h)
    cohort_clean = cohort[~cohort["stay_id"].isin(excluded["stay_id"])].reset_index(drop=True)
    log.info(
        "build_cohort_clean: kept %d of %d stays (dropped %d %s)",
        len(cohort_clean),
        len(cohort),
        len(excluded),
        EXCLUSION_WINDOW_TOO_SHORT,
    )
    return cohort_clean, excluded
