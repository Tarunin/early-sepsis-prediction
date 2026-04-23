"""Baseline aggregates — per-stay summary statistics for the sklearn arm.

Output (under ``data/processed/baseline/``)::

    aggregates.parquet                — (N, 71): stay_id + label + split + 66 stats
                                         + 2 static features (age, gender_M)
    imputation_stats_aggregates.json  — 55 keys ({feature}_{stat} for every
                                         non-count combination; static
                                         features are non-null by cohort
                                         contract and never imputed)

Why this module is separate from vitals.py/labs.py
--------------------------------------------------

PRD §5.4 carves out a parallel feature matrix for the **baseline sklearn
family** (logistic regression, random forest, XGBoost). That family doesn't
consume the padded time-series tensor — it wants a fixed-dim summary of the
observation window. We deliberately **re-compute from the raw CSVs** rather
than pulling from ``vitals.pt`` or ``labs/features.parquet`` because:

1. The tensor has already been forward-filled and bin-aggregated. That's the
   right preprocessing for the CNN-LSTM but wrong for a summary statistic —
   the ``std`` of a forward-filled series collapses toward zero.
2. Labs parquet has already been imputed. A baseline model reading the
   imputed value as a "real" last-value would train on a mix of
   observations and training-mean echoes.
3. Having a single independent source of truth (the raw CSVs) means if
   either upstream module regresses, this module still produces a clean
   feature matrix.

11 features × 6 stats + 2 static = 68 numeric columns
-----------------------------------------------------

Features (order pinned by config + vitals.py conventions)::

    vitals: HR, RR, SpO2, MAP, SBP, Temp_F, GCS_total   (7)
    labs:   Lactate, WBC, Creatinine, Platelets         (4)

Stats per feature (fixed order)::

    mean, std, min, max, last, count

Followed by two **static per-stay features** appended at the end, after
``Platelets_count`` (see :data:`STATIC_FEATURE_COLS`)::

    age        int64   — patient age in years, passed straight through
                          from ``cohort["age"]``.
    gender_M   int64   — binary: 1 if ``cohort["gender"] == "M"``, else 0.

Static features are **not windowed, not aggregated, not imputed, not
scaled**. The cohort integrity step guarantees non-null ``age ∈ [18,
120]`` and ``gender ∈ {M, F}`` (see ``cohort.check_age_present_and_valid``
/ ``cohort.check_gender_valid``), so no fallback path is needed. Any
scaling / standardization required by LogReg or similar models is a
per-model concern, applied downstream by fitting on train and
transforming val/test (not in this module).

Plus three metadata columns at the front: ``stay_id``, ``label``, ``split``.
Row order matches ``cohort["stay_id"]`` element-for-element (same row-
alignment contract ``labs.py`` asserts).

Missing-data policy (informative missingness, same as labs/vitals)
------------------------------------------------------------------

- **Count = 0** (stay had zero observations for the feature in the window):
  the ``_count`` column stays 0 (not imputed — count is inherently
  observable even when the value is missing). The other five stats are
  filled with the **training-split mean of that stat** across training
  stays that *did* have ≥1 observation. e.g. ``HR_mean`` for a no-vitals
  stay is ``mean(HR_mean[HR_count ≥ 1 AND split == "train"])``.
- **Count = 1**: pandas' ``std(ddof=1)`` returns NaN; we replace with 0.0.
  That's the "stable default for single-observation stays" the user asked
  for — sklearn chokes on NaN features and a literal 0 is the honest
  variance of a singleton sample.

Governance (.cursorrules — training-split statistics only)
----------------------------------------------------------

The imputation means are computed exactly once from
:func:`splits.get_train_stay_ids`. There's a monkeypatch governance test
that flips the training set to a different stay and verifies the output
imputation values follow — same pattern labs.py uses.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sepsis_features.config import Config
from sepsis_features.io_utils import write_json, write_parquet
from sepsis_features.splits import get_train_stay_ids
from sepsis_features.windowing import filter_to_window

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

STAY_ID_COL: str = "stay_id"
SPLIT_COL: str = "split"
LABEL_COL: str = "label"
AGE_COL: str = "age"
GENDER_COL: str = "gender"
MINUTES_COL: str = "minutes_from_admission"
VITAL_NAME_COL: str = "vital_name"
LAB_NAME_COL: str = "lab_name"
VALUE_COL: str = "valuenum"

# Stats in fixed output order. Count is the only one never imputed — a stay
# that had zero observations provably had zero observations; fabricating a
# training-mean count would be a lie that confuses the sklearn model.
STATS_ORDER: tuple[str, ...] = ("mean", "std", "min", "max", "last", "count")
IMPUTABLE_STATS: tuple[str, ...] = ("mean", "std", "min", "max", "last")
GCS_FEATURE_NAME: str = "GCS_total"

# Static per-stay features appended after the 66 stat columns. Order
# matters for consumers that index into the matrix by position (e.g.
# Tarun's LogReg notebook slicing out the last two columns); don't
# shuffle this tuple without coordinating across the team.
STATIC_FEATURE_COLS: tuple[str, ...] = ("age", "gender_M")


# --------------------------------------------------------------------------- #
# Public result type
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AggregatesExtractionResult:
    """Output of :func:`extract_aggregates`.

    Attributes:
        features: (N, 71) DataFrame. First three columns are
            ``stay_id`` (int64), ``label`` (int64), ``split`` (string);
            the next 66 are ``{feature}_{stat}`` for the 11×6 cross; the
            final two are ``age`` (int64) and ``gender_M`` (int64), both
            passed through from the cohort with no stats / imputation.
            Row i corresponds to ``cohort.iloc[i]``.
        feature_names: length-68 list of feature column names in output
            order — 66 stat names followed by ``age`` and ``gender_M``
            (no ``stay_id`` / ``label`` / ``split``).
        imputation_stats: length-55 mapping ``{feature}_{stat}: train_mean``
            for every imputable stat. Static features (age, gender_M) are
            not present here; they are asserted non-null upstream and
            never imputed.
    """

    features: pd.DataFrame
    feature_names: list[str]
    imputation_stats: dict[str, float]


# --------------------------------------------------------------------------- #
# Feature catalog — pinned to config, extended with GCS_total
# --------------------------------------------------------------------------- #


def _canonical_features(cfg: Config) -> list[str]:
    """Return the 11 feature names in canonical output order (7 vitals + 4 labs).

    GCS_total is inserted at position 6 to match vitals.py's raw-feature
    ordering. Labs follow the ``cfg.labs.features`` key order.
    """
    vitals = list(cfg.vitals.features.keys()) + [GCS_FEATURE_NAME]  # 7
    labs = list(cfg.labs.features.keys())  # 4
    return vitals + labs


def build_stat_feature_names(cfg: Config) -> list[str]:
    """Return the 66 stat column names in canonical output order.

    Order::

        feature_0_mean, feature_0_std, ..., feature_0_count,
        feature_1_mean, ...,
        feature_10_count
    """
    features = _canonical_features(cfg)
    return [f"{feat}_{stat}" for feat in features for stat in STATS_ORDER]


def build_all_feature_names(cfg: Config) -> list[str]:
    """Return every feature column name emitted by ``extract_aggregates``.

    Length 68: the 66 stat columns followed by the two static features
    (:data:`STATIC_FEATURE_COLS`). This is the canonical order every
    downstream consumer (RF / LogReg / XGBoost notebooks, the manifest's
    ``feature_names_aggregates`` field) must use when indexing by
    position.
    """
    return build_stat_feature_names(cfg) + list(STATIC_FEATURE_COLS)


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #


def extract_aggregates(
    vitals_df: pd.DataFrame,
    labs_df: pd.DataFrame,
    cohort: pd.DataFrame,
    cfg: Config,
) -> AggregatesExtractionResult:
    """Build the 69-column baseline feature matrix from raw CSVs.

    Args:
        vitals_df: raw vitals frame (``stay_id``, ``vital_name``,
            ``minutes_from_admission``, ``valuenum``, …). Same input
            ``vitals.py`` consumes.
        labs_df: raw labs frame (``stay_id``, ``lab_name``,
            ``minutes_from_admission``, ``valuenum``, …). Same input
            ``labs.py`` consumes.
        cohort: post-integrity cohort DataFrame with ``stay_id``,
            ``split``, ``label``, ``window_start``, ``window_end``.
        cfg: validated :class:`~sepsis_features.config.Config`.

    Returns:
        :class:`AggregatesExtractionResult`.

    Raises:
        ValueError: if any feature has zero usable training-split
            observations (no fallback mean would be defined).
        AssertionError: if the output row count or ``stay_id`` ordering
            doesn't match the input cohort.
    """
    features = _canonical_features(cfg)

    # Build a single long-format table with all 11 features unified.
    long = _build_long_format(vitals_df, labs_df, cohort, cfg)

    # Per-stay per-feature stats, pivoted to the canonical wide layout.
    wide = _compute_stats_wide(long, cohort, features)

    # Imputation stats: training-split means of each imputable stat.
    train_ids = get_train_stay_ids(cohort)
    imputation_stats = _compute_imputation_stats(wide, train_ids, features)

    # Apply imputation (counts stay as-is; other stats fillna from train).
    _apply_imputation_in_place(wide, imputation_stats, features)

    # Assemble the final DataFrame: stay_id + label + split + 66 stats
    # + age + gender_M (see module docstring).
    cohort_ids = cohort[STAY_ID_COL].astype("int64").to_numpy()
    out = pd.DataFrame(
        {
            STAY_ID_COL: cohort_ids,
            LABEL_COL: cohort[LABEL_COL].astype("int64").to_numpy(),
            SPLIT_COL: cohort[SPLIT_COL].astype("string").to_numpy(),
        }
    )
    stat_cols = build_stat_feature_names(cfg)
    for col in stat_cols:
        out[col] = wide[col].to_numpy()

    # Static features. These are asserted non-null + in-domain by the
    # cohort integrity checks (check_age_present_and_valid,
    # check_gender_valid), but we re-assert here so a cohort that
    # skipped the integrity gate cannot silently smuggle NaN / 'U' into
    # the training matrix.
    age_values = _extract_age(cohort)
    gender_m_values = _extract_gender_m(cohort)
    out["age"] = age_values
    out["gender_M"] = gender_m_values

    feature_names = stat_cols + list(STATIC_FEATURE_COLS)

    # Row-alignment contract.
    assert len(out) == len(cohort), (
        f"aggregates row count {len(out)} != cohort row count {len(cohort)}"
    )
    assert out[STAY_ID_COL].tolist() == cohort_ids.tolist(), (
        "aggregates stay_id order does not match cohort; row-alignment broken"
    )
    assert list(out.columns) == [STAY_ID_COL, LABEL_COL, SPLIT_COL] + feature_names

    return AggregatesExtractionResult(
        features=out,
        feature_names=feature_names,
        imputation_stats=imputation_stats,
    )


def _extract_age(cohort: pd.DataFrame) -> np.ndarray:
    """Return ``cohort["age"]`` as int64 after a strict non-null check.

    Raises:
        ValueError: if the column is missing, has any nulls, or has any
            value outside ``[18, 120]``. This mirrors
            :func:`sepsis_features.cohort.check_age_present_and_valid`
            so a cohort that reaches the extractor without having passed
            the integrity gate still fails loudly here rather than
            silently writing NaN to the feature matrix.
    """
    if AGE_COL not in cohort.columns:
        raise ValueError(
            f"cohort is missing required column {AGE_COL!r}; found: {sorted(cohort.columns)}"
        )
    ages = cohort[AGE_COL]
    n_null = int(ages.isna().sum())
    if n_null:
        raise ValueError(f"{n_null} null values in cohort[{AGE_COL!r}]; aggregates.py does not impute static features")
    invalid = ((ages < 18) | (ages > 120)).sum()
    if int(invalid):
        raise ValueError(
            f"{int(invalid)} stays with age ∉ [18, 120]; run cohort integrity checks before extract_aggregates"
        )
    return ages.astype("int64").to_numpy()


def _extract_gender_m(cohort: pd.DataFrame) -> np.ndarray:
    """Binary-encode gender as ``int64`` with strict domain check.

    1 if ``gender == "M"``, 0 if ``gender == "F"``. Anything else raises
    — a silent ``gender == "M"`` comparison against 'Unknown' / NaN
    would map to 0, misrepresenting the stay.
    """
    if GENDER_COL not in cohort.columns:
        raise ValueError(
            f"cohort is missing required column {GENDER_COL!r}; found: {sorted(cohort.columns)}"
        )
    genders = cohort[GENDER_COL]
    n_null = int(genders.isna().sum())
    bad = sorted(set(genders.dropna().unique()) - {"M", "F"})
    if n_null or bad:
        raise ValueError(
            f"cohort[{GENDER_COL!r}] has {n_null} nulls and unexpected values {bad}; "
            "expected values ⊆ {'M', 'F'}"
        )
    return (genders == "M").astype("int64").to_numpy()


# --------------------------------------------------------------------------- #
# Long-format assembly
# --------------------------------------------------------------------------- #


def _build_long_format(
    vitals_df: pd.DataFrame,
    labs_df: pd.DataFrame,
    cohort: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    """Return a unified ``(stay_id, feature, minutes, value)`` long frame.

    - Vitals: outlier drop via ``cfg.vitals.features[...].clip``.
    - GCS: synthesized ``GCS_total`` time series at every timestamp where
      all three components (eye + verbal + motor) are within range.
    - Labs: soft-clip to ``[0, cap]`` per labs.py.
    - Everything is filtered to each stay's window via
      :func:`windowing.filter_to_window`.
    """
    frames: list[pd.DataFrame] = []

    # Vitals: in-window → known-source → outlier drop → rename to canonical.
    v_in = filter_to_window(
        vitals_df, cohort, stay_id_col=STAY_ID_COL, minutes_col=MINUTES_COL
    )

    source_to_canonical = {
        spec.source: name for name, spec in cfg.vitals.features.items()
    }
    non_gcs = v_in[v_in[VITAL_NAME_COL].isin(source_to_canonical.keys())].copy()
    if not non_gcs.empty:
        non_gcs["_feature"] = non_gcs[VITAL_NAME_COL].map(source_to_canonical)
        # Outlier drop: out-of-range → missing (PRD §5.1). Matches vitals.py.
        clip_by_name = {
            name: (float(spec.clip[0]), float(spec.clip[1]))
            for name, spec in cfg.vitals.features.items()
        }
        lo = non_gcs["_feature"].map({k: v[0] for k, v in clip_by_name.items()})
        hi = non_gcs["_feature"].map({k: v[1] for k, v in clip_by_name.items()})
        keep = non_gcs[VALUE_COL].notna() & (non_gcs[VALUE_COL] >= lo) & (
            non_gcs[VALUE_COL] <= hi
        )
        non_gcs = non_gcs.loc[keep, [STAY_ID_COL, "_feature", MINUTES_COL, VALUE_COL]]
        non_gcs = non_gcs.rename(
            columns={"_feature": "feature", MINUTES_COL: "minutes", VALUE_COL: "value"}
        )
        frames.append(non_gcs)

    # GCS_total: synthesized per-timestamp (see _build_gcs_long docstring).
    gcs_long = _build_gcs_long(v_in, cfg)
    if not gcs_long.empty:
        frames.append(gcs_long)

    # Labs: in-window → known-name → drop NaN valuenum → soft-clip to [0, cap].
    l_in = filter_to_window(
        labs_df, cohort, stay_id_col=STAY_ID_COL, minutes_col=MINUTES_COL
    )
    lab_source_to_canonical = {
        spec.source: name for name, spec in cfg.labs.features.items()
    }
    labs = l_in[l_in[LAB_NAME_COL].isin(lab_source_to_canonical.keys())].copy()
    labs = labs.dropna(subset=[VALUE_COL])
    if not labs.empty:
        labs["_feature"] = labs[LAB_NAME_COL].map(lab_source_to_canonical)
        cap_by_name = {
            name: float(spec.cap) for name, spec in cfg.labs.features.items()
        }
        upper = labs["_feature"].map(cap_by_name).astype("float64")
        labs[VALUE_COL] = np.clip(labs[VALUE_COL].astype("float64"), 0.0, upper)
        labs = labs[[STAY_ID_COL, "_feature", MINUTES_COL, VALUE_COL]].rename(
            columns={"_feature": "feature", MINUTES_COL: "minutes", VALUE_COL: "value"}
        )
        frames.append(labs)

    if not frames:
        # Every stay has zero data for everything; return empty long frame.
        return pd.DataFrame(columns=[STAY_ID_COL, "feature", "minutes", "value"])
    long = pd.concat(frames, ignore_index=True)
    long[STAY_ID_COL] = long[STAY_ID_COL].astype("int64")
    long["minutes"] = long["minutes"].astype("int64")
    long["value"] = long["value"].astype("float64")
    return long


def _build_gcs_long(v_in: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Synthesize a ``GCS_total`` time series at each full-triad timestamp.

    For each ``(stay_id, minutes_from_admission)`` group, compute the
    per-component in-range mean (rounded to int per vitals.py convention)
    and sum them *only* if all three components (eye + verbal + motor)
    are present in-range. Timestamps with a missing component yield no
    row — the stay simply has fewer GCS observations, which shows up as
    a lower ``GCS_total_count`` in the aggregates.

    This mirrors vitals.py's per-bin GCS rule but at raw timestamp
    resolution, so the baseline sklearn model sees the statistic across
    every distinct GCS assessment rather than a bin-averaged surrogate.
    """
    comp_sources = {
        comp.source: role for role, comp in cfg.vitals.gcs.components.items()
    }
    gcs = v_in[v_in[VITAL_NAME_COL].isin(comp_sources.keys())].copy()
    if gcs.empty:
        return pd.DataFrame(columns=[STAY_ID_COL, "feature", "minutes", "value"])

    # Drop out-of-range per-component values.
    range_by_source = {
        comp.source: (float(comp.range[0]), float(comp.range[1]))
        for comp in cfg.vitals.gcs.components.values()
    }
    lo = gcs[VITAL_NAME_COL].map({k: v[0] for k, v in range_by_source.items()})
    hi = gcs[VITAL_NAME_COL].map({k: v[1] for k, v in range_by_source.items()})
    keep = gcs[VALUE_COL].notna() & (gcs[VALUE_COL] >= lo) & (gcs[VALUE_COL] <= hi)
    gcs = gcs.loc[keep].copy()
    if gcs.empty:
        return pd.DataFrame(columns=[STAY_ID_COL, "feature", "minutes", "value"])

    gcs["_role"] = gcs[VITAL_NAME_COL].map(comp_sources)  # 'GCS_eye' / 'GCS_verbal' / 'GCS_motor'
    wide = gcs.pivot_table(
        index=[STAY_ID_COL, MINUTES_COL],
        columns="_role",
        values=VALUE_COL,
        aggfunc="mean",
    )
    required_roles = list(cfg.vitals.gcs.components.keys())
    missing_any = wide[required_roles].isna().any(axis=1)
    wide = wide.loc[~missing_any]
    if wide.empty:
        return pd.DataFrame(columns=[STAY_ID_COL, "feature", "minutes", "value"])

    # Round each component before summing (matches vitals.py).
    gcs_total = wide[required_roles].round().sum(axis=1)
    out = gcs_total.reset_index().rename(columns={0: "value", MINUTES_COL: "minutes"})
    out.columns = [STAY_ID_COL, "minutes", "value"]
    out["feature"] = GCS_FEATURE_NAME
    return out[[STAY_ID_COL, "feature", "minutes", "value"]]


# --------------------------------------------------------------------------- #
# Per-stay aggregation
# --------------------------------------------------------------------------- #


def _compute_stats_wide(
    long: pd.DataFrame,
    cohort: pd.DataFrame,
    features: list[str],
) -> pd.DataFrame:
    """Pivot the long frame to a ``(N, 66)`` DataFrame indexed by ``stay_id``.

    For each (stay, feature), compute mean, std (ddof=1 with NaN→0 for
    n=1), min, max, last (most recent by ``minutes``), and count.
    Stays missing from a feature's groupby output contribute NaN for the
    five imputable stats and 0 for count.
    """
    cohort_ids = cohort[STAY_ID_COL].astype("int64").to_numpy()
    wide = pd.DataFrame(index=pd.Index(cohort_ids, name=STAY_ID_COL))

    for feat in features:
        sub = long[long["feature"] == feat]
        if sub.empty:
            feat_stats = pd.DataFrame(
                index=pd.Index([], dtype="int64", name=STAY_ID_COL),
                columns=list(STATS_ORDER),
            )
        else:
            # Sort so groupby().last() picks the chronologically latest value.
            # mergesort is stable, preserving relative order for rows sharing
            # the same minute.
            sub = sub.sort_values([STAY_ID_COL, "minutes"], kind="mergesort")
            grouped = sub.groupby(STAY_ID_COL)["value"]
            feat_stats = pd.DataFrame(
                {
                    "mean": grouped.mean(),
                    # std ddof=1 returns NaN for n=1; fillna(0) is the user-
                    # specified "stable default for single-observation stays."
                    "std": grouped.std(ddof=1).fillna(0.0),
                    "min": grouped.min(),
                    "max": grouped.max(),
                    "last": grouped.last(),
                    "count": grouped.count(),
                }
            )
        feat_stats = feat_stats.reindex(cohort_ids)
        for stat in STATS_ORDER:
            wide[f"{feat}_{stat}"] = feat_stats[stat].to_numpy()

    # Count columns: NaN (from reindex of missing stays) → 0 int64.
    for feat in features:
        count_col = f"{feat}_count"
        wide[count_col] = wide[count_col].fillna(0).astype("int64")

    return wide


# --------------------------------------------------------------------------- #
# Imputation stats — training-split only
# --------------------------------------------------------------------------- #


def _compute_imputation_stats(
    wide: pd.DataFrame,
    train_ids: set[int],
    features: list[str],
) -> dict[str, float]:
    """Compute per-(feature, imputable-stat) training means.

    For each feature we subset to the training stays that actually had
    ≥1 observation, then take the mean of each imputable stat across
    that subset. Training stays with count=0 are excluded so the
    imputation mean isn't dragged toward whatever value happens to be
    in the "missing" cell (which is itself NaN before imputation).

    Raises:
        ValueError: if a feature has zero training stays with ≥1
            observation (the fallback would be NaN and every no-obs
            stay would get NaN silently).
    """
    train_mask = wide.index.isin(train_ids)
    train_wide = wide.loc[train_mask]

    stats: dict[str, float] = {}
    for feat in features:
        count_col = f"{feat}_count"
        with_obs = train_wide.loc[train_wide[count_col] > 0]
        if with_obs.empty:
            raise ValueError(
                f"feature {feat!r} has zero observations across every "
                "training stay; cannot compute baseline aggregate "
                "imputation means. Either loosen the outlier clip range "
                "(vitals) / soft cap (labs) or investigate upstream data."
            )
        for stat in IMPUTABLE_STATS:
            col = f"{feat}_{stat}"
            mean = float(with_obs[col].mean())
            # with_obs filters on count>0, so these stats are all finite
            # (std may be 0 for singleton stays but not NaN thanks to
            # the earlier fillna(0) in _compute_stats_wide).
            assert np.isfinite(mean), f"non-finite mean for {col!r}"
            stats[col] = mean
    return stats


def _apply_imputation_in_place(
    wide: pd.DataFrame,
    imputation_stats: dict[str, float],
    features: list[str],
) -> None:
    """Fill NaN in the five imputable stat columns per feature.

    ``_count`` columns are already finite 0/positive integers after
    :func:`_compute_stats_wide`; they are never imputed.
    """
    for feat in features:
        for stat in IMPUTABLE_STATS:
            col = f"{feat}_{stat}"
            wide[col] = wide[col].fillna(imputation_stats[col]).astype("float64")


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #


def save_aggregates_outputs(
    result: AggregatesExtractionResult, processed_dir: Path
) -> dict[str, Path]:
    """Persist the baseline artifacts under ``processed_dir / "baseline"``.

    Writes::

        baseline/aggregates.parquet
        baseline/imputation_stats_aggregates.json
    """
    processed_dir = Path(processed_dir)
    baseline_dir = processed_dir / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "aggregates": baseline_dir / "aggregates.parquet",
        "imputation_stats": baseline_dir / "imputation_stats_aggregates.json",
    }
    write_parquet(result.features, paths["aggregates"])
    write_json(result.imputation_stats, paths["imputation_stats"])
    return paths
