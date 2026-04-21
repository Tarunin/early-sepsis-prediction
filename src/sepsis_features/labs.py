"""Labs feature extraction — one fixed-size vector per stay.

Input:  ``labs_raw.csv`` schema ``(subject_id, stay_id, charttime,
        minutes_from_admission, itemid, lab_name, valuenum)`` (PRD §3),
        plus the post-integrity cohort.

Output: a 9-column ``labs/features.parquet`` DataFrame, one row per cohort
        stay (row i corresponds to ``cohort.iloc[i]``)::

            stay_id, Lactate, WBC, Creatinine, Platelets,
            Lactate_miss, WBC_miss, Creatinine_miss, Platelets_miss

Pipeline (PRD §5.2)
-------------------

0. **Strict in-window filter** via :func:`windowing.filter_to_window`.
   Redundant with the upstream SQL per PRD §6.1 but the cost of a silent
   off-by-one is post-onset lab leakage, so we keep it.
1. **Soft-cap, don't drop.** Lab outliers are *biologically real* in this
   population (severe shock → lactate 30+, AKI → creatinine 20+). Clip
   ``valuenum`` to the config cap (``cfg.labs.features[...].cap``) rather
   than treating out-of-range as missing. This is the key divergence from
   vitals: vital outliers are monitor artifacts (HR=770), so we drop them.
2. **Last value in window** per ``(stay_id, lab_name)``. Sort by
   ``minutes_from_admission`` (and ``charttime`` as a tiebreaker) ascending;
   the last row of each group is the most recent reading in the window.
3. **Informative missingness, no exclusions.** Stays with zero labs in the
   window keep their row in the output. The 4 value channels are filled
   with the training-split mean; the 4 miss channels = 1. Per
   ``.cursorrules`` "informative missingness is data, not dirt" — the
   April 2026 regen has 25% of stays with no labs at all, concentrated
   among short-stay rapid-onset cases.
4. **Imputation statistics are computed once** from
   :func:`splits.get_train_stay_ids` only. Never a local
   ``cohort[cohort.split == "train"]`` filter — see ``.cursorrules``.
5. **Row alignment**: the output DataFrame's ``stay_id`` column equals
   ``cohort["stay_id"]`` element-for-element. Asserted at the end of
   :func:`extract_labs` so a regression here fails loudly rather than
   corrupting downstream tensor indexing.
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
# Constants (kept local; see vitals.py for the same pattern)
# --------------------------------------------------------------------------- #

STAY_ID_COL: str = "stay_id"
LAB_NAME_COL: str = "lab_name"
VALUE_COL: str = "valuenum"
MINUTES_COL: str = "minutes_from_admission"
CHARTTIME_COL: str = "charttime"
MISS_SUFFIX: str = "_miss"


# --------------------------------------------------------------------------- #
# Public result type
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LabsExtractionResult:
    """Output of :func:`extract_labs`.

    Attributes:
        features: DataFrame with exactly ``1 + 2 * len(cfg.labs.features)``
            columns — ``stay_id`` first, then the lab value columns (canonical
            config order), then the matching ``{lab}_miss`` columns. One row
            per cohort stay, in cohort order.
        feature_names: length-8 list of the value + miss column names (no
            ``stay_id``). Matches the non-stay-id columns of ``features``.
        imputation_stats: ``{lab_name: train_mean}`` — the single source of
            truth for imputed values, applied across train/val/test.
    """

    features: pd.DataFrame
    feature_names: list[str]
    imputation_stats: dict[str, float]


# --------------------------------------------------------------------------- #
# Feature naming
# --------------------------------------------------------------------------- #


def build_lab_feature_names(cfg: Config) -> list[str]:
    """Return the 8 non-``stay_id`` column names in output order.

    4 value columns (canonical config order) followed by 4 ``_miss`` columns
    in the same order, so column index mapping is predictable::

        values  = feature_names[0:4]
        misses  = feature_names[4:8]
    """
    values = list(cfg.labs.features.keys())
    misses = [f"{name}{MISS_SUFFIX}" for name in values]
    return values + misses


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #


def extract_labs(
    labs_df: pd.DataFrame,
    cohort: pd.DataFrame,
    cfg: Config,
) -> LabsExtractionResult:
    """Build the per-stay labs feature row per PRD §5.2.

    Args:
        labs_df: long-format raw labs frame (``stay_id``, ``lab_name``,
            ``minutes_from_admission``, ``charttime``, ``valuenum``).
        cohort: post-integrity cohort DataFrame with ``stay_id``, ``split``,
            ``window_start``, ``window_end`` columns.
        cfg: validated :class:`~sepsis_features.config.Config`.

    Returns:
        :class:`LabsExtractionResult`.

    Raises:
        ValueError: if any lab has zero usable training-split observations
            (there'd be no training mean to fall back to, which would
            silently leak NaN through the pipeline).
        AssertionError: if the final row count or ``stay_id`` ordering
            doesn't match the input cohort. This is the row-alignment
            contract manifest.py will rely on.
    """
    value_names = list(cfg.labs.features.keys())  # ["Lactate", "WBC", "Creatinine", "Platelets"]
    miss_names = [f"{n}{MISS_SUFFIX}" for n in value_names]
    source_to_canonical = {spec.source: name for name, spec in cfg.labs.features.items()}

    # Step 0: strict in-window filter.
    filtered = filter_to_window(
        labs_df,
        cohort,
        stay_id_col=STAY_ID_COL,
        minutes_col=MINUTES_COL,
    )

    # Step 0b: filter to tracked lab names. Zero-row stays pass through to
    # the end and get fully imputed.
    filtered = filtered[filtered[LAB_NAME_COL].isin(source_to_canonical.keys())].copy()
    filtered["_canonical"] = filtered[LAB_NAME_COL].map(source_to_canonical)

    # Step 1: soft-cap. Drop NaN valuenum first (can't clip NaN), then clip
    # each row's valuenum to ``[0, cap_for_this_lab]``. The lower bound of
    # 0 is a defensive floor — labs are physically non-negative, so any
    # future data corruption producing e.g. Lactate = -5 is silently
    # snapped to 0 rather than passed through to the model as a negative
    # outlier. This is implementation detail rather than a PRD change.
    filtered = filtered.dropna(subset=[VALUE_COL]).copy()
    cap_by_lab = {name: float(spec.cap) for name, spec in cfg.labs.features.items()}
    upper_series = filtered["_canonical"].map(cap_by_lab).astype("float64")
    filtered[VALUE_COL] = np.clip(
        filtered[VALUE_COL].astype("float64"), 0.0, upper_series
    )

    # Step 2: last value per (stay_id, canonical lab). Sort ascending by
    # minutes_from_admission, then charttime as a tiebreaker. groupby.tail(1)
    # returns the last row per group, which is the most recent reading.
    sort_cols = [STAY_ID_COL, "_canonical", MINUTES_COL]
    if CHARTTIME_COL in filtered.columns:
        sort_cols.append(CHARTTIME_COL)
    filtered = filtered.sort_values(sort_cols, kind="mergesort")
    last = filtered.groupby([STAY_ID_COL, "_canonical"], as_index=False).tail(1)

    # Pivot to wide: rows = stay_id, cols = canonical lab names.
    wide = last.pivot(
        index=STAY_ID_COL, columns="_canonical", values=VALUE_COL
    ).reindex(columns=value_names)

    # Reindex to the full cohort order — stays with zero labs become
    # all-NaN rows, which is exactly the "informative missingness" path.
    cohort_ids = cohort[STAY_ID_COL].astype("int64")
    wide = wide.reindex(cohort_ids.to_numpy())

    # Missingness is captured BEFORE imputation.
    miss = wide.isna().astype("float64")
    miss.columns = miss_names

    # Step 4: imputation stats from training split only.
    train_ids = get_train_stay_ids(cohort)
    imputation_stats = _compute_imputation_stats(wide, train_ids, value_names)

    # Apply train-mean fallback to every NaN cell.
    imputed = wide.fillna(imputation_stats)

    # Assemble the output DataFrame in the user-specified column order.
    out = pd.DataFrame({STAY_ID_COL: cohort_ids.to_numpy(dtype="int64")})
    for name in value_names:
        out[name] = imputed[name].to_numpy(dtype="float64")
    for name in miss_names:
        out[name] = miss[name].to_numpy(dtype="float64")

    # Row-alignment contract (PRD §5.2, step 5 in the docstring).
    assert len(out) == len(cohort), (
        f"labs row count {len(out)} != cohort row count {len(cohort)}; "
        "row-alignment contract broken"
    )
    assert out[STAY_ID_COL].tolist() == cohort_ids.tolist(), (
        "labs stay_id order does not match cohort stay_id order; "
        "row-alignment contract broken (would silently corrupt tensor indexing)"
    )

    feature_names = value_names + miss_names
    return LabsExtractionResult(
        features=out,
        feature_names=feature_names,
        imputation_stats=imputation_stats,
    )


# --------------------------------------------------------------------------- #
# Imputation stats — training-split only
# --------------------------------------------------------------------------- #


def _compute_imputation_stats(
    wide: pd.DataFrame,
    train_ids: set[int],
    value_names: list[str],
) -> dict[str, float]:
    """Compute one train mean per lab (NaN-aware).

    Reads the ``wide`` DataFrame's index (which is cohort ``stay_id`` order)
    intersected with ``train_ids``. This is the **only** aggregation over
    training stays in the labs pipeline — the governance test monkeypatches
    :func:`splits.get_train_stay_ids` and checks that changing it changes
    the output here.
    """
    train_rows = wide.index.isin(train_ids)
    train_wide = wide.loc[train_rows]

    stats: dict[str, float] = {}
    for name in value_names:
        mean = train_wide[name].mean(skipna=True)
        if not np.isfinite(mean):
            raise ValueError(
                f"lab {name!r} has zero observations in the training split; "
                "cannot compute a fallback mean. Either loosen the soft cap "
                "or investigate upstream data."
            )
        stats[name] = float(mean)
    return stats


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #


def save_labs_outputs(
    result: LabsExtractionResult, processed_dir: Path
) -> dict[str, Path]:
    """Persist the labs artifacts. Mirrors :func:`vitals.save_vitals_outputs`.

    Writes two files under ``processed_dir / "labs"``::

        labs/features.parquet             — 9 columns, N rows
        labs/imputation_stats_labs.json   — {lab: train_mean}

    Returns ``{logical_name: absolute_path}`` so the Phase 4 CLI script
    can log what it wrote.
    """
    processed_dir = Path(processed_dir)
    labs_dir = processed_dir / "labs"
    labs_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "labs_features": labs_dir / "features.parquet",
        "imputation_stats": labs_dir / "imputation_stats_labs.json",
    }
    write_parquet(result.features, paths["labs_features"])
    write_json(result.imputation_stats, paths["imputation_stats"])
    return paths
