"""Vitals tensor extraction — the most intricate module in the pipeline.

Input:  ``vitals_raw.csv`` schema ``(stay_id, charttime, minutes_from_admission,
        itemid, vital_name, valuenum)`` (PRD §3), plus the post-integrity
        cohort.

Output: a padded ``(N, 21, 20)`` float32 tensor plus ``lengths`` per PRD §5.1.

The 20 per-bin features are laid out in exactly this order, matching the
user-approved contract written to ``feature_names.json``::

    idx  0–6 : HR, RR, SpO2, MAP, SBP, Temp_F, GCS_total         (7 raw)
    idx  7–9 : HR_delta, RR_delta, SpO2_delta                    (3 delta)
    idx 10–16: HR_miss, RR_miss, SpO2_miss, MAP_miss, SBP_miss,
               Temp_F_miss, GCS_miss                             (7 raw-miss)
    idx 17–19: HR_delta_miss, RR_delta_miss, SpO2_delta_miss     (3 delta-miss)

Pipeline (PRD §5.1 + the defense-in-depth step 0 added in this PR)
------------------------------------------------------------------

0. Strict window filter via :func:`windowing.filter_to_window` — drop any
   event whose ``minutes_from_admission`` is outside its stay's window. This
   is redundant with the upstream SQL per PRD §6.1 but the cost of a silent
   off-by-one here is post-onset feature leakage, so we keep it.
1. Per-``vital_name`` outlier removal using the clip ranges in
   ``cfg.vitals.features[...].clip``. Out-of-range values are treated as
   missing (PRD §5.1 "Outlier handling"), not clipped to the boundary.
2. **No vitals exclusion.** Stays with zero tracked vitals rows are kept and
   get a fully-imputed tensor (raw channels = train mean, deltas = 0, miss
   channels = 1 across every real bin). Per PRD §5.1 and the "informative
   missingness" rule in ``.cursorrules``, dropping them would silently bias
   evaluation — they're 66.5% sepsis-positive on the April 2026 regen, and
   their missingness correlates with rapid-onset cases.
3. Assign 1-hour bins via :func:`windowing.assign_time_bins` (clamps any
   beyond-window survivors to the last bin — but step 0 already dropped them).
4. Per-bin aggregation:
     - Non-GCS: ``(stay_id, vital_name, bin) → mean(valuenum)``.
     - GCS: per-component mean, round to int, then ``GCS_total = eye + verbal
       + motor`` only if **all three** components have at least one reading
       in the bin; otherwise NaN.
5. Assemble a per-stay ``(true_length, 7)`` raw-value matrix with NaN for
   missing bins.
6. Record ``orig_miss`` (the missingness mask *before* imputation) because
   that's what the model sees on the miss-indicator channels.
7. **Imputation statistics are computed exactly once** using
   :func:`splits.get_train_stay_ids`. Never from a locally-computed training
   subset. The same per-feature mean is used for val and test stays — if we
   recomputed per split, val/test would leak through the imputation channel.
   This is the load-bearing test of ``.cursorrules``.
8. Per-stay forward-fill within ``true_length``, then leading-NaN fallback
   to the train mean.
9. Deltas for HR / RR / SpO2: ``delta[0] = 0``, ``delta[t] = x[t] − x[t−1]``
   post-imputation. Delta missingness: ``delta_miss[t] = 1`` iff either
   operand (``x[t]`` or ``x[t−1]`` for ``t ≥ 1``) was originally missing.
10. Assemble the ``(true_length, 20)`` matrix with the index layout above,
    then right-pad with zeros to ``(max_bins=21, 20)``. **Pad bins are
    all-zero on every channel, including miss indicators**, so that
    "no data yet / after sequence end" is distinguished from
    "data missing at a real timestep" purely by ``lengths.pt``.

Clinical note:
    ``orig_miss`` is what the downstream model consumes for uncertainty
    weighting. Do not replace it with the post-forward-fill mask, or the
    model loses the signal that "this value was imputed."
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import torch

from sepsis_features.config import Config
from sepsis_features.io_utils import save_tensor, write_json, write_parquet
from sepsis_features.splits import get_train_stay_ids
from sepsis_features.windowing import (
    assign_time_bins,
    compute_true_length,
    filter_to_window,
)

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Column-name constants — kept here (not imported from windowing) so that a
# grep for "stay_id" in vitals.py lands on the definition that governs this
# module's data contract.
# --------------------------------------------------------------------------- #

STAY_ID_COL: str = "stay_id"
VITAL_NAME_COL: str = "vital_name"
MINUTES_COL: str = "minutes_from_admission"
VALUE_COL: str = "valuenum"
BIN_COL: str = "bin"

# Index layout for the 20-dim per-bin vector. Also stored in feature_names.json.
N_RAW: int = 7
N_DELTA: int = 3
N_FEATURES: int = 20
RAW_SLICE = slice(0, 7)
DELTA_SLICE = slice(7, 10)
RAW_MISS_SLICE = slice(10, 17)
DELTA_MISS_SLICE = slice(17, 20)


# --------------------------------------------------------------------------- #
# Public result type
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class VitalsExtractionResult:
    """Everything the Phase 4 script ``03_extract_vitals.py`` needs to persist.

    No ``excluded`` field: per PRD §5.1 + ``.cursorrules`` "informative
    missingness is data, not dirt," this module never excludes a stay.
    Every cohort row produces a tensor slot. The only exclusion list in
    the pipeline is ``excluded_stays.parquet`` emitted by the cohort
    integrity step (and it only covers structural violations like
    ``window_too_short``).

    Attributes:
        features: ``(N, max_bins, 20)`` float32 tensor. ``N`` equals the
            length of the input cohort; rows are aligned to ``stay_ids``.
        lengths: ``(N,)`` int64 tensor of per-stay true bin counts in
            ``[3, max_bins]``.
        stay_ids: length-N list of stay_ids in the same order as the input
            cohort's ``stay_id`` column. This is the canonical row ordering
            that :mod:`sepsis_features.manifest` will assert against
            ``cohort_clean.parquet``.
        feature_names: length-20 list in the index order documented in
            this module's docstring.
        imputation_stats: ``{raw_feature_name: train_mean}`` for each of
            the 7 raw features. The *only* imputation values used for val
            and test — PRD §5.1 + ``.cursorrules``.
    """

    features: torch.Tensor
    lengths: torch.Tensor
    stay_ids: list[int]
    feature_names: list[str]
    imputation_stats: dict[str, float]


# --------------------------------------------------------------------------- #
# Feature naming — the canonical 20-slot contract
# --------------------------------------------------------------------------- #


def build_feature_names(cfg: Config) -> list[str]:
    """Return the 20-slot feature name list in the exact downstream order.

    The raw-miss name for GCS is deliberately ``GCS_miss`` (not
    ``GCS_total_miss``) to match the cross-team naming convention the
    modeling code uses. Every other miss name follows the ``{raw}_miss``
    pattern.
    """
    raw_names = list(cfg.vitals.features.keys()) + ["GCS_total"]  # 7
    delta_names = [f"{f}_delta" for f in cfg.vitals.deltas]  # 3
    raw_miss_names = [
        "GCS_miss" if f == "GCS_total" else f"{f}_miss" for f in raw_names
    ]  # 7
    delta_miss_names = [f"{f}_miss" for f in delta_names]  # 3
    names = raw_names + delta_names + raw_miss_names + delta_miss_names
    assert len(names) == N_FEATURES, f"expected {N_FEATURES} names, got {len(names)}"
    return names


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #


def extract_vitals(
    vitals_df: pd.DataFrame,
    cohort: pd.DataFrame,
    cfg: Config,
) -> VitalsExtractionResult:
    """Build the full ``(N, 21, 20)`` vitals tensor plus lengths and metadata.

    Args:
        vitals_df: long-format raw vitals frame (``stay_id``, ``vital_name``,
            ``minutes_from_admission``, ``valuenum``).
        cohort: post-integrity cohort DataFrame. Must contain ``stay_id``,
            ``split``, ``window_start``, ``window_end`` columns at minimum.
        cfg: validated :class:`~sepsis_features.config.Config`.

    Returns:
        :class:`VitalsExtractionResult`.

    Raises:
        ValueError: if no training stays survive to produce imputation stats
            (this would silently defeat PRD §5.1's training-only rule, so we
            fail loudly instead).
    """
    feature_names = build_feature_names(cfg)
    raw_feature_names = feature_names[RAW_SLICE]  # 7 names

    # Step 0: strict in-window filter.
    filtered = filter_to_window(vitals_df, cohort)

    # Step 0b: strip rows whose `vital_name` is not one we track (unknown
    # ITEMIDs, misnamed features, etc.). Stays that end up with zero rows
    # after this filter are **NOT** excluded — they pass through as
    # fully-imputed tensors (see PRD §5.1 "informative missingness").
    tracked_sources = {spec.source for spec in cfg.vitals.features.values()} | {
        comp.source for comp in cfg.vitals.gcs.components.values()
    }
    filtered = filtered[filtered[VITAL_NAME_COL].isin(tracked_sources)].reset_index(drop=True)

    # Step 1: outlier removal (out-of-range → treated as missing).
    filtered = _remove_outliers(filtered, cfg)

    # Step 3: assign bins on the full cohort.
    binned_events = assign_time_bins(filtered, cohort, bin_minutes=cfg.window.bin_minutes)

    # Step 4a: non-GCS bin aggregation.
    non_gcs_wide = _aggregate_non_gcs(binned_events, cfg)
    # Step 4b: GCS bin aggregation → GCS_total.
    gcs_wide = _aggregate_gcs(binned_events, cfg)

    # Step 5: per-stay raw (true_length, 7) matrices with NaN for missing.
    true_lengths = compute_true_length(cohort, bin_minutes=cfg.window.bin_minutes)
    raw_matrices = _build_raw_matrices(non_gcs_wide, gcs_wide, true_lengths, raw_feature_names)

    # Step 7: imputation stats from training split only. This is the ONLY
    # place training stats are computed in this module.
    train_ids = get_train_stay_ids(cohort)
    imputation_stats = _compute_imputation_stats(
        raw_matrices, train_ids, raw_feature_names
    )

    # Steps 6, 8–10: per-stay forward-fill + impute + deltas + pad.
    delta_indices = [raw_feature_names.index(name) for name in cfg.vitals.deltas]
    stay_id_order = [int(s) for s in cohort[STAY_ID_COL].tolist()]
    padded_per_stay = []
    length_per_stay = []
    for stay_id in stay_id_order:
        tl = int(true_lengths.loc[stay_id])
        per_bin = _build_stay_feature_row(
            raw_matrices[stay_id],
            raw_feature_names=raw_feature_names,
            delta_indices=delta_indices,
            imputation_stats=imputation_stats,
            max_bins=cfg.window.max_bins,
        )
        padded_per_stay.append(per_bin)
        length_per_stay.append(tl)

    features = torch.from_numpy(np.stack(padded_per_stay, axis=0)).to(torch.float32)
    lengths = torch.tensor(length_per_stay, dtype=torch.int64)

    assert features.shape == (
        len(stay_id_order),
        cfg.window.max_bins,
        N_FEATURES,
    ), features.shape

    return VitalsExtractionResult(
        features=features,
        lengths=lengths,
        stay_ids=stay_id_order,
        feature_names=feature_names,
        imputation_stats=imputation_stats,
    )


# --------------------------------------------------------------------------- #
# Step 1: outlier removal
# --------------------------------------------------------------------------- #


def _remove_outliers(events: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Drop rows where ``valuenum`` is outside the per-vital clip range.

    Out-of-range values are treated as missing, not clipped (PRD §5.1).
    GCS components are also validated against their ``range`` to defend
    against entry artifacts.
    """
    clip_by_source: dict[str, tuple[float, float]] = {}
    for spec in cfg.vitals.features.values():
        lo, hi = spec.clip
        clip_by_source[spec.source] = (float(lo), float(hi))
    for comp in cfg.vitals.gcs.components.values():
        lo, hi = comp.range
        clip_by_source[comp.source] = (float(lo), float(hi))

    # Sources in config → keep; anything else was not asked for.
    known = events[VITAL_NAME_COL].isin(clip_by_source.keys())
    events = events[known].copy()

    lo_map = events[VITAL_NAME_COL].map({k: v[0] for k, v in clip_by_source.items()})
    hi_map = events[VITAL_NAME_COL].map({k: v[1] for k, v in clip_by_source.items()})
    keep = events[VALUE_COL].notna() & (events[VALUE_COL] >= lo_map) & (events[VALUE_COL] <= hi_map)
    dropped = int((~keep).sum())
    if dropped:
        log.debug("outlier removal dropped %d vitals rows", dropped)
    return events.loc[keep].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Step 4: per-bin aggregation
# --------------------------------------------------------------------------- #


def _aggregate_non_gcs(events: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Mean ``valuenum`` per ``(stay_id, vital_name, bin)`` for the 6 non-GCS vitals.

    Returns:
        Wide DataFrame with MultiIndex ``(stay_id, bin)`` and one column per
        raw feature name (``HR``, ``RR``, ...). Missing ``(stay, bin, feature)``
        cells are NaN.
    """
    source_to_name = {spec.source: name for name, spec in cfg.vitals.features.items()}
    non_gcs = events[events[VITAL_NAME_COL].isin(source_to_name.keys())]
    if non_gcs.empty:
        # Return an empty wide frame with the expected column order so
        # downstream joins still work.
        return pd.DataFrame(
            columns=list(cfg.vitals.features.keys()),
            index=pd.MultiIndex.from_tuples([], names=[STAY_ID_COL, BIN_COL]),
        )
    agg = (
        non_gcs.groupby([STAY_ID_COL, VITAL_NAME_COL, BIN_COL])[VALUE_COL]
        .mean()
        .reset_index()
    )
    wide = agg.pivot_table(
        index=[STAY_ID_COL, BIN_COL], columns=VITAL_NAME_COL, values=VALUE_COL
    )
    wide = wide.rename(columns=source_to_name)
    # Reindex to the canonical column order (fills missing columns with NaN).
    return wide.reindex(columns=list(cfg.vitals.features.keys()))


def _aggregate_gcs(events: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Assemble GCS_total per bin per PRD §5.1.

    Per-component mean → round to int → sum of 3 components, but only if all
    three components have at least one reading in the bin. Otherwise NaN.
    """
    comp_sources = {spec.source for spec in cfg.vitals.gcs.components.values()}
    gcs = events[events[VITAL_NAME_COL].isin(comp_sources)]
    if gcs.empty:
        return pd.DataFrame(
            columns=["GCS_total"],
            index=pd.MultiIndex.from_tuples([], names=[STAY_ID_COL, BIN_COL]),
        )
    agg = (
        gcs.groupby([STAY_ID_COL, VITAL_NAME_COL, BIN_COL])[VALUE_COL]
        .mean()
        .round()
        .astype("float64")
        .reset_index()
    )
    wide = agg.pivot_table(
        index=[STAY_ID_COL, BIN_COL], columns=VITAL_NAME_COL, values=VALUE_COL
    )
    # GCS_total valid iff all three components present in this bin.
    # skipna=False → the sum is NaN whenever any component is NaN.
    wide["GCS_total"] = wide.sum(axis=1, skipna=False)
    return wide[["GCS_total"]]


# --------------------------------------------------------------------------- #
# Step 5: per-stay raw matrix
# --------------------------------------------------------------------------- #


def _build_raw_matrices(
    non_gcs_wide: pd.DataFrame,
    gcs_wide: pd.DataFrame,
    true_lengths: pd.Series,
    raw_feature_names: list[str],
) -> dict[int, np.ndarray]:
    """Return ``{stay_id: (true_length, 7) float64 with NaN for missing}``.

    We build one dict with every cohort stay as a key (matrices may be
    entirely-NaN, but having a dict entry for every cohort stay makes
    downstream iteration trivial and catches "stay not in cohort" bugs).
    """
    full = non_gcs_wide.join(gcs_wide, how="outer")
    # Reindex columns to canonical order: raw_feature_names is [HR, RR, SpO2,
    # MAP, SBP, Temp_F, GCS_total].
    full = full.reindex(columns=raw_feature_names)

    # Groupby level 0 = stay_id.
    per_stay = {int(sid): sub.droplevel(STAY_ID_COL) for sid, sub in full.groupby(level=0)}

    raw_matrices: dict[int, np.ndarray] = {}
    for stay_id, tl in true_lengths.items():
        stay_id = int(stay_id)
        tl = int(tl)
        mat = np.full((tl, len(raw_feature_names)), np.nan, dtype="float64")
        sub = per_stay.get(stay_id)
        if sub is not None and not sub.empty:
            bin_idx = sub.index.to_numpy()
            values = sub.to_numpy(dtype="float64")
            valid = (bin_idx >= 0) & (bin_idx < tl)
            mat[bin_idx[valid]] = values[valid]
        raw_matrices[stay_id] = mat
    return raw_matrices


# --------------------------------------------------------------------------- #
# Step 7: imputation stats — training-split only
# --------------------------------------------------------------------------- #


def _compute_imputation_stats(
    raw_matrices: Mapping[int, np.ndarray],
    train_ids: set[int],
    raw_feature_names: list[str],
) -> dict[str, float]:
    """Compute one train mean per raw feature (NaN-aware).

    This is the **only** aggregation over training stays in this module and
    the test suite asserts it's invoked with exactly the set from
    :func:`splits.get_train_stay_ids`. If you refactor this to use a local
    filter, ``.cursorrules`` governance test will fail.
    """
    train_matrices = [raw_matrices[sid] for sid in train_ids if sid in raw_matrices]
    if not train_matrices:
        raise ValueError(
            "no training stays with vitals available for imputation stats; "
            "every vitals feature would need to be imputed from an empty set. "
            "Check that `cohort.split == 'train'` has non-empty intersection "
            "with the vitals data."
        )
    stacked = np.concatenate(train_matrices, axis=0)  # (sum_T, 7)
    # nanmean of an all-NaN column raises a RuntimeWarning and returns NaN;
    # we catch the NaN below and re-raise with a clinical message, so the
    # warning is redundant noise.
    import warnings  # local import — only needed in this rare fallback path

    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        means = np.nanmean(stacked, axis=0)

    stats: dict[str, float] = {}
    for name, mean in zip(raw_feature_names, means):
        if not np.isfinite(mean):
            raise ValueError(
                f"feature {name!r} has zero observations in the training split; "
                "cannot compute a fallback mean. Either loosen the outlier "
                "clip range or investigate upstream data."
            )
        stats[name] = float(mean)
    return stats


# --------------------------------------------------------------------------- #
# Steps 8-10: per-stay forward-fill, impute, deltas, missingness, pad
# --------------------------------------------------------------------------- #


def _build_stay_feature_row(
    raw_mat: np.ndarray,
    *,
    raw_feature_names: list[str],
    delta_indices: list[int],
    imputation_stats: dict[str, float],
    max_bins: int,
) -> np.ndarray:
    """Turn one stay's ``(true_length, 7)`` raw matrix into ``(max_bins, 20)``.

    Layout of the returned matrix on the last axis::

        [raw (7) | delta (3) | raw_miss (7) | delta_miss (3)]

    Pad bins at positions ``[true_length:max_bins]`` are all zero — including
    miss indicators. This is load-bearing: the downstream model relies on
    ``lengths.pt`` (not the miss channel) to tell pad-bins from real ones.
    """
    true_length = raw_mat.shape[0]
    assert raw_mat.shape[1] == N_RAW

    # 1. Record orig_miss BEFORE any imputation.
    orig_miss = np.isnan(raw_mat).astype("float32")  # (true_length, 7)

    # 2. Forward-fill within the stay.
    df = pd.DataFrame(raw_mat, columns=raw_feature_names)
    df = df.ffill()

    # 3. Train-mean fallback for any leading NaN.
    for col in raw_feature_names:
        df[col] = df[col].fillna(imputation_stats[col])
    imputed = df.to_numpy(dtype="float32")  # (true_length, 7)
    assert not np.isnan(imputed).any(), "forward-fill + train-mean left NaNs"

    # 4. Deltas on the 3 flagged features.
    deltas = np.zeros((true_length, N_DELTA), dtype="float32")
    for j, idx in enumerate(delta_indices):
        if true_length > 1:
            deltas[1:, j] = imputed[1:, idx] - imputed[:-1, idx]

    # 5. Delta missingness: imputed if either operand was originally missing.
    delta_miss = np.zeros((true_length, N_DELTA), dtype="float32")
    for j, idx in enumerate(delta_indices):
        delta_miss[0, j] = orig_miss[0, idx]
        if true_length > 1:
            delta_miss[1:, j] = np.maximum(orig_miss[1:, idx], orig_miss[:-1, idx])

    # 6. Assemble the (true_length, 20) block.
    per_bin = np.zeros((true_length, N_FEATURES), dtype="float32")
    per_bin[:, RAW_SLICE] = imputed
    per_bin[:, DELTA_SLICE] = deltas
    per_bin[:, RAW_MISS_SLICE] = orig_miss
    per_bin[:, DELTA_MISS_SLICE] = delta_miss

    # 7. Right-pad with zeros to (max_bins, 20). Pad bins are zero on every
    # channel including miss — see module docstring.
    padded = np.zeros((max_bins, N_FEATURES), dtype="float32")
    padded[:true_length] = per_bin
    return padded


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #


def save_vitals_outputs(
    result: VitalsExtractionResult, processed_dir: Path
) -> dict[str, Path]:
    """Persist all :class:`VitalsExtractionResult` artifacts to ``processed_dir``.

    Writes five files under ``processed_dir / "vitals"`` (mirrors the
    subdirectory layout used by labs/, radiology/, baseline/ — see
    PRD §4 for the canonical on-disk tree)::

        vitals/vitals.pt                    — Tensor(N, 21, 20) float32
        vitals/lengths.pt                   — Tensor(N,) int64
        vitals/vitals_stay_ids.parquet      — row-alignment source of truth
        vitals/feature_names.json           — 20-slot ordering
        vitals/imputation_stats_vitals.json — train-split means per feature

    Returns a mapping ``{logical_name: absolute_path}`` so the Phase 4 CLI
    script can log what it wrote. No ``excluded_stays`` file is written —
    per PRD §5.1, the only exclusion list in the pipeline belongs to the
    cohort integrity step (``excluded_stays.parquet`` emitted by
    ``01_build_cohort.py``, covering ``window_too_short`` etc.).
    """
    processed_dir = Path(processed_dir)
    vitals_dir = processed_dir / "vitals"
    vitals_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "vitals_tensor": vitals_dir / "vitals.pt",
        "lengths_tensor": vitals_dir / "lengths.pt",
        "stay_ids_parquet": vitals_dir / "vitals_stay_ids.parquet",
        "feature_names_json": vitals_dir / "feature_names.json",
        "imputation_stats_json": vitals_dir / "imputation_stats_vitals.json",
    }

    save_tensor(result.features, paths["vitals_tensor"])
    save_tensor(result.lengths, paths["lengths_tensor"])
    write_parquet(
        pd.DataFrame({STAY_ID_COL: result.stay_ids}, dtype="int64"),
        paths["stay_ids_parquet"],
    )
    write_json(result.feature_names, paths["feature_names_json"])
    write_json(result.imputation_stats, paths["imputation_stats_json"])
    return paths
