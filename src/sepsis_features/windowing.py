"""Per-stay windowing primitives used by vitals, labs, and radiology.

Everything in this module operates on the cohort's ``window_start`` and
``window_end`` columns plus the ``minutes_from_admission`` field that every
event table carries (PRD §3). It is pure computation — no I/O, no config —
so unit tests can drive it with tiny DataFrames.

Three primitives, called in this order by every extractor
---------------------------------------------------------

1. :func:`compute_true_length` — per-stay true bin count, indexed by
   ``stay_id``. Used by vitals to size its padded tensor slot and by the
   manifest's ``lengths.pt``.

2. :func:`filter_to_window` — defensive drop of events whose
   ``minutes_from_admission`` exceeds their stay's window duration. Per
   PRD §6.1 the upstream SQL re-exports are *supposed* to be in-window,
   but we do not assume that — an off-by-one in Tarun's SQL must not
   become label leakage here.

3. :func:`assign_time_bins` — attach a ``bin`` column to the long-format
   events: ``min(minutes_from_admission // bin_minutes, true_length − 1)``
   per PRD §5.1. Only vitals binning uses this; labs take
   last-value-in-window directly and radiology concatenates reports.

Clinical note:
    ``true_length`` is always an integer in ``[3, 21]`` post-integrity-check
    (PRD §6.1). The ``padded to 21`` convention of the vitals tensor is
    entirely a downstream concern; this module only computes the *true*
    length. Padding lives in :mod:`sepsis_features.vitals`.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

DEFAULT_BIN_MINUTES: int = 60
STAY_ID_COL: str = "stay_id"
MINUTES_COL: str = "minutes_from_admission"
WINDOW_START_COL: str = "window_start"
WINDOW_END_COL: str = "window_end"
BIN_COL: str = "bin"


def _window_duration_minutes(cohort: pd.DataFrame) -> pd.Series:
    """Per-stay window duration in minutes (float), indexed by stay_id."""
    dur_min = (cohort[WINDOW_END_COL] - cohort[WINDOW_START_COL]).dt.total_seconds() / 60.0
    return pd.Series(dur_min.values, index=cohort[STAY_ID_COL].astype("int64").values, name="window_minutes")


def compute_true_length(cohort: pd.DataFrame, bin_minutes: int = DEFAULT_BIN_MINUTES) -> pd.Series:
    """Per-stay number of true bins ``= ceil((window_end − window_start) / bin_minutes)``.

    Args:
        cohort: DataFrame with parsed-datetime ``window_start`` / ``window_end``
            and an int ``stay_id`` column.
        bin_minutes: bin size. Defaults to 60 (1-hour bins per PRD §5.1).

    Returns:
        ``pd.Series`` of int64 true-bin counts, indexed by ``stay_id``. For
        the regenerated cohort values will be in ``[3, 21]`` (PRD §6.1).

    Raises:
        ValueError: if ``cohort`` has duplicate ``stay_id`` rows. The
            integrity check catches this upstream; we re-check cheaply
            because duplicates would silently corrupt the downstream
            ``stay_id → true_length`` lookup.
    """
    if cohort[STAY_ID_COL].duplicated().any():
        raise ValueError(
            "cohort has duplicate stay_id rows; run cohort_integrity_check.py first"
        )
    dur_min = _window_duration_minutes(cohort)
    return np.ceil(dur_min / bin_minutes).astype("int64").rename("true_length")


def filter_to_window(
    events: pd.DataFrame,
    cohort: pd.DataFrame,
    *,
    stay_id_col: str = STAY_ID_COL,
    minutes_col: str = MINUTES_COL,
) -> pd.DataFrame:
    """Drop events beyond-window, with NaN/negative minutes, or unknown stay_ids.

    An event is kept iff:
        - its ``stay_id`` appears in ``cohort`` (otherwise it cannot be
          mapped to a window);
        - ``minutes_from_admission`` is non-null and ≥ 0;
        - ``minutes_from_admission`` ≤ the stay's window duration in minutes
          (inclusive of the upper bound — PRD §5.2 semantics).

    Clinical note:
        The upper-bound filter is what prevents post-onset vitals/labs from
        leaking into the feature set when the upstream re-export isn't
        strictly windowed. Do not relax the inequality.
    """
    dur = _window_duration_minutes(cohort)
    out = events.copy()
    mapped = out[stay_id_col].astype("int64").map(dur)
    minutes = pd.to_numeric(out[minutes_col], errors="coerce")

    keep = mapped.notna() & minutes.notna() & (minutes >= 0) & (minutes <= mapped)
    dropped = len(out) - int(keep.sum())
    if dropped:
        log.debug("filter_to_window dropped %d/%d events", dropped, len(out))
    return out.loc[keep.values].reset_index(drop=True)


def assign_time_bins(
    events: pd.DataFrame,
    cohort: pd.DataFrame,
    *,
    bin_minutes: int = DEFAULT_BIN_MINUTES,
    stay_id_col: str = STAY_ID_COL,
    minutes_col: str = MINUTES_COL,
) -> pd.DataFrame:
    """Add a ``bin`` column (int64) to long-format events per PRD §5.1.

    Formula::

        bin = min(minutes_from_admission // bin_minutes, true_length − 1)

    Events with an unknown ``stay_id`` or a null ``minutes_from_admission``
    are dropped (same semantics as :func:`filter_to_window` for those
    defects), because there is no well-defined bin for them. Events with
    ``minutes_from_admission`` beyond the window are **not** dropped here;
    they are clamped to the last bin. Call :func:`filter_to_window` first
    if out-of-window events must be dropped rather than clamped.

    Args:
        events: LONG-format event DataFrame with ``stay_id_col`` + ``minutes_col``.
        cohort: cohort DataFrame.
        bin_minutes: bin size; defaults to 60 (PRD §5.1).
        stay_id_col, minutes_col: column name overrides (the fixture uses
            the PRD defaults, so rarely needed).

    Returns:
        A new DataFrame — a copy of ``events`` restricted to rows with
        known stay_id and non-null minutes, with an added int64 ``bin``
        column in ``[0, true_length − 1]``.

    Raises:
        KeyError: if a required column is missing from ``events``.
    """
    for col in (stay_id_col, minutes_col):
        if col not in events.columns:
            raise KeyError(f"events missing required column {col!r}")

    true_length = compute_true_length(cohort, bin_minutes=bin_minutes)
    out = events.copy()

    stay_ids = out[stay_id_col].astype("int64")
    tl_mapped = stay_ids.map(true_length)
    minutes = pd.to_numeric(out[minutes_col], errors="coerce")

    keep = tl_mapped.notna() & minutes.notna()
    out = out.loc[keep.values].copy()
    tl_mapped = tl_mapped.loc[keep.values].astype("int64").to_numpy()
    minutes = minutes.loc[keep.values].astype("int64").to_numpy()

    raw_bin = minutes // bin_minutes
    bin_values = np.minimum(raw_bin, tl_mapped - 1)
    bin_values = np.clip(bin_values, 0, None)
    out[BIN_COL] = bin_values.astype("int64")
    return out.reset_index(drop=True)
