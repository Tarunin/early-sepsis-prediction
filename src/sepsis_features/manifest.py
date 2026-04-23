"""Manifest — the single source of truth for the processed feature directory.

The manifest is the *contract* downstream consumers (Tarun's modeling code,
the Phase 5 Colab notebook, the baseline sklearn trainer) rely on to trust
that row ``i`` of every artifact refers to the same stay.

It answers three questions at a glance:

1. **What's in ``data/processed/``?** A flat mapping of logical names →
   relative paths. Callers don't have to guess directory layout.
2. **Is row-alignment intact?** ``cohort_clean.parquet["stay_id"]`` is
   asserted equal (element-for-element, in order) against::

       vitals_stay_ids.parquet["stay_id"]
       labs/features.parquet["stay_id"]
       radiology/stay_ids.pt
       baseline/aggregates.parquet["stay_id"]

   A mismatch means "row 17 of vitals.pt is a different patient than
   row 17 of labs/features.parquet" — the single class of bug the
   manifest exists to prevent.
3. **What feature-name contracts do the modules advertise?** The 20-slot
   vitals layout, the 8 labs columns, and the 68 aggregate feature
   names (66 stat columns + ``age`` + ``gender_M``) are copied into the
   manifest so consumers can index into tensors / parquets without
   re-reading each module's config.

Two entry points
----------------

- :func:`build_manifest` — runs at the end of the feature-extraction
  pipeline. Performs all validation and returns a populated
  :class:`Manifest`. Raises loudly if anything is wrong.
- :func:`validate_manifest` — pre-flight check for downstream code. Loads
  ``manifest.json`` and **re-validates** against the live artifacts on
  disk, so a corrupted / shuffled parquet since the manifest was last
  written still fails. This is what makes the pipeline usable as a
  contract rather than tribal knowledge.

Clinical note:
    We deliberately do **not** encode the cohort's per-patient metadata
    (labels, splits) in the manifest itself — that would duplicate
    ``cohort_clean.parquet`` and risk drift. We only summarize
    cohort-level counts (``n_stays``, per-split counts, positive rates)
    so a downstream consumer can sanity-check their dataloader without
    re-parsing the full cohort file.
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from sepsis_features.io_utils import (
    load_tensor,
    read_json,
    read_parquet,
    write_json,
)

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Constants — the canonical processed-dir layout
# --------------------------------------------------------------------------- #

STAY_ID_COL: str = "stay_id"
LABEL_COL: str = "label"
SPLIT_COL: str = "split"

# Relative paths (from ``processed_dir``). Kept as a module-level dict so the
# test suite can pin the layout with a single assertion, and so refactors
# that rename files in vitals/labs/radiology/aggregates show up here as a
# single diff.
ARTIFACT_PATHS: dict[str, str] = {
    # Cohort (written by scripts/01_build_cohort.py).
    "cohort_clean": "cohort_clean.parquet",
    # Vitals (written by save_vitals_outputs, all under vitals/).
    "vitals_tensor": "vitals/vitals.pt",
    "vitals_lengths": "vitals/lengths.pt",
    "vitals_stay_ids": "vitals/vitals_stay_ids.parquet",
    "vitals_feature_names": "vitals/feature_names.json",
    "vitals_imputation_stats": "vitals/imputation_stats_vitals.json",
    # Labs (written by save_labs_outputs).
    "labs_features": "labs/features.parquet",
    "labs_imputation_stats": "labs/imputation_stats_labs.json",
    # Radiology (written by save_radiology_outputs).
    "radiology_token_ids": "radiology/token_ids.pt",
    "radiology_attention_mask": "radiology/attention_mask.pt",
    "radiology_stay_ids": "radiology/stay_ids.pt",
    "radiology_has_report": "radiology/has_report.pt",
    "radiology_tokenizer_info": "radiology/tokenizer_info.json",
    # Aggregates (written by save_aggregates_outputs).
    "aggregates": "baseline/aggregates.parquet",
    "aggregates_imputation_stats": "baseline/imputation_stats_aggregates.json",
}

# Optional artifacts — recorded if present, absent otherwise. We don't fail
# when these are missing because the exact emitter may be absent at the time
# manifest is built (e.g. no short-window stays → no excluded_stays file;
# Phase 5 Colab hasn't run yet → no cls_embeddings).
OPTIONAL_ARTIFACT_PATHS: dict[str, str] = {
    "excluded_stays": "excluded_stays.parquet",
    "radiology_cls_embeddings": "radiology/cls_embeddings.pt",
}

# Stay-id sources to cross-check against the cohort. The checker loads each
# as a list[int] in disk-order and element-compares to cohort_clean's
# ``stay_id`` column.
STAY_ID_SOURCES: tuple[str, ...] = (
    "vitals_stay_ids",
    "labs_features",
    "radiology_stay_ids",
    "aggregates",
)

MANIFEST_FILENAME: str = "manifest.json"


# --------------------------------------------------------------------------- #
# Public dataclass
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Manifest:
    """On-disk contract for ``data/processed/``.

    Attributes:
        n_stays: cohort_clean row count.
        splits: ``{split_name: count}`` — typically
            ``{"train": ..., "val": ..., "test": ...}``.
        positive_rate_overall: fraction of cohort stays with ``label == 1``.
        positive_rate_per_split: ``{split_name: positive_rate}`` — useful
            for catching split drift during active development (train rate
            should be ~= val rate ~= test rate under a proper stratified
            split).
        paths: ``{logical_name: relative_path}`` for every *present*
            artifact. Missing optional artifacts are silently omitted.
        feature_names_vitals: length-20 list from vitals' feature_names.json.
        feature_names_labs: the 8 non-``stay_id`` columns from
            ``labs/features.parquet``.
        feature_names_aggregates: the 68 feature columns from
            ``baseline/aggregates.parquet`` (66 stats +
            ``age`` + ``gender_M``).
        extraction_timestamp_utc: ISO-8601 timestamp at manifest build time.
        git_commit_sha: full 40-char SHA if the repo is a git worktree and
            ``git`` is on PATH; ``None`` otherwise.
    """

    n_stays: int
    splits: dict[str, int]
    positive_rate_overall: float
    positive_rate_per_split: dict[str, float]
    paths: dict[str, str]
    feature_names_vitals: list[str]
    feature_names_labs: list[str]
    feature_names_aggregates: list[str]
    extraction_timestamp_utc: str
    git_commit_sha: str | None = field(default=None)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def build_manifest(processed_dir: Path) -> Manifest:
    """Validate every artifact in ``processed_dir`` and build the manifest.

    Performs, in order:
        1. Path existence check for every required artifact.
        2. Row-alignment check across all 4 modalities vs. cohort_clean.
        3. Metadata derivation (counts, positive rates, feature names).
        4. Git SHA detection (best-effort).

    Args:
        processed_dir: path to ``data/processed/``.

    Returns:
        :class:`Manifest` populated and validated.

    Raises:
        FileNotFoundError: if any required artifact is missing.
        ValueError: if row-alignment is broken for any modality.
    """
    processed_dir = Path(processed_dir)

    present_paths = _check_required_paths_exist(processed_dir)
    present_paths.update(_discover_optional_paths(processed_dir))

    cohort = read_parquet(processed_dir / ARTIFACT_PATHS["cohort_clean"])
    _validate_cohort_columns(cohort)
    cohort_ids = cohort[STAY_ID_COL].astype("int64").tolist()

    _check_row_alignment_against_cohort(processed_dir, cohort_ids)

    feature_names_vitals = read_json(
        processed_dir / ARTIFACT_PATHS["vitals_feature_names"]
    )
    feature_names_labs = _derive_labs_feature_names(processed_dir)
    feature_names_aggregates = _derive_aggregates_feature_names(processed_dir)

    splits_counts = (
        cohort[SPLIT_COL].value_counts().sort_index().astype("int64").to_dict()
    )
    positive_rate_overall = float(cohort[LABEL_COL].mean())
    positive_rate_per_split = {
        split: float(cohort.loc[cohort[SPLIT_COL] == split, LABEL_COL].mean())
        for split in sorted(cohort[SPLIT_COL].unique())
    }

    return Manifest(
        n_stays=len(cohort),
        splits={str(k): int(v) for k, v in splits_counts.items()},
        positive_rate_overall=positive_rate_overall,
        positive_rate_per_split=positive_rate_per_split,
        paths=present_paths,
        feature_names_vitals=list(feature_names_vitals),
        feature_names_labs=feature_names_labs,
        feature_names_aggregates=feature_names_aggregates,
        extraction_timestamp_utc=datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        git_commit_sha=_detect_git_sha(processed_dir),
    )


def save_manifest(manifest: Manifest, processed_dir: Path) -> Path:
    """Write the manifest to ``processed_dir / "manifest.json"``.

    Returns the absolute path written. JSON is sorted-keys + 2-space
    indent via :func:`io_utils.write_json` (``.cursorrules``).
    """
    processed_dir = Path(processed_dir)
    path = processed_dir / MANIFEST_FILENAME
    # Use dataclasses.asdict? Manual conversion keeps the order visible
    # and avoids accidentally serializing internal helpers if fields are
    # added later. The on-disk order doesn't matter (write_json sorts),
    # but the shape does.
    payload: dict[str, Any] = {
        "n_stays": manifest.n_stays,
        "splits": manifest.splits,
        "positive_rate_overall": manifest.positive_rate_overall,
        "positive_rate_per_split": manifest.positive_rate_per_split,
        "paths": manifest.paths,
        "feature_names_vitals": manifest.feature_names_vitals,
        "feature_names_labs": manifest.feature_names_labs,
        "feature_names_aggregates": manifest.feature_names_aggregates,
        "extraction_timestamp_utc": manifest.extraction_timestamp_utc,
        "git_commit_sha": manifest.git_commit_sha,
    }
    write_json(payload, path)
    return path


def load_manifest(processed_dir: Path) -> Manifest:
    """Read ``processed_dir / "manifest.json"`` into a :class:`Manifest`.

    Does **not** re-validate paths or row-alignment against live
    artifacts — that's :func:`validate_manifest`'s job.
    """
    processed_dir = Path(processed_dir)
    payload = read_json(processed_dir / MANIFEST_FILENAME)
    return Manifest(
        n_stays=int(payload["n_stays"]),
        splits={str(k): int(v) for k, v in payload["splits"].items()},
        positive_rate_overall=float(payload["positive_rate_overall"]),
        positive_rate_per_split={
            str(k): float(v) for k, v in payload["positive_rate_per_split"].items()
        },
        paths={str(k): str(v) for k, v in payload["paths"].items()},
        feature_names_vitals=list(payload["feature_names_vitals"]),
        feature_names_labs=list(payload["feature_names_labs"]),
        feature_names_aggregates=list(payload["feature_names_aggregates"]),
        extraction_timestamp_utc=str(payload["extraction_timestamp_utc"]),
        git_commit_sha=payload.get("git_commit_sha"),
    )


def validate_manifest(processed_dir: Path) -> Manifest:
    """Load ``manifest.json`` and re-validate every invariant against disk.

    This is the entry point downstream code (``SepsisDataset.__init__``,
    the baseline sklearn trainer, the Colab notebook) should call before
    touching any of the tensors / parquets. It will fail if:

      - ``manifest.json`` is missing.
      - Any path listed in the manifest no longer exists.
      - ``n_stays`` has drifted (someone appended/truncated a modality).
      - Row alignment is broken (someone re-sorted one artifact).

    Returns the loaded, re-validated :class:`Manifest`.

    Raises:
        FileNotFoundError: missing manifest or missing artifact.
        ValueError: n_stays mismatch or row-alignment failure.
    """
    processed_dir = Path(processed_dir)
    manifest = load_manifest(processed_dir)

    # Every recorded path must still exist.
    for logical, rel in manifest.paths.items():
        full = processed_dir / rel
        if not full.exists():
            raise FileNotFoundError(
                f"manifest lists {logical!r} at {rel!r} but the file is missing "
                f"under {processed_dir}"
            )

    cohort = read_parquet(processed_dir / ARTIFACT_PATHS["cohort_clean"])
    _validate_cohort_columns(cohort)

    if len(cohort) != manifest.n_stays:
        raise ValueError(
            f"cohort_clean has {len(cohort)} rows but manifest recorded "
            f"n_stays={manifest.n_stays}. Re-run build_manifest."
        )

    cohort_ids = cohort[STAY_ID_COL].astype("int64").tolist()
    _check_row_alignment_against_cohort(processed_dir, cohort_ids)
    return manifest


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


def _check_required_paths_exist(processed_dir: Path) -> dict[str, str]:
    """Return ``{logical: rel}`` for every required artifact that exists.

    Raises:
        FileNotFoundError: listing every missing required artifact at once
            (better than surfacing one at a time during a long pipeline).
    """
    missing: list[tuple[str, str]] = []
    present: dict[str, str] = {}
    for logical, rel in ARTIFACT_PATHS.items():
        full = processed_dir / rel
        if not full.exists():
            missing.append((logical, rel))
        else:
            present[logical] = rel
    if missing:
        lines = "\n  ".join(f"{logical}: {rel}" for logical, rel in missing)
        raise FileNotFoundError(
            "build_manifest: required artifacts missing under "
            f"{processed_dir}:\n  {lines}\n"
            "Run the corresponding extractor (cohort → vitals → labs → "
            "radiology → aggregates) before building the manifest."
        )
    return present


def _discover_optional_paths(processed_dir: Path) -> dict[str, str]:
    """Return the subset of :data:`OPTIONAL_ARTIFACT_PATHS` that exist."""
    present: dict[str, str] = {}
    for logical, rel in OPTIONAL_ARTIFACT_PATHS.items():
        if (processed_dir / rel).exists():
            present[logical] = rel
        else:
            log.debug("optional artifact %s not present at %s", logical, rel)
    return present


def _validate_cohort_columns(cohort: pd.DataFrame) -> None:
    """The manifest reads ``stay_id``, ``label``, ``split`` off cohort_clean.

    If any of these is missing, downstream ``.mean()`` / ``.value_counts()``
    calls explode with a cryptic KeyError — raise early with a clear
    message instead.
    """
    required = {STAY_ID_COL, LABEL_COL, SPLIT_COL}
    missing = required - set(cohort.columns)
    if missing:
        raise ValueError(
            f"cohort_clean.parquet is missing required columns: {sorted(missing)}. "
            "build_manifest needs stay_id, label, and split."
        )


def _check_row_alignment_against_cohort(
    processed_dir: Path, cohort_ids: list[int]
) -> None:
    """Assert every stay-id source matches ``cohort_ids`` element-for-element.

    This is **the** invariant the manifest exists to guard. A broken
    alignment here is a silent bug-factory — every downstream model sees
    features and labels for different patients.
    """
    def _raise(source: str, source_ids: list[int]) -> None:
        diff_summary = _first_mismatch(cohort_ids, source_ids)
        raise ValueError(
            f"row alignment broken: {source!r} does not match "
            "cohort_clean.parquet['stay_id']. "
            f"Expected {len(cohort_ids)} rows, got {len(source_ids)}. "
            f"First mismatch: {diff_summary}. "
            "This is a catastrophic silent bug class — features would "
            "train against the wrong patient's label. Re-run the failing "
            "extractor."
        )

    # vitals
    vitals_ids = (
        read_parquet(processed_dir / ARTIFACT_PATHS["vitals_stay_ids"])[STAY_ID_COL]
        .astype("int64")
        .tolist()
    )
    if vitals_ids != cohort_ids:
        _raise("vitals_stay_ids.parquet", vitals_ids)

    # labs
    labs_ids = (
        read_parquet(processed_dir / ARTIFACT_PATHS["labs_features"])[STAY_ID_COL]
        .astype("int64")
        .tolist()
    )
    if labs_ids != cohort_ids:
        _raise("labs/features.parquet", labs_ids)

    # radiology (tensor)
    rad_tensor = load_tensor(processed_dir / ARTIFACT_PATHS["radiology_stay_ids"])
    rad_ids = [int(x) for x in rad_tensor.tolist()]
    if rad_ids != cohort_ids:
        _raise("radiology/stay_ids.pt", rad_ids)

    # aggregates
    agg_ids = (
        read_parquet(processed_dir / ARTIFACT_PATHS["aggregates"])[STAY_ID_COL]
        .astype("int64")
        .tolist()
    )
    if agg_ids != cohort_ids:
        _raise("baseline/aggregates.parquet", agg_ids)


def _first_mismatch(
    expected: list[int], actual: list[int], max_context: int = 3
) -> str:
    """Return a human-readable description of the first row-level divergence.

    Used only for error messages; kept separate so the happy-path
    alignment check is a plain list equality (fast + vectorizable).
    """
    if len(expected) != len(actual):
        return f"length mismatch ({len(expected)} vs {len(actual)})"
    for i, (a, b) in enumerate(zip(expected, actual)):
        if a != b:
            ctx_start = max(0, i - max_context)
            ctx_end = min(len(expected), i + max_context + 1)
            return (
                f"row {i}: expected stay_id={a}, got {b} "
                f"(cohort[{ctx_start}:{ctx_end}]={expected[ctx_start:ctx_end]}, "
                f"source[{ctx_start}:{ctx_end}]={actual[ctx_start:ctx_end]})"
            )
    return "no mismatch found (this is a bug in the mismatch detector)"


def _derive_labs_feature_names(processed_dir: Path) -> list[str]:
    """Return every column of ``labs/features.parquet`` except ``stay_id``."""
    df = read_parquet(processed_dir / ARTIFACT_PATHS["labs_features"])
    return [c for c in df.columns if c != STAY_ID_COL]


def _derive_aggregates_feature_names(processed_dir: Path) -> list[str]:
    """Return every column of ``baseline/aggregates.parquet`` except the 3 metadata cols.

    Expected length is 68 (66 stat columns + 2 static: ``age``, ``gender_M``).
    The function itself is agnostic to the count — any future extension
    (e.g. more static features) will flow through without a manifest
    code change, which is why consumers should trust ``len(...)`` rather
    than a hardcoded constant.
    """
    df = read_parquet(processed_dir / ARTIFACT_PATHS["aggregates"])
    return [c for c in df.columns if c not in (STAY_ID_COL, LABEL_COL, SPLIT_COL)]


def _detect_git_sha(processed_dir: Path) -> str | None:
    """Best-effort ``git rev-parse HEAD`` anchored at :func:`io_utils.project_root`.

    Returns ``None`` (with a debug log) if:
      - ``git`` is not on PATH,
      - the project is not inside a git worktree,
      - or the subprocess times out.

    The PRD anchors reproducibility on the config file hash plus this SHA
    when available, but we don't hard-fail here — the feature pipeline
    runs fine in a fresh ``tar -xf`` extraction without git history.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
            cwd=str(processed_dir),
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        log.warning("git SHA detection failed (%s); manifest will omit it", exc)
        return None
    if result.returncode != 0:
        log.warning(
            "git SHA detection returned non-zero (%s); manifest will omit it",
            result.stderr.strip() or "empty stderr",
        )
        return None
    sha = result.stdout.strip()
    if not sha:
        return None
    return sha
