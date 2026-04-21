"""Run-me-before-demos smoke test: rebuilds every artifact from raw CSVs,
asserts manifest validity.

This script is the integration test that exercises the full feature-extraction
pipeline end-to-end against the real CSVs in ``data/raw/``. It drives the
same six CLI mains (``sepsis-build-cohort``, ``sepsis-extract-vitals``, etc.)
that a real user invokes — so what this script produces is byte-equivalent
to what a manual CLI chain produces. No divergence possible.

Use it when:

  - You want a human-readable summary of cohort counts, positive rates, and
    feature shapes produced by the pipeline.
  - You have made changes to any extractor module and want a fast (~40s)
    confidence check at real scale before pushing.
  - You are about to demo the pipeline to Dr. Wong / Tarun and want a freshly
    built ``data/processed/`` tree.

It runs, in order:
    1. ``cli.build_cohort.main`` — integrity checks + window_too_short drop.
    2. ``cli.extract_vitals.main``
    3. ``cli.extract_labs.main``
    4. ``cli.extract_radiology.main``
    5. ``cli.extract_aggregates.main``
    6. ``cli.build_manifest.main`` — writes + self-checks manifest.json.
    7. Injects a row-misalignment into labs, re-runs ``validate_manifest``
       (must raise), then restores — the one piece of behavior that lives
       outside the CLI because failure-injection is not something any user
       CLI should ever do.

Usage (from repo root)::

    .venv/bin/python scripts/verify_pipeline.py
"""

from __future__ import annotations

import logging
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

# Make src/ importable without requiring an editable install (though the
# package is normally installed via ``uv pip install -e .`` at this point).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sepsis_features.cli import (  # noqa: E402
    build_cohort,
    build_manifest,
    extract_aggregates,
    extract_labs,
    extract_radiology,
    extract_vitals,
)
from sepsis_features.io_utils import write_parquet  # noqa: E402
from sepsis_features.manifest import (  # noqa: E402
    ARTIFACT_PATHS,
    load_manifest,
    validate_manifest,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
log = logging.getLogger("verify_pipeline")


def _run(stage_name: str, runner, argv: list[str]) -> None:
    """Invoke a CLI ``main`` with timing; abort verify on non-zero exit."""
    t0 = time.time()
    code = runner.main(argv)
    elapsed = time.time() - t0
    if code != 0:
        raise RuntimeError(
            f"[{stage_name}] CLI main returned {code} (expected 0). "
            "See earlier log output for the specific failure."
        )
    print(f"[{stage_name}] OK in {elapsed:.1f}s")


def main() -> None:
    config_path = PROJECT_ROOT / "config.yaml"
    processed = PROJECT_ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    shared = ["--config", str(config_path), "--processed-dir", str(processed)]

    _run("01 cohort",     build_cohort,       shared)
    _run("02 vitals",     extract_vitals,     shared)
    _run("03 labs",       extract_labs,       shared)
    _run("04 radiology",  extract_radiology,  shared)
    _run("05 aggregates", extract_aggregates, shared)
    _run("06 manifest",   build_manifest,     shared)

    # --- manifest summary ---
    manifest = load_manifest(processed)
    print("\n--- manifest summary ---")
    print(f"  n_stays                 = {manifest.n_stays:,}")
    print(f"  splits                  = {manifest.splits}")
    print(f"  positive_rate_overall   = {manifest.positive_rate_overall:.4f}")
    print(f"  positive_rate_per_split = {manifest.positive_rate_per_split}")
    print(
        f"  feature_names_vitals    [{len(manifest.feature_names_vitals)}] = "
        f"{manifest.feature_names_vitals[:3]}... "
        f"{manifest.feature_names_vitals[-2:]}"
    )
    print(
        f"  feature_names_labs      [{len(manifest.feature_names_labs)}] = "
        f"{manifest.feature_names_labs}"
    )
    print(
        f"  feature_names_aggs      [{len(manifest.feature_names_aggregates)}] = "
        f"{manifest.feature_names_aggregates[:3]}... "
        f"{manifest.feature_names_aggregates[-2:]}"
    )
    print(f"  extraction_timestamp    = {manifest.extraction_timestamp_utc}")
    print(f"  git_commit_sha          = {manifest.git_commit_sha}")
    print(f"  paths keys              = {sorted(manifest.paths.keys())}")

    # --- row-misalignment injection (lives here, not in the CLI, because
    #     no user-facing command should ever corrupt its own outputs) ---
    print("\n--- validate_manifest (row misalignment injected) ---")
    labs_path = processed / ARTIFACT_PATHS["labs_features"]
    backup = labs_path.with_suffix(".parquet.bak")
    shutil.copy(labs_path, backup)
    try:
        labs = pd.read_parquet(labs_path)
        shuffled = labs.iloc[[1, 0] + list(range(2, len(labs)))].reset_index(drop=True)
        write_parquet(shuffled, labs_path)
        try:
            validate_manifest(processed)
        except ValueError as exc:
            print(f"caught expected ValueError: {str(exc)[:180]}...")
        else:
            raise AssertionError("validate_manifest did not raise on shuffled labs")
    finally:
        shutil.move(backup, labs_path)

    print("\n--- validate_manifest (restored) ---")
    validate_manifest(processed)
    print("validate_manifest OK after restore")


if __name__ == "__main__":
    main()
