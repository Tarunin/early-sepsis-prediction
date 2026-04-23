"""Tests for the Phase 4 CLI wrappers.

Strategy
--------

Every CLI main is called in-process with ``argv=[...]`` (so we exercise the
argparse contract that real shell invocations would use). We point at the
fixture-scale data under ``tests/fixtures/data/`` via explicit overrides —
the real ``config.yaml`` points at 52k-stay CSVs, which would turn these
tests into a multi-minute integration run.

We test:
    1. End-to-end chain (01 → 02 → 03 → 04 → 05 → 06) against fixture data,
       producing a valid manifest at tmp_path.
    2. The integrity gate in build_cohort: if run_all_checks fails after
       build_cohort_clean, main() returns 1.
    3. The ordering precondition: extract_vitals/labs/etc. without
       cohort_clean.parquet returns 1.
    4. Shared flag behavior: ``--processed-dir`` override creates the dir
       if missing; ``--log-level`` propagates to the root logger.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pytest

from sepsis_features.cli import (
    build_cohort,
    build_manifest,
    extract_aggregates,
    extract_labs,
    extract_radiology,
    extract_vitals,
)
from sepsis_features.cli._common import make_parser, resolve_processed_dir
from sepsis_features.config import load_config
from sepsis_features.manifest import ARTIFACT_PATHS, load_manifest

FIXTURE_CONFIG = Path(__file__).parent.parent / "config.yaml"
FIXTURE_DATA_DIR = Path(__file__).parent / "fixtures" / "data"
FIXTURE_COHORT_CSV = FIXTURE_DATA_DIR / "cohort.csv"
FIXTURE_VITALS_CSV = FIXTURE_DATA_DIR / "vitals_raw.csv"
FIXTURE_LABS_CSV = FIXTURE_DATA_DIR / "labs_raw.csv"
FIXTURE_RADIOLOGY_CSV = FIXTURE_DATA_DIR / "Radiology_reports.csv"


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


def _run_build_cohort(processed: Path) -> int:
    return build_cohort.main(
        [
            "--config", str(FIXTURE_CONFIG),
            "--processed-dir", str(processed),
            "--cohort-csv", str(FIXTURE_COHORT_CSV),
        ]
    )


def _run_extract_vitals(processed: Path) -> int:
    return extract_vitals.main(
        [
            "--config", str(FIXTURE_CONFIG),
            "--processed-dir", str(processed),
            "--vitals-csv", str(FIXTURE_VITALS_CSV),
        ]
    )


def _run_extract_labs(processed: Path) -> int:
    return extract_labs.main(
        [
            "--config", str(FIXTURE_CONFIG),
            "--processed-dir", str(processed),
            "--labs-csv", str(FIXTURE_LABS_CSV),
        ]
    )


def _run_extract_radiology(processed: Path) -> int:
    return extract_radiology.main(
        [
            "--config", str(FIXTURE_CONFIG),
            "--processed-dir", str(processed),
            "--radiology-csv", str(FIXTURE_RADIOLOGY_CSV),
        ]
    )


def _run_extract_aggregates(processed: Path) -> int:
    return extract_aggregates.main(
        [
            "--config", str(FIXTURE_CONFIG),
            "--processed-dir", str(processed),
            "--vitals-csv", str(FIXTURE_VITALS_CSV),
            "--labs-csv", str(FIXTURE_LABS_CSV),
        ]
    )


def _run_build_manifest(processed: Path) -> int:
    return build_manifest.main(
        ["--config", str(FIXTURE_CONFIG), "--processed-dir", str(processed)]
    )


# --------------------------------------------------------------------------- #
# End-to-end pipeline via CLI
# --------------------------------------------------------------------------- #


def test_cli_e2e_pipeline_produces_valid_manifest(tmp_path):
    """Run all six CLIs in order; verify the final manifest is valid."""
    processed = tmp_path / "processed"

    assert _run_build_cohort(processed) == 0
    assert (processed / ARTIFACT_PATHS["cohort_clean"]).exists()
    assert (processed / "excluded_stays.parquet").exists()

    assert _run_extract_vitals(processed) == 0
    assert (processed / ARTIFACT_PATHS["vitals_tensor"]).exists()
    assert (processed / ARTIFACT_PATHS["vitals_stay_ids"]).exists()

    assert _run_extract_labs(processed) == 0
    assert (processed / ARTIFACT_PATHS["labs_features"]).exists()

    assert _run_extract_radiology(processed) == 0
    assert (processed / ARTIFACT_PATHS["radiology_token_ids"]).exists()
    assert (processed / ARTIFACT_PATHS["radiology_tokenizer_info"]).exists()

    assert _run_extract_aggregates(processed) == 0
    assert (processed / ARTIFACT_PATHS["aggregates"]).exists()

    assert _run_build_manifest(processed) == 0
    manifest = load_manifest(processed)
    fixture_cohort = pd.read_csv(FIXTURE_COHORT_CSV)
    assert manifest.n_stays == len(fixture_cohort)
    assert sum(manifest.splits.values()) == manifest.n_stays
    assert len(manifest.feature_names_vitals) == 20
    assert len(manifest.feature_names_labs) == 8
    assert len(manifest.feature_names_aggregates) == 68


# --------------------------------------------------------------------------- #
# Error paths
# --------------------------------------------------------------------------- #


def test_cli_extract_vitals_without_cohort_parquet_returns_1(tmp_path, caplog):
    """extract_vitals demands cohort_clean.parquet exists — otherwise it
    refuses to run and returns 1 with a clear "run 01 first" log message."""
    processed = tmp_path / "processed"
    with caplog.at_level(logging.ERROR):
        code = _run_extract_vitals(processed)
    assert code == 1
    assert "cohort_clean.parquet missing" in caplog.text
    assert "scripts/01_build_cohort.py" in caplog.text


def test_cli_extract_labs_without_cohort_parquet_returns_1(tmp_path):
    assert _run_extract_labs(tmp_path / "processed") == 1


def test_cli_extract_radiology_without_cohort_parquet_returns_1(tmp_path):
    assert _run_extract_radiology(tmp_path / "processed") == 1


def test_cli_extract_aggregates_without_cohort_parquet_returns_1(tmp_path):
    assert _run_extract_aggregates(tmp_path / "processed") == 1


def test_cli_build_manifest_without_artifacts_raises(tmp_path):
    """build_manifest's underlying build_manifest() raises FileNotFoundError
    when required artifacts are missing — the CLI lets that propagate
    (unlike the ordering preconditions, which return 1). This distinction is
    deliberate: missing outputs from an earlier stage is a user/sequencing
    bug; an unparseable manifest is a code bug."""
    with pytest.raises(FileNotFoundError):
        _run_build_manifest(tmp_path / "empty_processed")


def test_cli_build_cohort_integrity_gate_fails_loudly(tmp_path):
    """If build_cohort_clean still leaves an integrity violation, main()
    returns 1. We simulate this by duplicating a stay_id — build_cohort_clean
    only drops short-window stays, so duplicates survive and trigger
    check_unique_stay_ids to fail. The integrity gate must catch this
    rather than silently letting a broken cohort through to the
    extractors."""
    df = pd.read_csv(FIXTURE_COHORT_CSV)
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    bad = tmp_path / "bad_cohort.csv"
    dup.to_csv(bad, index=False)
    processed = tmp_path / "processed"
    code = build_cohort.main(
        [
            "--config", str(FIXTURE_CONFIG),
            "--processed-dir", str(processed),
            "--cohort-csv", str(bad),
        ]
    )
    assert code == 1


# --------------------------------------------------------------------------- #
# Shared-flag behavior
# --------------------------------------------------------------------------- #


def test_make_parser_defaults():
    parser = make_parser("test")
    args = parser.parse_args([])
    assert args.config == Path("config.yaml")
    assert args.processed_dir is None
    assert args.log_level is None


def test_resolve_processed_dir_creates_directory(tmp_path):
    cfg = load_config(FIXTURE_CONFIG)
    override = tmp_path / "new" / "processed"
    assert not override.exists()
    resolved = resolve_processed_dir(cfg, override)
    assert resolved.exists()
    assert resolved.is_dir()
    assert resolved == override.resolve()


def test_resolve_processed_dir_uses_config_default_when_no_override(tmp_path, monkeypatch):
    """When --processed-dir is not given, we fall back to cfg.paths.processed_dir."""
    cfg = load_config(FIXTURE_CONFIG)
    # Redirect cwd so the cfg's relative "data/processed" resolves under tmp_path.
    monkeypatch.chdir(tmp_path)
    resolved = resolve_processed_dir(cfg, override=None)
    assert resolved == (tmp_path / cfg.paths.processed_dir).resolve()
    assert resolved.exists()


def test_cli_scripts_files_exist_for_every_cli():
    """Every CLI module must have a matching numbered script file so the
    scripts/ directory stays in sync with the cli/ package."""
    scripts_dir = Path(__file__).parent.parent / "scripts"
    expected = {
        "01_build_cohort.py",
        "02_extract_vitals.py",
        "03_extract_labs.py",
        "04_extract_radiology.py",
        "05_extract_aggregates.py",
        "06_build_manifest.py",
    }
    present = {p.name for p in scripts_dir.glob("0*.py")}
    assert expected <= present, f"missing: {expected - present}"
