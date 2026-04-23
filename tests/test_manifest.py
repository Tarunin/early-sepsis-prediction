"""Unit + integration tests for sepsis_features.manifest.

Strategy
--------

We build a real ``processed_dir`` in a ``tmp_path`` by running every
extractor against the 50-stay fixture data. That's slower than mocking
but it's the only way to test manifest.py meaningfully — mocked tensors
would let row-alignment bugs slip past.

The fixture-backed ``processed_dir`` is ``module``-scoped (~2-3s to
build) and every test reuses it by doing its own perturbation on a copy.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest
import torch
from transformers import AutoTokenizer

from sepsis_features.aggregates import extract_aggregates, save_aggregates_outputs
from sepsis_features.cohort import load_cohort
from sepsis_features.config import load_config
from sepsis_features.io_utils import write_parquet
from sepsis_features.labs import extract_labs, save_labs_outputs
from sepsis_features.manifest import (
    ARTIFACT_PATHS,
    MANIFEST_FILENAME,
    Manifest,
    build_manifest,
    load_manifest,
    save_manifest,
    validate_manifest,
)
from sepsis_features.radiology import extract_radiology, save_radiology_outputs
from sepsis_features.vitals import extract_vitals, save_vitals_outputs

FIXTURE_CONFIG = Path(__file__).parent.parent / "config.yaml"


# --------------------------------------------------------------------------- #
# Build a fully-populated processed_dir from the fixture inputs
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def cfg():
    return load_config(FIXTURE_CONFIG)


@pytest.fixture(scope="module")
def tokenizer(cfg):
    return AutoTokenizer.from_pretrained(cfg.radiology.model_name, use_fast=True)


@pytest.fixture(scope="module")
def processed_dir(tmp_path_factory, cfg, tokenizer) -> Path:
    """A fully-populated ``data/processed/`` tree built from the 50-stay fixture.

    Writes every artifact the manifest expects:
      - cohort_clean.parquet
      - vitals.pt / lengths.pt / vitals_stay_ids.parquet /
        feature_names.json / imputation_stats_vitals.json
      - labs/features.parquet + labs/imputation_stats_labs.json
      - radiology/{token_ids, attention_mask, stay_ids, has_report}.pt +
        radiology/tokenizer_info.json
      - baseline/aggregates.parquet + baseline/imputation_stats_aggregates.json
    """
    root = tmp_path_factory.mktemp("processed")

    cohort = load_cohort(cfg.paths.cohort_csv)
    vitals_df = pd.read_csv(cfg.paths.vitals_csv)
    labs_df = pd.read_csv(cfg.paths.labs_csv)
    reports_df = pd.read_csv(cfg.paths.radiology_csv)

    # Cohort_clean is what the manifest uses as the row-alignment source of
    # truth. For the fixture we just rename the integrity-passing cohort.
    write_parquet(cohort, root / ARTIFACT_PATHS["cohort_clean"])

    vitals_result = extract_vitals(vitals_df, cohort, cfg)
    save_vitals_outputs(vitals_result, root)

    labs_result = extract_labs(labs_df, cohort, cfg)
    save_labs_outputs(labs_result, root)

    rad_result = extract_radiology(reports_df, cohort, cfg, tokenizer=tokenizer)
    save_radiology_outputs(rad_result, root)

    agg_result = extract_aggregates(vitals_df, labs_df, cohort, cfg)
    save_aggregates_outputs(agg_result, root)

    return root


# --------------------------------------------------------------------------- #
# Helper: copy the shared processed_dir into a test-local scratch
# --------------------------------------------------------------------------- #


@pytest.fixture
def processed_dir_copy(processed_dir, tmp_path) -> Path:
    """Return a fresh writable copy of the shared processed_dir.

    Tests that perturb artifacts (e.g. shuffle labs rows) MUST use this
    copy to avoid poisoning the shared fixture for other tests.
    """
    dest = tmp_path / "processed"
    shutil.copytree(processed_dir, dest)
    return dest


# --------------------------------------------------------------------------- #
# Happy path
# --------------------------------------------------------------------------- #


def test_build_manifest_happy_path(processed_dir, cfg):
    m = build_manifest(processed_dir)
    assert isinstance(m, Manifest)
    # Fixture cohort size == 50.
    cohort = load_cohort(cfg.paths.cohort_csv)
    assert m.n_stays == len(cohort)
    # Every required artifact is recorded.
    for logical in ARTIFACT_PATHS:
        assert logical in m.paths, f"{logical} missing from manifest.paths"
    # Splits cover the cohort.
    assert sum(m.splits.values()) == len(cohort)
    # Positive rate overall matches the cohort.
    assert m.positive_rate_overall == pytest.approx(cohort["label"].mean())


def test_manifest_feature_name_lists_match_on_disk(processed_dir):
    m = build_manifest(processed_dir)
    # Vitals: 20 slots per PRD §5.1.
    assert len(m.feature_names_vitals) == 20
    assert m.feature_names_vitals[0] == "HR"
    assert m.feature_names_vitals[-1] == "SpO2_delta_miss"
    # Labs: 4 values + 4 miss = 8 non-stay-id columns.
    assert len(m.feature_names_labs) == 8
    assert m.feature_names_labs[:4] == ["Lactate", "WBC", "Creatinine", "Platelets"]
    # Aggregates: 11 features × 6 stats + 2 static (age, gender_M) = 68 columns.
    assert len(m.feature_names_aggregates) == 68
    assert m.feature_names_aggregates[0] == "HR_mean"
    # Last stat column, then the two appended static features.
    assert m.feature_names_aggregates[-3] == "Platelets_count"
    assert m.feature_names_aggregates[-2:] == ["age", "gender_M"]


def test_positive_rate_per_split_keys_match_splits(processed_dir):
    m = build_manifest(processed_dir)
    assert set(m.positive_rate_per_split.keys()) == set(m.splits.keys())
    for split, rate in m.positive_rate_per_split.items():
        assert 0.0 <= rate <= 1.0, f"rate out of range for split {split}: {rate}"


def test_extraction_timestamp_is_iso8601_utc(processed_dir):
    m = build_manifest(processed_dir)
    # Parsable as an ISO datetime; ends with '+00:00' (UTC).
    from datetime import datetime

    dt = datetime.fromisoformat(m.extraction_timestamp_utc)
    assert dt.utcoffset() is not None, "extraction timestamp must be UTC-aware"
    assert dt.utcoffset().total_seconds() == 0


# --------------------------------------------------------------------------- #
# Missing artifact → loud FileNotFoundError
# --------------------------------------------------------------------------- #


def test_build_manifest_raises_when_required_artifact_missing(processed_dir_copy):
    """Delete labs/features.parquet and verify build_manifest raises loudly."""
    (processed_dir_copy / ARTIFACT_PATHS["labs_features"]).unlink()
    with pytest.raises(FileNotFoundError, match="labs_features"):
        build_manifest(processed_dir_copy)


def test_validate_manifest_raises_when_path_disappears(processed_dir_copy):
    """Build, save, then delete an artifact — validate_manifest must complain."""
    m = build_manifest(processed_dir_copy)
    save_manifest(m, processed_dir_copy)
    (processed_dir_copy / ARTIFACT_PATHS["aggregates"]).unlink()
    with pytest.raises(FileNotFoundError, match="aggregates"):
        validate_manifest(processed_dir_copy)


# --------------------------------------------------------------------------- #
# Row-alignment: the invariant the manifest exists for
# --------------------------------------------------------------------------- #


def test_manifest_catches_row_misalignment(processed_dir_copy):
    """Build manifest on an aligned tree, then shuffle labs/features.parquet
    row order. A fresh validate_manifest call must detect the drift and
    raise — this is THE contract the manifest exists to enforce."""
    m = build_manifest(processed_dir_copy)
    save_manifest(m, processed_dir_copy)

    # Shuffle labs deterministically (swap first two rows).
    labs_path = processed_dir_copy / ARTIFACT_PATHS["labs_features"]
    labs = pd.read_parquet(labs_path)
    labs_shuffled = labs.iloc[[1, 0] + list(range(2, len(labs)))].reset_index(drop=True)
    write_parquet(labs_shuffled, labs_path)

    with pytest.raises(ValueError, match="row alignment"):
        validate_manifest(processed_dir_copy)


def test_manifest_catches_row_misalignment_in_aggregates(processed_dir_copy):
    """Same contract, different modality: reverse aggregates row order."""
    m = build_manifest(processed_dir_copy)
    save_manifest(m, processed_dir_copy)

    agg_path = processed_dir_copy / ARTIFACT_PATHS["aggregates"]
    agg = pd.read_parquet(agg_path)
    write_parquet(agg.iloc[::-1].reset_index(drop=True), agg_path)

    with pytest.raises(ValueError, match="row alignment"):
        validate_manifest(processed_dir_copy)


def test_manifest_catches_row_misalignment_in_radiology(processed_dir_copy):
    """Same contract for the radiology tensor (not a parquet)."""
    m = build_manifest(processed_dir_copy)
    save_manifest(m, processed_dir_copy)

    rad_path = processed_dir_copy / ARTIFACT_PATHS["radiology_stay_ids"]
    rad = torch.load(rad_path, map_location="cpu", weights_only=False)
    rad_shuffled = torch.cat([rad[1:2], rad[0:1], rad[2:]])
    torch.save(rad_shuffled, rad_path)

    with pytest.raises(ValueError, match="row alignment"):
        validate_manifest(processed_dir_copy)


def test_validate_manifest_catches_n_stays_drift(processed_dir_copy):
    """If someone regenerates cohort_clean with a different row count but
    doesn't rerun the extractors, validate must complain before anyone
    downstream reads stale tensors."""
    m = build_manifest(processed_dir_copy)
    save_manifest(m, processed_dir_copy)

    cohort_path = processed_dir_copy / ARTIFACT_PATHS["cohort_clean"]
    cohort = pd.read_parquet(cohort_path)
    # Drop one row — n_stays now off by one vs. the tensors / parquets.
    write_parquet(cohort.iloc[:-1].reset_index(drop=True), cohort_path)

    with pytest.raises(ValueError, match=r"(n_stays|row alignment)"):
        validate_manifest(processed_dir_copy)


# --------------------------------------------------------------------------- #
# Round-trip
# --------------------------------------------------------------------------- #


def test_manifest_round_trips_metadata(processed_dir_copy):
    """Save + load = same values on every field."""
    original = build_manifest(processed_dir_copy)
    path = save_manifest(original, processed_dir_copy)
    assert path.exists()
    assert path.name == MANIFEST_FILENAME

    reloaded = load_manifest(processed_dir_copy)

    assert reloaded.n_stays == original.n_stays
    assert reloaded.splits == original.splits
    assert reloaded.positive_rate_overall == pytest.approx(original.positive_rate_overall)
    assert reloaded.positive_rate_per_split == pytest.approx(
        original.positive_rate_per_split
    )
    assert reloaded.paths == original.paths
    assert reloaded.feature_names_vitals == original.feature_names_vitals
    assert reloaded.feature_names_labs == original.feature_names_labs
    assert reloaded.feature_names_aggregates == original.feature_names_aggregates
    assert reloaded.extraction_timestamp_utc == original.extraction_timestamp_utc
    assert reloaded.git_commit_sha == original.git_commit_sha


def test_validate_manifest_returns_manifest_on_happy_path(processed_dir_copy):
    """Downstream code gets the loaded manifest back (not just None) so a
    single line unlocks both validation and the recorded metadata::

        m = validate_manifest(root)
        feature_names = m.feature_names_vitals
    """
    built = build_manifest(processed_dir_copy)
    save_manifest(built, processed_dir_copy)
    returned = validate_manifest(processed_dir_copy)
    assert isinstance(returned, Manifest)
    assert returned.n_stays == built.n_stays


# --------------------------------------------------------------------------- #
# Optional artifacts
# --------------------------------------------------------------------------- #


def test_optional_artifacts_recorded_when_present(processed_dir_copy):
    """Drop a fake excluded_stays.parquet and verify it shows up in paths."""
    stub = processed_dir_copy / "excluded_stays.parquet"
    write_parquet(
        pd.DataFrame({"stay_id": pd.Series([], dtype="int64"), "reason": pd.Series([], dtype="string")}),
        stub,
    )
    m = build_manifest(processed_dir_copy)
    assert m.paths.get("excluded_stays") == "excluded_stays.parquet"


def test_optional_artifact_absence_does_not_raise(processed_dir):
    """The reference processed_dir has no excluded_stays.parquet and no
    cls_embeddings.pt — build_manifest must still succeed."""
    m = build_manifest(processed_dir)
    assert "excluded_stays" not in m.paths
    assert "radiology_cls_embeddings" not in m.paths


# --------------------------------------------------------------------------- #
# JSON-on-disk invariants
# --------------------------------------------------------------------------- #


def test_saved_manifest_json_has_sorted_keys(processed_dir_copy):
    """io_utils.write_json uses sort_keys=True; verify the recursive sort
    actually lands on disk by reading the file text."""
    m = build_manifest(processed_dir_copy)
    path = save_manifest(m, processed_dir_copy)
    import json

    with path.open("r") as fp:
        payload = json.load(fp)
    assert list(payload.keys()) == sorted(payload.keys())
    # Nested dicts are sorted too (sort_keys is recursive).
    assert list(payload["paths"].keys()) == sorted(payload["paths"].keys())
    assert list(payload["splits"].keys()) == sorted(payload["splits"].keys())
