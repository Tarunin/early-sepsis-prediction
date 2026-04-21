"""Unit tests for sepsis_features.radiology.

Organization mirrors test_labs.py / test_vitals.py:

1. Fixtures — module-scope tokenizer (the real
   ``emilyalsentzer/Bio_ClinicalBERT`` tokenizer, cached once) plus a
   tiny hand-built environment for edge-case tests and the 50-stay
   fixture dataset for end-to-end sanity.
2. Contract tests — tensor shapes, dtypes, row alignment, no exclusions.
3. Pipeline tests — concatenation order, left-truncation on overlong
   text, no-report stays, out-of-window + NaN-text drops.
4. Artifact I/O — round-trip save/load.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import AutoTokenizer

from sepsis_features.cohort import load_cohort
from sepsis_features.config import load_config
from sepsis_features.io_utils import load_tensor, read_json
from sepsis_features.radiology import (
    RadiologyExtractionResult,
    extract_radiology,
    save_radiology_outputs,
)

FIXTURE_CONFIG = Path(__file__).parent.parent / "config.yaml"


# --------------------------------------------------------------------------- #
# Shared tokenizer — one load, reused across tests
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def cfg():
    return load_config(FIXTURE_CONFIG)


@pytest.fixture(scope="module")
def tokenizer(cfg):
    """Real Bio_ClinicalBERT tokenizer — cached once for the module.

    Loading takes ~3-5s on a warm HF cache. Sharing the fixture brings
    the full test file under 10s. Everyone passes ``tokenizer=tokenizer``
    into :func:`extract_radiology` to avoid re-loading.
    """
    return AutoTokenizer.from_pretrained(cfg.radiology.model_name, use_fast=True)


# --------------------------------------------------------------------------- #
# Tiny hand-built environment — deterministic coverage of edge cases
# --------------------------------------------------------------------------- #


def _tiny_report_row(
    stay_id: int,
    minute: int,
    text: str | float,
    *,
    charttime: str = "2180-01-01 00:00:00",
    note_id: str = "NOTE-0",
) -> dict:
    return {
        "subject_id": stay_id % 100,
        "stay_id": stay_id,
        "note_id": note_id,
        "charttime": charttime,
        "minutes_from_admission": minute,
        "report_text": text,
    }


@pytest.fixture
def tiny_env(cfg):
    """A 4-stay environment for edge cases:

    - **stay 100**: one short report → normal tokenization, has_report=1.
    - **stay 200**: two reports, chronologically ``"alpha..."`` (long) and
      then ``"... ZULUMARKER ..."`` (short but distinctive). Combined
      tokenized length exceeds 512, so left-truncation must kick in —
      the final token_ids must preserve ``ZULUMARKER`` (most-recent
      report) and drop head ``alpha`` tokens.
    - **stay 300**: zero reports → token_ids = all pad, mask = all zeros,
      has_report=0.
    - **stay 400**: one NaN ``report_text`` and one out-of-window report
      (minute=10000). Both must be dropped, leaving stay 400 effectively
      reportless — same contract as stay 300.
    """
    start = pd.Timestamp("2180-01-01 00:00:00")
    base_stay = {
        "intime": start,
        "outtime": start + pd.Timedelta(hours=24),
        "window_start": start,
        "window_end": start + pd.Timedelta(hours=3),
        "obs_hours": 3,
        "label": 0,
        "time_to_sepsis_hrs": np.nan,
        "age": 60,
        "los_hours": 24.0,
    }
    cohort = pd.DataFrame(
        [
            {"stay_id": 100, "subject_id": 1, "hadm_id": 1, "split": "train", **base_stay},
            {"stay_id": 200, "subject_id": 2, "hadm_id": 2, "split": "val", **base_stay},
            {"stay_id": 300, "subject_id": 3, "hadm_id": 3, "split": "test", **base_stay},
            {"stay_id": 400, "subject_id": 4, "hadm_id": 4, "split": "train", **base_stay},
        ]
    )

    long_alpha = "alpha " * 700  # ~700 tokens on WordPiece
    rows = [
        _tiny_report_row(100, minute=30, text="Chest radiograph shows no acute process."),
        _tiny_report_row(200, minute=10, text=long_alpha, note_id="NOTE-200A"),
        _tiny_report_row(
            200, minute=120,
            text="Follow-up chest CT ZULUMARKER shows resolving consolidation.",
            note_id="NOTE-200B",
        ),
        _tiny_report_row(400, minute=30, text=float("nan"), note_id="NOTE-400-NAN"),
        _tiny_report_row(400, minute=10000, text="out-of-window CT abdomen.",
                         note_id="NOTE-400-OOW"),
    ]
    reports = pd.DataFrame(rows)
    return cohort, reports, cfg


# --------------------------------------------------------------------------- #
# Fixture-backed environment — 50-stay end-to-end
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def fixture_cohort(cfg):
    return load_cohort(cfg.paths.cohort_csv)


@pytest.fixture(scope="module")
def fixture_reports(cfg):
    return pd.read_csv(cfg.paths.radiology_csv)


@pytest.fixture(scope="module")
def fixture_result(cfg, fixture_cohort, fixture_reports, tokenizer) -> RadiologyExtractionResult:
    return extract_radiology(
        fixture_reports, fixture_cohort, cfg, tokenizer=tokenizer
    )


# --------------------------------------------------------------------------- #
# Contract tests
# --------------------------------------------------------------------------- #


def test_fixture_output_shapes_and_dtypes(fixture_result, fixture_cohort, cfg):
    r = fixture_result
    n = len(fixture_cohort)
    max_len = cfg.radiology.max_length
    assert r.token_ids.shape == (n, max_len)
    assert r.attention_mask.shape == (n, max_len)
    assert r.has_report.shape == (n,)
    assert r.token_ids.dtype == torch.int64
    assert r.attention_mask.dtype == torch.int64
    assert r.has_report.dtype == torch.int64
    assert len(r.stay_ids) == n
    # Mask values are 0/1 only.
    assert set(torch.unique(r.attention_mask).tolist()).issubset({0, 1})
    assert set(torch.unique(r.has_report).tolist()).issubset({0, 1})


def test_fixture_row_order_matches_cohort(fixture_result, fixture_cohort):
    """Row i of token_ids must correspond to fixture_cohort.iloc[i].stay_id —
    the row-alignment contract the manifest relies on. Labs asserts the
    same invariant for its parquet."""
    expected = fixture_cohort["stay_id"].astype("int64").tolist()
    assert fixture_result.stay_ids == expected


def test_fixture_no_exclusions(fixture_result, fixture_cohort):
    """Informative missingness: every cohort stay appears in the output."""
    assert len(fixture_result.stay_ids) == len(fixture_cohort)
    assert fixture_result.token_ids.shape[0] == len(fixture_cohort)


def test_tokenizer_info_reproducibility(fixture_result, cfg):
    info = fixture_result.tokenizer_info
    assert info["model_name"] == cfg.radiology.model_name
    assert info["max_length"] == cfg.radiology.max_length
    assert info["truncation_side"] == cfg.radiology.truncation_side
    # PAD token id is the one non-PRD invariant the Phase 5 Colab notebook
    # reads back to verify it has the matching vocabulary.
    assert isinstance(info["pad_token_id"], int)


# --------------------------------------------------------------------------- #
# Pipeline-level semantics
# --------------------------------------------------------------------------- #


def test_no_report_stay_is_all_pad_and_zero_mask(tiny_env, tokenizer):
    """PRD §5.3 exact wording: "token_ids = all pad, attention_mask = all
    zeros". Empty-string tokenization would produce [CLS, SEP, pad, …]
    with mask [1, 1, 0, …] — not what §5.3 mandates. Verify the explicit
    overwrite path.
    """
    cohort, reports, cfg = tiny_env
    result = extract_radiology(reports, cohort, cfg, tokenizer=tokenizer)

    row = result.stay_ids.index(300)
    pad_id = result.tokenizer_info["pad_token_id"]
    tokens_300 = result.token_ids[row].tolist()
    mask_300 = result.attention_mask[row].tolist()
    assert all(t == pad_id for t in tokens_300), (
        "no-report stay should be all pad; got CLS/SEP instead"
    )
    assert all(m == 0 for m in mask_300)
    assert result.has_report[row].item() == 0


def test_out_of_window_and_nan_reports_are_dropped(tiny_env, tokenizer):
    """Stay 400 has one NaN report and one out-of-window report; both
    must be dropped, leaving stay 400 effectively reportless."""
    cohort, reports, cfg = tiny_env
    result = extract_radiology(reports, cohort, cfg, tokenizer=tokenizer)

    row = result.stay_ids.index(400)
    pad_id = result.tokenizer_info["pad_token_id"]
    assert result.has_report[row].item() == 0
    assert torch.all(result.token_ids[row] == pad_id)
    assert torch.all(result.attention_mask[row] == 0)


def test_single_report_stay_is_normally_tokenized(tiny_env, tokenizer):
    """Stay 100 has one short report → normal tokenizer output: leading
    ``[CLS]``, trailing ``[SEP]``, no truncation, partial attention mask."""
    cohort, reports, cfg = tiny_env
    result = extract_radiology(reports, cohort, cfg, tokenizer=tokenizer)

    row = result.stay_ids.index(100)
    assert result.has_report[row].item() == 1
    tokens = result.token_ids[row].tolist()
    mask = result.attention_mask[row].tolist()
    assert tokens[0] == result.tokenizer_info["cls_token_id"]
    # Mask: first k positions should be 1, the rest 0. The last non-zero
    # mask position should hold the SEP token.
    last_real = max(i for i, m in enumerate(mask) if m == 1)
    assert tokens[last_real] == result.tokenizer_info["sep_token_id"]
    # After the last real token, both tokens and mask should be padded.
    assert all(m == 0 for m in mask[last_real + 1 :])
    assert all(t == result.tokenizer_info["pad_token_id"] for t in tokens[last_real + 1 :])


def test_left_truncation_preserves_most_recent_report(tiny_env, tokenizer):
    """Stay 200: two reports whose combined tokenization exceeds 512 tokens.

    The first report is ``"alpha " * 700`` (~700 tokens); the second
    contains the distinctive string ``ZULUMARKER``. With
    ``truncation_side="left"`` and ``max_length=512``, the tokenizer
    must keep the tail — i.e. all of report 2's content — and drop the
    head of report 1.

    Asserted:
      - Decoded token_ids contain ``"zulumarker"`` (lowercased by the
        uncased vocabulary).
      - The number of ``alpha`` WordPiece tokens present is *strictly
        less* than in the raw report (left-truncation happened).
      - Attention mask is all 1s (sequence fills the full 512-token
        budget before padding).
    """
    cohort, reports, cfg = tiny_env
    result = extract_radiology(reports, cohort, cfg, tokenizer=tokenizer)

    row = result.stay_ids.index(200)
    ids = result.token_ids[row].tolist()
    mask = result.attention_mask[row].tolist()

    decoded = tokenizer.decode(ids, skip_special_tokens=True)
    assert "zulumarker" in decoded.lower(), (
        f"Expected the most-recent report's ZULUMARKER to survive "
        f"left-truncation, got: {decoded[:200]}..."
    )

    # Raw report 1 alone is ~700 alpha tokens; after left-truncation
    # we should have fewer than 700.
    alpha_id = tokenizer.convert_tokens_to_ids("alpha")
    alpha_count_in_output = sum(1 for t in ids if t == alpha_id)
    assert alpha_count_in_output < 700, (
        f"expected <700 alpha tokens after left-truncation, got {alpha_count_in_output}"
    )
    assert alpha_count_in_output > 0, "some alpha tokens should still be retained from the tail"

    # Full 512-token budget is consumed → every mask position = 1.
    assert all(m == 1 for m in mask), "overlong input should fill max_length with real tokens"


def test_multi_report_chronological_order(tokenizer, cfg):
    """Two reports at minutes=30 (contains ``MARKERFIRST``) and
    minutes=120 (contains ``MARKERSECOND``). Combined text should read
    ``"... MARKERFIRST ... MARKERSECOND ..."`` — i.e. earlier minute
    first. Decoded tokens must mention both, and MARKERFIRST must appear
    before MARKERSECOND (input_ids index).
    """
    start = pd.Timestamp("2180-01-01 00:00:00")
    base_stay = {
        "intime": start,
        "outtime": start + pd.Timedelta(hours=24),
        "window_start": start,
        "window_end": start + pd.Timedelta(hours=3),
        "obs_hours": 3,
        "label": 0,
        "time_to_sepsis_hrs": np.nan,
        "age": 60,
        "los_hours": 24.0,
    }
    cohort = pd.DataFrame(
        [{"stay_id": 500, "subject_id": 5, "hadm_id": 5, "split": "train", **base_stay}]
    )
    reports = pd.DataFrame(
        [
            _tiny_report_row(500, minute=120, text="Second study, MARKERSECOND present."),
            _tiny_report_row(500, minute=30, text="First study, MARKERFIRST present."),
        ]
    )
    result = extract_radiology(reports, cohort, cfg, tokenizer=tokenizer)
    ids = result.token_ids[0].tolist()
    decoded = tokenizer.decode(ids, skip_special_tokens=True).lower()
    assert "markerfirst" in decoded
    assert "markersecond" in decoded
    assert decoded.index("markerfirst") < decoded.index("markersecond"), (
        "multi-report concat order is not chronological"
    )


# --------------------------------------------------------------------------- #
# Artifact I/O
# --------------------------------------------------------------------------- #


def test_save_radiology_outputs_round_trip(tmp_path, fixture_result):
    paths = save_radiology_outputs(fixture_result, tmp_path)
    for key, path in paths.items():
        assert path.exists(), f"{key} missing at {path}"

    reloaded_ids = load_tensor(paths["token_ids"])
    reloaded_mask = load_tensor(paths["attention_mask"])
    reloaded_stay_ids = load_tensor(paths["stay_ids"])
    reloaded_has = load_tensor(paths["has_report"])

    assert torch.equal(reloaded_ids, fixture_result.token_ids)
    assert torch.equal(reloaded_mask, fixture_result.attention_mask)
    assert reloaded_stay_ids.tolist() == fixture_result.stay_ids
    assert torch.equal(reloaded_has, fixture_result.has_report)

    info = read_json(paths["tokenizer_info"])
    assert info == fixture_result.tokenizer_info
    # On-disk JSON keys are sorted per .cursorrules.
    assert list(info.keys()) == sorted(info.keys())
