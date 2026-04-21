"""Radiology feature extraction — per-stay tokenized text for Bio_ClinicalBERT.

Input:  ``Radiology_reports.csv`` with schema ``(stay_id, subject_id,
        note_id, charttime, minutes_from_admission, report_text)`` plus
        the post-integrity cohort (for row alignment).

Output (under ``data/processed/radiology/``)::

    token_ids.pt        — (N, max_length) int64
    attention_mask.pt   — (N, max_length) int64
    stay_ids.pt         — (N,)            int64
    has_report.pt       — (N,)            int64  (1 if ≥1 in-window report)
    tokenizer_info.json — {model_name, max_length, truncation_side, pad_token_id}

Pipeline (PRD §5.3)
-------------------

0. **Strict in-window filter** via :func:`windowing.filter_to_window`.
   Redundant with upstream SQL but the cost of a silent off-by-one is
   post-onset text leakage (sepsis mention in the target window), so we
   keep defense in depth.
1. **Per-stay concatenation.** For each stay, sort reports by
   ``minutes_from_admission`` then ``charttime`` and concatenate
   ``report_text`` with a single space separator.
2. **Batched tokenization** with ``emilyalsentzer/Bio_ClinicalBERT``:
   ``max_length=512``, ``padding="max_length"``, ``truncation=True``,
   ``truncation_side="left"``. Left-truncation is load-bearing — when a
   stay has multiple reports whose combined length exceeds 512 tokens,
   we keep the *most recent* (chronologically last) report rather than
   the first.
3. **Informative missingness, no exclusions.** 62.6% of cohort stays
   have zero in-window reports in the April 2026 regen — more than labs.
   Per PRD §5.3 "Stays with no report: token_ids = all pad,
   attention_mask = all zeros" and the ``has_report`` flag = 0. The
   downstream Late Fusion head reads ``has_report`` as the missingness
   channel for this modality.
4. **Row alignment**: output tensors are indexed by cohort position, not
   by ``stay_id`` value. Asserted at the end of :func:`extract_radiology`.

Why no embedding forward pass here
----------------------------------
PRD §7 pins the ClinicalBERT forward pass to a free Colab T4
(~15–30 min for 35k reports, batch size 32). Running it locally on CPU
would be ~30+ min per feature-engineering iteration, which kills the
loop. This module emits ``token_ids`` + ``attention_mask`` only. The
Colab notebook in Phase 5 consumes those and writes back
``cls_embeddings.pt``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

from sepsis_features.config import Config
from sepsis_features.io_utils import save_tensor, write_json
from sepsis_features.windowing import filter_to_window

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

STAY_ID_COL: str = "stay_id"
MINUTES_COL: str = "minutes_from_admission"
CHARTTIME_COL: str = "charttime"
TEXT_COL_DEFAULT: str = "report_text"
REPORT_SEPARATOR: str = " "


# --------------------------------------------------------------------------- #
# Public result type
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RadiologyExtractionResult:
    """Output of :func:`extract_radiology`.

    Attributes:
        token_ids: (N, max_length) ``torch.int64`` — batched tokenizer
            output. Row i corresponds to ``cohort.iloc[i]``.
        attention_mask: (N, max_length) ``torch.int64`` — 1 where the
            position contains a real (non-pad) token, 0 elsewhere.
        stay_ids: length-N list of stay_ids in cohort order. Redundant
            with ``cohort["stay_id"]`` but required to satisfy the same
            contract vitals/labs provide — the manifest check can
            validate all three modalities against a single cohort column.
        has_report: (N,) ``torch.int64`` — 1 if the stay had ≥1 in-window
            report, 0 otherwise. Equivalent to the ``_miss`` channels in
            vitals/labs (inverted polarity: 0 = "was missing"). Late
            Fusion will consume this as the per-stay missingness flag.
        tokenizer_info: reproducibility metadata saved alongside the
            tensors so the downstream Colab notebook is guaranteed to
            use the matching vocabulary and special tokens.
    """

    token_ids: torch.Tensor
    attention_mask: torch.Tensor
    stay_ids: list[int]
    has_report: torch.Tensor
    tokenizer_info: dict[str, int | str]


# --------------------------------------------------------------------------- #
# Per-stay concatenation
# --------------------------------------------------------------------------- #


def _concat_reports_per_stay(
    reports: pd.DataFrame, cohort: pd.DataFrame, text_col: str
) -> tuple[list[str], list[int]]:
    """Return ``(texts, has_report)`` aligned to ``cohort`` row order.

    - ``texts[i]`` is the chronologically concatenated, in-window report
      text for ``cohort.iloc[i]``, or ``""`` if the stay had no reports.
    - ``has_report[i]`` is 1 iff the stay had ≥1 non-empty report row.

    Notes:
        - Rows with NaN ``report_text`` are dropped before concatenation
          (``str.cat`` would otherwise produce ``"report1 nan report3"``).
        - Sort is mergesort (stable), primary key
          ``minutes_from_admission``, secondary key ``charttime`` — same
          ordering convention as labs for deterministic tiebreaks.
    """
    reports = reports.copy()
    reports = reports[reports[text_col].notna()]
    if len(reports) == 0:
        return ["" for _ in range(len(cohort))], [0] * len(cohort)

    sort_cols = [STAY_ID_COL, MINUTES_COL]
    if CHARTTIME_COL in reports.columns:
        sort_cols.append(CHARTTIME_COL)
    reports = reports.sort_values(sort_cols, kind="mergesort")

    # Concatenate text per stay. groupby().agg(join) over arbitrary-length
    # strings is fine — the ~52k-stay / ~25k-report scale is negligible.
    concat = (
        reports.groupby(STAY_ID_COL)[text_col]
        .agg(lambda s: REPORT_SEPARATOR.join(s.astype(str)))
    )

    concat_map = concat.to_dict()
    texts: list[str] = []
    has_report: list[int] = []
    for sid in cohort[STAY_ID_COL].astype("int64"):
        text = concat_map.get(int(sid))
        if text is None or text == "":
            texts.append("")
            has_report.append(0)
        else:
            texts.append(text)
            has_report.append(1)
    return texts, has_report


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #


def extract_radiology(
    reports_df: pd.DataFrame,
    cohort: pd.DataFrame,
    cfg: Config,
    *,
    tokenizer=None,  # optional injection for tests; real use auto-loads
) -> RadiologyExtractionResult:
    """Tokenize radiology reports for Bio_ClinicalBERT, one row per cohort stay.

    Args:
        reports_df: long-format radiology frame with ``stay_id``,
            ``minutes_from_admission``, ``charttime``, and the text
            column named by ``cfg.radiology.text_column``.
        cohort: post-integrity cohort DataFrame (same contract as labs).
        cfg: validated :class:`~sepsis_features.config.Config`.
        tokenizer: optional pre-loaded HuggingFace tokenizer, used by
            tests to avoid hitting the HF cache. If ``None``, the
            ``cfg.radiology.model_name`` tokenizer is auto-loaded.

    Returns:
        :class:`RadiologyExtractionResult` with tensors on CPU.

    Raises:
        AssertionError: if row count or ``stay_id`` ordering doesn't
            match the input cohort — same contract labs provides.
    """
    text_col = cfg.radiology.text_column

    # Step 0: strict in-window filter.
    filtered = filter_to_window(
        reports_df,
        cohort,
        stay_id_col=STAY_ID_COL,
        minutes_col=MINUTES_COL,
    )

    # Step 1: per-stay chronological concatenation, aligned to cohort order.
    texts, has_report_list = _concat_reports_per_stay(filtered, cohort, text_col)

    # Step 2: tokenize. Lazy-import transformers so this module can be
    # imported without the HF stack being warm.
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            cfg.radiology.model_name, use_fast=True
        )

    # truncation_side="left" is load-bearing per PRD §5.3: for stays with
    # many reports, keeping the tail (most recent report) is what lets
    # the LF head see the chronologically closest context to the window
    # end. HuggingFace requires this be set on the tokenizer instance,
    # not via __call__ kwargs, in older versions — set it explicitly.
    tokenizer.truncation_side = cfg.radiology.truncation_side

    max_length = int(cfg.radiology.max_length)
    encoded = tokenizer(
        texts,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    token_ids = encoded["input_ids"].to(dtype=torch.int64, device="cpu")
    attention_mask = encoded["attention_mask"].to(dtype=torch.int64, device="cpu")

    # Step 3: zero out the no-report rows per PRD §5.3 — "token_ids = all
    # pad, attention_mask = all zeros". Empty-string tokenizer output
    # would give [CLS, SEP, pad, pad, …] with mask [1, 1, 0, …] which is
    # not what §5.3 mandates. Overwrite in-place.
    has_report = torch.tensor(has_report_list, dtype=torch.int64)
    no_report_rows = has_report == 0
    if no_report_rows.any():
        pad_id = int(tokenizer.pad_token_id)
        token_ids[no_report_rows] = pad_id
        attention_mask[no_report_rows] = 0

    # Row alignment contract (same as labs.extract_labs).
    n = len(cohort)
    assert token_ids.shape == (n, max_length), (
        f"token_ids shape {tuple(token_ids.shape)} != expected ({n}, {max_length})"
    )
    assert attention_mask.shape == (n, max_length)
    stay_ids = cohort[STAY_ID_COL].astype("int64").tolist()
    assert len(stay_ids) == n

    tokenizer_info: dict[str, int | str] = {
        "model_name": cfg.radiology.model_name,
        "max_length": max_length,
        "truncation_side": cfg.radiology.truncation_side,
        "pad_token_id": int(tokenizer.pad_token_id),
        "cls_token_id": int(tokenizer.cls_token_id),
        "sep_token_id": int(tokenizer.sep_token_id),
    }

    return RadiologyExtractionResult(
        token_ids=token_ids,
        attention_mask=attention_mask,
        stay_ids=stay_ids,
        has_report=has_report,
        tokenizer_info=tokenizer_info,
    )


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #


def save_radiology_outputs(
    result: RadiologyExtractionResult, processed_dir: Path
) -> dict[str, Path]:
    """Persist radiology tensors and tokenizer metadata.

    Writes under ``processed_dir / "radiology"``::

        token_ids.pt         (N, max_length) int64
        attention_mask.pt    (N, max_length) int64
        stay_ids.pt          (N,)            int64
        has_report.pt        (N,)            int64
        tokenizer_info.json  reproducibility metadata

    :func:`io_utils.save_tensor` enforces the CPU-only rule.
    """
    processed_dir = Path(processed_dir)
    rad_dir = processed_dir / "radiology"
    rad_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "token_ids": rad_dir / "token_ids.pt",
        "attention_mask": rad_dir / "attention_mask.pt",
        "stay_ids": rad_dir / "stay_ids.pt",
        "has_report": rad_dir / "has_report.pt",
        "tokenizer_info": rad_dir / "tokenizer_info.json",
    }
    save_tensor(result.token_ids, paths["token_ids"])
    save_tensor(result.attention_mask, paths["attention_mask"])
    save_tensor(torch.tensor(result.stay_ids, dtype=torch.int64), paths["stay_ids"])
    save_tensor(result.has_report, paths["has_report"])
    write_json(result.tokenizer_info, paths["tokenizer_info"])
    return paths
