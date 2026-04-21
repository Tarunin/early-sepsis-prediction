"""CLI: tokenize radiology reports with Bio_ClinicalBERT.

Pipeline stage 4 of 6. Reads:
    - ``<processed_dir>/cohort_clean.parquet``
    - ``cfg.paths.radiology_csv``
Writes (under ``<processed_dir>/radiology/``):
    - ``token_ids.pt`` (N, 512) int64
    - ``attention_mask.pt`` (N, 512) int64
    - ``stay_ids.pt`` (N,) int64
    - ``has_report.pt`` (N,) int64 — informative-missingness flag
    - ``tokenizer_info.json`` — model_name + vocab size; read by Phase 5
      Colab notebook to assert vocab parity before running ClinicalBERT.

This script only *tokenizes* — it does NOT run ClinicalBERT's forward
pass locally (CPU would take ~30min on 52k stays). Embeddings happen in
``notebooks/99_colab_clinicalbert.ipynb`` on a T4.

Usage::

    uv run python scripts/04_extract_radiology.py
    # or
    uv run sepsis-extract-radiology --config config.yaml
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

from sepsis_features.cli._common import (
    describe_run,
    make_parser,
    resolve_processed_dir,
    setup_logging,
)
from sepsis_features.config import load_config
from sepsis_features.radiology import extract_radiology, save_radiology_outputs

log = logging.getLogger("sepsis_features.cli.extract_radiology")


def main(argv: list[str] | None = None) -> int:
    parser = make_parser(__doc__ or "")
    parser.add_argument(
        "--cohort-parquet",
        type=Path,
        default=None,
        help="Path to cohort_clean.parquet (default: processed_dir/cohort_clean.parquet).",
    )
    parser.add_argument(
        "--radiology-csv",
        type=Path,
        default=None,
        help="Override cfg.paths.radiology_csv (default: read from config).",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(cfg, args.log_level)
    processed = resolve_processed_dir(cfg, args.processed_dir)
    cohort_parquet = args.cohort_parquet or (processed / "cohort_clean.parquet")
    rad_csv = args.radiology_csv or Path(cfg.paths.radiology_csv)

    log.info(
        "extract_radiology: %s",
        describe_run(
            args.config,
            processed,
            {"cohort": cohort_parquet, "radiology_csv": rad_csv},
        ),
    )
    if not cohort_parquet.exists():
        log.error(
            "cohort_clean.parquet missing at %s. Run scripts/01_build_cohort.py first.",
            cohort_parquet,
        )
        return 1

    cohort = pd.read_parquet(cohort_parquet)
    reports_df = pd.read_csv(rad_csv)
    log.info("loaded cohort=%d rows, radiology=%d rows", len(cohort), len(reports_df))

    # Let extract_radiology auto-load the tokenizer from HF cache. The
    # heavy import + download (~200MB the first time) is inside that
    # function — we don't want to pay it in Python startup.
    result = extract_radiology(reports_df, cohort, cfg)
    written = save_radiology_outputs(result, processed)
    log.info(
        "wrote radiology token_ids shape=%s to %d artifacts under %s",
        tuple(result.token_ids.shape),
        len(written),
        processed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
