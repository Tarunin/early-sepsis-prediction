"""CLI: extract the vitals feature tensor from ``vitals_raw.csv``.

Pipeline stage 2 of 6. Reads:
    - ``<processed_dir>/cohort_clean.parquet``
    - ``cfg.paths.vitals_csv``
Writes (under ``processed_dir / "vitals"``):
    - ``vitals.pt`` (N, 21, 20) float32
    - ``lengths.pt`` (N,) int64
    - ``vitals_stay_ids.parquet``
    - ``feature_names.json``
    - ``imputation_stats_vitals.json``

Row order matches ``cohort_clean.parquet["stay_id"]`` — this is the
invariant the manifest enforces.

Usage::

    uv run python scripts/02_extract_vitals.py
    # or
    uv run sepsis-extract-vitals --config config.yaml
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
from sepsis_features.vitals import extract_vitals, save_vitals_outputs

log = logging.getLogger("sepsis_features.cli.extract_vitals")


def main(argv: list[str] | None = None) -> int:
    parser = make_parser(__doc__ or "")
    parser.add_argument(
        "--cohort-parquet",
        type=Path,
        default=None,
        help="Path to cohort_clean.parquet (default: processed_dir/cohort_clean.parquet).",
    )
    parser.add_argument(
        "--vitals-csv",
        type=Path,
        default=None,
        help="Override cfg.paths.vitals_csv (default: read from config).",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(cfg, args.log_level)
    processed = resolve_processed_dir(cfg, args.processed_dir)
    cohort_parquet = args.cohort_parquet or (processed / "cohort_clean.parquet")
    vitals_csv = args.vitals_csv or Path(cfg.paths.vitals_csv)

    log.info(
        "extract_vitals: %s",
        describe_run(
            args.config,
            processed,
            {"cohort": cohort_parquet, "vitals_csv": vitals_csv},
        ),
    )
    if not cohort_parquet.exists():
        log.error(
            "cohort_clean.parquet missing at %s. Run scripts/01_build_cohort.py first.",
            cohort_parquet,
        )
        return 1

    cohort = pd.read_parquet(cohort_parquet)
    vitals_df = pd.read_csv(vitals_csv)
    log.info("loaded cohort=%d rows, vitals=%d rows", len(cohort), len(vitals_df))

    result = extract_vitals(vitals_df, cohort, cfg)
    written = save_vitals_outputs(result, processed)
    log.info(
        "wrote vitals features shape=%s to %d artifacts under %s",
        tuple(result.features.shape),
        len(written),
        processed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
