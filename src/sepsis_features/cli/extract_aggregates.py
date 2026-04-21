"""CLI: extract the baseline per-stay aggregates matrix.

Pipeline stage 5 of 6. Reads:
    - ``<processed_dir>/cohort_clean.parquet``
    - ``cfg.paths.vitals_csv`` (re-read from raw, NOT vitals.pt)
    - ``cfg.paths.labs_csv`` (re-read from raw, NOT labs/features.parquet)
Writes:
    - ``<processed_dir>/baseline/aggregates.parquet`` (N, 69 columns)
    - ``<processed_dir>/baseline/imputation_stats_aggregates.json``

Design note:
    Aggregates deliberately re-read the raw CSVs rather than depending
    on vitals.pt / labs/features.parquet. This keeps the baseline feature
    matrix independent of deep-learning-path preprocessing choices (e.g.,
    forward-fill imputation) — the sklearn models see data closer to its
    original form.

Usage::

    uv run python scripts/05_extract_aggregates.py
    # or
    uv run sepsis-extract-aggregates --config config.yaml
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

from sepsis_features.aggregates import extract_aggregates, save_aggregates_outputs
from sepsis_features.cli._common import (
    describe_run,
    make_parser,
    resolve_processed_dir,
    setup_logging,
)
from sepsis_features.config import load_config

log = logging.getLogger("sepsis_features.cli.extract_aggregates")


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
    parser.add_argument(
        "--labs-csv",
        type=Path,
        default=None,
        help="Override cfg.paths.labs_csv (default: read from config).",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(cfg, args.log_level)
    processed = resolve_processed_dir(cfg, args.processed_dir)
    cohort_parquet = args.cohort_parquet or (processed / "cohort_clean.parquet")
    vitals_csv = args.vitals_csv or Path(cfg.paths.vitals_csv)
    labs_csv = args.labs_csv or Path(cfg.paths.labs_csv)

    log.info(
        "extract_aggregates: %s",
        describe_run(
            args.config,
            processed,
            {"cohort": cohort_parquet, "vitals_csv": vitals_csv, "labs_csv": labs_csv},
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
    labs_df = pd.read_csv(labs_csv)
    log.info(
        "loaded cohort=%d rows, vitals=%d rows, labs=%d rows",
        len(cohort),
        len(vitals_df),
        len(labs_df),
    )

    result = extract_aggregates(vitals_df, labs_df, cohort, cfg)
    written = save_aggregates_outputs(result, processed)
    log.info(
        "wrote aggregates features shape=%s to %d artifacts under %s",
        result.features.shape,
        len(written),
        processed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
