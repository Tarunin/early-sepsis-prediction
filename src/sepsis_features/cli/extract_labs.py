"""CLI: extract the labs feature table from ``labs_raw.csv``.

Pipeline stage 3 of 6. Reads:
    - ``<processed_dir>/cohort_clean.parquet``
    - ``cfg.paths.labs_csv``
Writes:
    - ``<processed_dir>/labs/features.parquet`` (N, 9: stay_id + 4 values + 4 _miss)
    - ``<processed_dir>/labs/imputation_stats_labs.json``

Usage::

    uv run python scripts/03_extract_labs.py
    # or
    uv run sepsis-extract-labs --config config.yaml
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
from sepsis_features.labs import extract_labs, save_labs_outputs

log = logging.getLogger("sepsis_features.cli.extract_labs")


def main(argv: list[str] | None = None) -> int:
    parser = make_parser(__doc__ or "")
    parser.add_argument(
        "--cohort-parquet",
        type=Path,
        default=None,
        help="Path to cohort_clean.parquet (default: processed_dir/cohort_clean.parquet).",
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
    labs_csv = args.labs_csv or Path(cfg.paths.labs_csv)

    log.info(
        "extract_labs: %s",
        describe_run(
            args.config,
            processed,
            {"cohort": cohort_parquet, "labs_csv": labs_csv},
        ),
    )
    if not cohort_parquet.exists():
        log.error(
            "cohort_clean.parquet missing at %s. Run scripts/01_build_cohort.py first.",
            cohort_parquet,
        )
        return 1

    cohort = pd.read_parquet(cohort_parquet)
    labs_df = pd.read_csv(labs_csv)
    log.info("loaded cohort=%d rows, labs=%d rows", len(cohort), len(labs_df))

    result = extract_labs(labs_df, cohort, cfg)
    written = save_labs_outputs(result, processed)
    log.info(
        "wrote labs features shape=%s to %d artifacts under %s",
        result.features.shape,
        len(written),
        processed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
