"""CLI: build ``cohort_clean.parquet`` from the raw cohort CSV.

Pipeline stage 1 of 6. Reads ``cfg.paths.cohort_csv``, drops stays that
fail the PRD §5.1 ``window_too_short`` check (duration < 3h), writes::

    <processed_dir>/cohort_clean.parquet
    <processed_dir>/excluded_stays.parquet

Then re-runs the full 10-check integrity suite (PRD §3 + §6.1 + §6.2)
against the cleaned cohort and **fails loudly** if any check fails.
That's the guarantee the downstream extractors rely on: if this script
exits 0, ``cohort_clean.parquet`` is safe to feed into vitals/labs/
radiology/aggregates without per-stay pre-filtering.

Usage::

    uv run python scripts/01_build_cohort.py
    # or, after editable install:
    uv run sepsis-build-cohort --config config.yaml
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from sepsis_features.cli._common import (
    describe_run,
    make_parser,
    resolve_processed_dir,
    setup_logging,
)
from sepsis_features.cohort import (
    build_cohort_clean,
    load_cohort,
    run_all_checks,
)
from sepsis_features.config import load_config
from sepsis_features.io_utils import write_parquet

log = logging.getLogger("sepsis_features.cli.build_cohort")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 on success, non-zero otherwise.

    Exit codes:
        0: cohort_clean.parquet written and all 10 integrity checks passed.
        1: one or more integrity checks failed on the cleaned cohort.
    """
    parser = make_parser(__doc__ or "")
    parser.add_argument(
        "--cohort-csv",
        type=Path,
        default=None,
        help="Override cfg.paths.cohort_csv (default: read from config).",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(cfg, args.log_level)
    processed = resolve_processed_dir(cfg, args.processed_dir)
    cohort_csv = args.cohort_csv or Path(cfg.paths.cohort_csv)

    log.info("build_cohort: %s", describe_run(args.config, processed, {"cohort_csv": cohort_csv}))
    cohort = load_cohort(cohort_csv)
    log.info("loaded %d stays from %s", len(cohort), cohort_csv)

    cohort_clean, excluded = build_cohort_clean(cohort, cfg)
    write_parquet(cohort_clean, processed / "cohort_clean.parquet")
    write_parquet(excluded, processed / "excluded_stays.parquet")
    log.info(
        "wrote cohort_clean.parquet (%d rows) and excluded_stays.parquet (%d rows)",
        len(cohort_clean),
        len(excluded),
    )

    # Post-clean integrity gate. PRD requires this pass to succeed before any
    # extractor runs.
    results = run_all_checks(cohort_clean, cfg)
    n_pass = sum(1 for r in results if r.passed)
    if n_pass != len(results):
        log.error(
            "integrity check FAILED on cohort_clean: %d/%d passed", n_pass, len(results)
        )
        for r in results:
            if not r.passed:
                log.error("  - %s: %s", r.name, r.detail)
        return 1
    log.info("integrity checks passed on cohort_clean: %d/%d", n_pass, len(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
