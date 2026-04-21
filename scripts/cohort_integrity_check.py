"""Cohort integrity check (thin CLI wrapper).

Runs all 10 PRD §3 + §6.1 + §6.2 integrity checks against a cohort CSV and
prints a pass/fail table. All check logic lives in
``sepsis_features.cohort`` (DRY); this script is only the CLI boundary.

Two-stage integrity flow
------------------------
This check is designed to run **twice** per pipeline invocation:

    # Stage 1 — against the RAW cohort from upstream SQL:
    uv run python scripts/cohort_integrity_check.py --data-dir data/raw

On real data this is expected to FAIL the
``window_duration_in_[3,21]h`` check, flagging the ~20 positive stays
whose upstream ``time_to_sepsis_hrs`` fell below PRD §6.1's 6h floor. That
failure is the signal for the next step:

    # Stage 2 — run the cohort builder, which drops those stays:
    uv run python scripts/01_build_cohort.py

    # Stage 3 — re-check the PROCESSED cohort:
    uv run python scripts/cohort_integrity_check.py --data-dir data/processed

Stage 3 must pass before any feature extractor runs. Scripts
``03_extract_vitals.py`` onward refuse to start if ``cohort_clean.parquet``
was not produced by a clean integrity pass.

Exit codes: 0 if all checks pass, 1 otherwise.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Make src/ importable without requiring an editable install.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sepsis_features.cohort import CheckResult, load_cohort, run_all_checks  # noqa: E402
from sepsis_features.config import load_config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("cohort_integrity_check")


def print_report(results: list[CheckResult]) -> None:
    name_w = max(len(result.name) for result in results)
    print()
    print(f"  {'CHECK':<{name_w}}   STATUS   DETAIL")
    print(f"  {'-' * name_w}   ------   ------")
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(f"  {result.name:<{name_w}}   {status:<6}   {result.detail}")
    n_pass = sum(1 for r in results if r.passed)
    print()
    print(f"  {n_pass}/{len(results)} checks passed.")
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "tests" / "fixtures" / "data",
        help="Directory containing cohort.csv (default: tests/fixtures/data).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cohort_path = (args.data_dir / "cohort.csv").resolve()

    log.info("Loading cohort from %s", cohort_path)
    cohort = load_cohort(cohort_path)
    cfg = load_config()
    results = run_all_checks(cohort, cfg)
    print_report(results)

    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
