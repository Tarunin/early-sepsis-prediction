#!/usr/bin/env python3
"""Pipeline stage 1/6 — build cohort_clean.parquet.

Thin wrapper around :mod:`sepsis_features.cli.build_cohort`. See that
module's docstring for the full contract. This file exists so the
numbered ``scripts/NN_*.py`` sequence reads top-to-bottom as "run these
in order" without requiring the package to be installed.

Usage (no install needed)::

    uv run python scripts/01_build_cohort.py

Usage (after ``uv pip install -e .``)::

    uv run sepsis-build-cohort --config config.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sepsis_features.cli.build_cohort import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
