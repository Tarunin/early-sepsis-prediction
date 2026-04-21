#!/usr/bin/env python3
"""Pipeline stage 5/6 — extract baseline aggregates matrix.

Thin wrapper around :mod:`sepsis_features.cli.extract_aggregates`. Usage::

    uv run python scripts/05_extract_aggregates.py
    # or, after editable install:
    uv run sepsis-extract-aggregates --config config.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sepsis_features.cli.extract_aggregates import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
