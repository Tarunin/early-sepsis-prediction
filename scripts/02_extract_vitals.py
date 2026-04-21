#!/usr/bin/env python3
"""Pipeline stage 2/6 — extract vitals features.

Thin wrapper around :mod:`sepsis_features.cli.extract_vitals`. Usage::

    uv run python scripts/02_extract_vitals.py
    # or, after editable install:
    uv run sepsis-extract-vitals --config config.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sepsis_features.cli.extract_vitals import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
