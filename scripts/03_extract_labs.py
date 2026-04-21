#!/usr/bin/env python3
"""Pipeline stage 3/6 — extract labs features.

Thin wrapper around :mod:`sepsis_features.cli.extract_labs`. Usage::

    uv run python scripts/03_extract_labs.py
    # or, after editable install:
    uv run sepsis-extract-labs --config config.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sepsis_features.cli.extract_labs import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
