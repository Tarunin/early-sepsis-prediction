#!/usr/bin/env python3
"""Pipeline stage 4/6 — tokenize radiology reports for Bio_ClinicalBERT.

Thin wrapper around :mod:`sepsis_features.cli.extract_radiology`. Usage::

    uv run python scripts/04_extract_radiology.py
    # or, after editable install:
    uv run sepsis-extract-radiology --config config.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sepsis_features.cli.extract_radiology import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
