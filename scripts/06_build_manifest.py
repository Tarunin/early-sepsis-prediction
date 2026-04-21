#!/usr/bin/env python3
"""Pipeline stage 6/6 — build + validate the manifest.

Thin wrapper around :mod:`sepsis_features.cli.build_manifest`. Usage::

    uv run python scripts/06_build_manifest.py
    # or, after editable install:
    uv run sepsis-build-manifest --config config.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sepsis_features.cli.build_manifest import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
