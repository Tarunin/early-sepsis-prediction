"""CLI: build + save the pipeline manifest, then re-validate it.

Pipeline stage 6 of 6 (final). Reads every artifact under ``processed_dir``,
asserts the row-alignment contract across all four modalities, writes::

    <processed_dir>/manifest.json

Then re-runs :func:`sepsis_features.manifest.validate_manifest` as a
self-check — if build_manifest succeeds but validate_manifest fails, we
have a bug in one of them (they're supposed to be equivalent). That
self-check is cheap (<0.1s at real scale) and worth the belt-and-braces.

Usage::

    uv run python scripts/06_build_manifest.py
    # or
    uv run sepsis-build-manifest --config config.yaml
"""

from __future__ import annotations

import logging
import sys

from sepsis_features.cli._common import (
    describe_run,
    make_parser,
    resolve_processed_dir,
    setup_logging,
)
from sepsis_features.config import load_config
from sepsis_features.manifest import build_manifest, save_manifest, validate_manifest

log = logging.getLogger("sepsis_features.cli.build_manifest")


def main(argv: list[str] | None = None) -> int:
    parser = make_parser(__doc__ or "")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(cfg, args.log_level)
    processed = resolve_processed_dir(cfg, args.processed_dir)

    log.info("build_manifest: %s", describe_run(args.config, processed, {}))

    manifest = build_manifest(processed)
    path = save_manifest(manifest, processed)
    log.info("wrote manifest.json to %s", path)
    log.info(
        "  n_stays=%d, splits=%s, positive_rate_overall=%.4f",
        manifest.n_stays,
        manifest.splits,
        manifest.positive_rate_overall,
    )

    # Self-check: loading manifest + re-validating paths/row-alignment should
    # be a no-op. If it raises, we have internal pipeline drift.
    validate_manifest(processed)
    log.info("validate_manifest self-check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
