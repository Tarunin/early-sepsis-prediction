"""Shared argparse + logging glue for the CLI modules.

Keeping all six CLIs consistent on ``--config`` / ``--processed-dir`` /
``--log-level`` is worth the tiny bit of indirection here. Every ``main``
calls :func:`make_parser` and :func:`setup_logging` in the same order,
so a user who learns one script knows all six.

Design contract:
    - ``--config`` is the only required-to-be-correct argument. Every
      path the pipeline needs (raw CSVs, processed dir, tokenizer model
      name) is read from the config. This keeps the CLI surface thin —
      users don't have to remember six different ``--vitals-csv`` flags.
    - ``--processed-dir`` overrides ``config.paths.processed_dir`` at
      the CLI layer only. Useful for one-off "dump into /tmp" runs
      without editing the config.
    - ``--log-level`` overrides ``config.logging.level`` similarly.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from sepsis_features.config import Config


def make_parser(description: str) -> argparse.ArgumentParser:
    """Build an argparse parser with the three shared flags.

    Individual CLIs extend the returned parser with script-specific
    arguments (e.g. ``extract_vitals`` may add ``--cohort-parquet``)
    before calling ``parse_args``.
    """
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to config.yaml (default: ./config.yaml).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help=(
            "Output directory for processed artifacts. "
            "Defaults to config.paths.processed_dir."
        ),
    )
    parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Override log level (default: config.logging.level).",
    )
    return parser


_LOGGING_CONFIGURED = False


def setup_logging(cfg: Config, cli_level: str | None = None) -> None:
    """Configure the root logger once per process.

    ``logging.basicConfig`` is a no-op after the first call per Python
    semantics, so repeated invocations (e.g. the e2e test that runs
    every CLI main in one process) don't fight each other. We track the
    ``_LOGGING_CONFIGURED`` flag anyway so we can *upgrade* the level
    on a second call — ``basicConfig`` alone wouldn't.
    """
    global _LOGGING_CONFIGURED
    level_name = (cli_level or cfg.logging.level).upper()
    level = getattr(logging, level_name)
    if not _LOGGING_CONFIGURED:
        logging.basicConfig(level=level, format=cfg.logging.format)
        _LOGGING_CONFIGURED = True
    else:
        logging.getLogger().setLevel(level)


def resolve_processed_dir(cfg: Config, override: Path | None) -> Path:
    """Return ``override`` if non-None, else ``cfg.paths.processed_dir``.

    Always resolved to an absolute path and created if missing — the CLI
    is the layer that guarantees the output directory exists so
    extractors can assume ``save_*_outputs`` will succeed.
    """
    base = override if override is not None else Path(cfg.paths.processed_dir)
    out = base.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


def describe_run(cfg_path: Path, processed_dir: Path, extra: dict[str, Any]) -> str:
    """Format a one-line human summary for the start of each CLI run.

    Extras get interpolated as ``key=value`` pairs — useful for stating
    which input CSV the script is about to read.
    """
    parts = [f"config={cfg_path}", f"processed_dir={processed_dir}"]
    parts.extend(f"{k}={v}" for k, v in extra.items())
    return " | ".join(parts)
