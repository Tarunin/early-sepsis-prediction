"""Typed configuration loader for the sepsis feature pipeline.

All modality name mappings, clip ranges, splits tolerances, and path roots
live in ``config.yaml`` at the project root. This module deserializes that
YAML into a frozen Pydantic model so every downstream module has a single,
type-checked place to look.

Design choices
--------------
1. **Strict schema (`extra="forbid"`).** Typos in config.yaml are caught at
   load time — cheap upfront pain, no silent "someone renamed a field and
   now the extractor reads `None`" bugs.
2. **Relative paths resolved at load time.** Callers always see absolute
   ``pathlib.Path`` objects via ``cfg.paths.cohort_csv`` etc. `.cursorrules`
   forbids hardcoded paths; this is the one canonical place they originate.
3. **No module-level singleton.** Callers pass ``cfg`` explicitly so unit
   tests can inject alternate config files. The caching helper
   ``load_config()`` still reads the default once per process.

Clinical note:
    The :attr:`SplitsConfig.tolerance.positive_rate_spread` field is the
    teeth of stratification — see PRD §6.2. If you're tempted to raise it
    above 0.02, remember: the goal is that train/val/test prevalence agree
    to within 2 percentage points so evaluation metrics are comparable.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Frozen(BaseModel):
    """Base class enforcing strict validation across every config section."""

    model_config = ConfigDict(extra="forbid", frozen=False, populate_by_name=True)


class PathsConfig(_Frozen):
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    cohort_csv: Path
    vitals_csv: Path
    labs_csv: Path
    radiology_csv: Path


class CohortColumnConfig(_Frozen):
    key_columns: list[str]
    time_columns: list[str]
    label_column: str
    regression_target: str


class WindowConfig(_Frozen):
    min_duration_hours: int
    max_duration_hours: int
    bin_minutes: int
    max_bins: int
    padding_side: str
    lead_time_hours: int


class ExclusionsConfig(_Frozen):
    min_age: int
    min_icu_los_hours: int
    min_time_to_sepsis_hrs: int
    max_time_to_sepsis_hrs: int


class NegativeWindowMatching(_Frozen):
    strategy: str
    seed: int


class ExpectedCounts(_Frozen):
    positives: int
    negatives: int
    total: int
    positive_rate: float


class CohortRegenerationConfig(_Frozen):
    exclusions: ExclusionsConfig
    negative_window_matching: NegativeWindowMatching
    expected_counts: ExpectedCounts


class SplitsTolerance(_Frozen):
    ratio_abs: float
    positive_rate_spread: float


class SplitsConfig(_Frozen):
    source: str
    column_name: str
    expected_values: list[str]
    target_ratios: dict[str, float]
    tolerance: SplitsTolerance
    group_by: str


class VitalFeatureSpec(_Frozen):
    source: str
    clip: list[float]  # inclusive [min, max]
    units: str


class LabFeatureSpec(_Frozen):
    source: str
    cap: float
    units: str


class GCSComponentSpec(_Frozen):
    source: str
    range: list[int]  # inclusive [min, max]


class GCSConfig(_Frozen):
    components: dict[str, GCSComponentSpec]


class VitalsConfig(_Frozen):
    features: dict[str, VitalFeatureSpec]
    gcs: GCSConfig
    deltas: list[str]
    exclude_reason_no_vitals: str


class LabsConfig(_Frozen):
    features: dict[str, LabFeatureSpec]


class RadiologyConfig(_Frozen):
    text_column: str
    model_name: str
    max_length: int
    multi_report_strategy: str
    truncation_side: str


class BaselineAggregatesConfig(_Frozen):
    stats: list[str]


class LoggingConfig(_Frozen):
    level: str
    format: str


class Config(_Frozen):
    paths: PathsConfig
    cohort: CohortColumnConfig
    window: WindowConfig
    cohort_regeneration: CohortRegenerationConfig
    splits: SplitsConfig
    vitals: VitalsConfig
    labs: LabsConfig
    radiology: RadiologyConfig
    baseline_aggregates: BaselineAggregatesConfig
    logging: LoggingConfig

    # Not in YAML — resolved at load time; absolute path to the project root
    # (the directory containing config.yaml). All relative paths above are
    # normalized to absolute against this root.
    project_root: Path = Field(default_factory=Path.cwd)


def _default_config_path() -> Path:
    """Default config.yaml location: the repo root (2 levels above this file).

    ``src/sepsis_features/config.py`` → parents[2] = project root.
    """
    return Path(__file__).resolve().parents[2] / "config.yaml"


def _resolve_paths(paths: PathsConfig, project_root: Path) -> PathsConfig:
    """Convert each relative Path in ``paths`` to an absolute Path rooted at ``project_root``."""
    data: dict[str, Any] = paths.model_dump()
    for key, value in data.items():
        candidate = Path(value)
        data[key] = candidate if candidate.is_absolute() else (project_root / candidate).resolve()
    return PathsConfig.model_validate(data)


def load_config(config_path: Path | str | None = None) -> Config:
    """Load, validate, and path-normalize ``config.yaml``.

    Args:
        config_path: Optional explicit path to a config file. If ``None``,
            uses the repo-root ``config.yaml`` (two levels above this file).
            Accepts ``str`` or ``Path``; coerced internally.

    Returns:
        A fully validated :class:`Config` whose ``paths`` fields are absolute.

    Raises:
        FileNotFoundError: if ``config_path`` does not exist.
        pydantic.ValidationError: if the YAML violates the schema
            (missing keys, unknown keys, or wrong types).

    Clinical note:
        This is the only function in the repo that reads ``config.yaml``
        from disk; every other module receives a :class:`Config` instance
        via dependency injection. That keeps the rest of the pipeline
        unit-testable with in-memory config overrides.
    """
    path = Path(config_path) if config_path is not None else _default_config_path()
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"config.yaml not found at {path}")

    with path.open("r") as fp:
        raw = yaml.safe_load(fp)

    cfg = Config.model_validate(raw)
    cfg.paths = _resolve_paths(cfg.paths, project_root=path.parent)
    cfg.project_root = path.parent
    return cfg


@lru_cache(maxsize=1)
def cached_config() -> Config:
    """Load the default config once and cache it for the life of the process.

    Use this in scripts / CLI entry points; use :func:`load_config` directly
    in tests so each test gets a fresh instance.
    """
    return load_config()
