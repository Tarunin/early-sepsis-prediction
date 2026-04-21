"""Tests for :mod:`sepsis_features.config`.

Uses the real ``config.yaml`` at the project root as the primary fixture;
synthesizes broken variants in tmp_path for the negative cases.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from sepsis_features.config import Config, load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def test_load_real_config_returns_typed_object() -> None:
    cfg = load_config(CONFIG_PATH)

    assert isinstance(cfg, Config)
    assert cfg.window.max_bins == 21
    assert cfg.window.min_duration_hours == 3
    assert cfg.window.max_duration_hours == 21
    assert cfg.window.lead_time_hours == 3

    # splits block reflects the §6.2 rewrite
    assert cfg.splits.source == "cohort_column"
    assert cfg.splits.column_name == "split"
    assert set(cfg.splits.expected_values) == {"train", "val", "test"}
    assert cfg.splits.target_ratios == {"train": 0.70, "val": 0.10, "test": 0.20}
    assert cfg.splits.tolerance.ratio_abs == 0.05
    assert cfg.splits.tolerance.positive_rate_spread == 0.02


def test_vital_and_lab_names_present() -> None:
    """Every PRD §5.1 / §5.2 feature must be nameable from config alone."""
    cfg = load_config(CONFIG_PATH)

    expected_vitals = {"HR", "RR", "SpO2", "MAP", "SBP", "Temp_F"}
    assert set(cfg.vitals.features) == expected_vitals

    assert set(cfg.vitals.gcs.components) == {"GCS_eye", "GCS_verbal", "GCS_motor"}
    assert cfg.vitals.deltas == ["HR", "RR", "SpO2"]

    expected_labs = {"Lactate", "WBC", "Creatinine", "Platelets"}
    assert set(cfg.labs.features) == expected_labs


def test_vital_clip_ranges_are_2_element_ordered_lists() -> None:
    """Guards the shape assumed by the clip filter in vitals.py (PRD §5.1)."""
    cfg = load_config(CONFIG_PATH)
    for name, spec in cfg.vitals.features.items():
        assert len(spec.clip) == 2, f"{name}.clip must be [min, max]"
        assert spec.clip[0] < spec.clip[1], f"{name}.clip must be ordered (min < max)"


def test_paths_resolve_to_absolute() -> None:
    cfg = load_config(CONFIG_PATH)
    for field in ("raw_dir", "cohort_csv", "vitals_csv", "labs_csv", "radiology_csv"):
        path: Path = getattr(cfg.paths, field)
        assert path.is_absolute(), f"{field} should be absolute; got {path}"


def test_project_root_is_config_parent() -> None:
    cfg = load_config(CONFIG_PATH)
    assert cfg.project_root == CONFIG_PATH.parent.resolve()


def test_load_config_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_load_config_rejects_unknown_field(tmp_path: Path) -> None:
    """Strict schema (extra='forbid'): typos or stale keys must fail loudly."""
    with CONFIG_PATH.open("r") as fp:
        good = yaml.safe_load(fp)
    good["window"]["max_binzz"] = 21  # deliberate typo
    bad_path = tmp_path / "config.yaml"
    with bad_path.open("w") as fp:
        yaml.safe_dump(good, fp)

    with pytest.raises(ValidationError):
        load_config(bad_path)


def test_load_config_rejects_missing_required_field(tmp_path: Path) -> None:
    with CONFIG_PATH.open("r") as fp:
        good = yaml.safe_load(fp)
    del good["window"]["lead_time_hours"]
    bad_path = tmp_path / "config.yaml"
    with bad_path.open("w") as fp:
        yaml.safe_dump(good, fp)

    with pytest.raises(ValidationError):
        load_config(bad_path)
