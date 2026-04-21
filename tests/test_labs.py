"""Unit tests for sepsis_features.labs.

Organization mirrors test_vitals.py:

1. Fixtures — a tiny hand-built environment for edge cases (no-labs stay,
   last-value semantics, soft cap, out-of-window drop, NaN valuenum) and a
   fixture-backed end-to-end environment.
2. Contract tests — feature name ordering, column set, shapes, dtypes,
   **row-alignment with cohort**.
3. Pipeline tests — soft-cap clipping, last-value-in-window, informative
   missingness for zero-lab stays, NaN valuenums dropped, outside-window
   drops.
4. Governance tests — :func:`splits.get_train_stay_ids` monkeypatch, shared
   imputation stats across splits, loud failure on zero-train-obs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sepsis_features import labs as labs_mod
from sepsis_features.cohort import load_cohort
from sepsis_features.config import load_config
from sepsis_features.labs import (
    LabsExtractionResult,
    build_lab_feature_names,
    extract_labs,
    save_labs_outputs,
)

FIXTURE_CONFIG = Path(__file__).parent.parent / "config.yaml"


# --------------------------------------------------------------------------- #
# Tiny hand-built environment — deterministic coverage of edge cases
# --------------------------------------------------------------------------- #


def _tiny_lab_row(
    stay_id: int,
    minute: int,
    lab_name: str,
    value: float,
    *,
    charttime: str = "2180-01-01 00:00:00",
) -> dict:
    return {
        "subject_id": stay_id % 100,
        "stay_id": stay_id,
        "charttime": charttime,
        "minutes_from_admission": minute,
        "itemid": 0,
        "lab_name": lab_name,
        "valuenum": float(value),
    }


@pytest.fixture(scope="module")
def cfg():
    return load_config(FIXTURE_CONFIG)


@pytest.fixture
def tiny_env(cfg):
    """A 4-stay environment crafted for deterministic edge-case coverage.

    - **stay 100** (split=``train``): four labs, each measured twice. The
      "last value in window" assertion relies on the second reading being
      picked. Also anchors training means for labs.
    - **stay 200** (split=``val``): one Lactate=50.0 reading (**above the
      cap=30.0**). Exercises the soft-cap path — expected clipped value
      is 30.0, not NaN.
    - **stay 300** (split=``test``): zero lab rows at all. Exercises the
      "informative missingness" path: included in the output with values
      = training mean, miss channels = 1.
    - **stay 400** (split=``train``): one Lactate at minute=10000
      (outside the 3-hour window) and one Creatinine with NaN valuenum.
      Both must be dropped; stay 400 becomes effectively zero-lab and
      the row is kept with full imputation.
    """
    start = pd.Timestamp("2180-01-01 00:00:00")
    base_stay = {
        "intime": start,
        "outtime": start + pd.Timedelta(hours=24),
        "window_start": start,
        "window_end": start + pd.Timedelta(hours=3),
        "obs_hours": 3,
        "label": 0,
        "time_to_sepsis_hrs": np.nan,
        "age": 60,
        "los_hours": 24.0,
    }
    cohort = pd.DataFrame(
        [
            {"stay_id": 100, "subject_id": 1, "hadm_id": 1, "split": "train", **base_stay},
            {"stay_id": 200, "subject_id": 2, "hadm_id": 2, "split": "val", **base_stay},
            {"stay_id": 300, "subject_id": 3, "hadm_id": 3, "split": "test", **base_stay},
            {"stay_id": 400, "subject_id": 4, "hadm_id": 4, "split": "train", **base_stay},
        ]
    )

    rows: list[dict] = []
    # stay 100: two readings per lab at minutes 10 and 100. Last should win.
    for lab_name, early, late in [
        ("Lactate", 1.0, 3.0),
        ("White Blood Cells", 7.0, 9.0),
        ("Creatinine", 0.8, 1.2),
        ("Platelet Count", 200.0, 150.0),
    ]:
        rows.append(_tiny_lab_row(100, minute=10, lab_name=lab_name, value=early))
        rows.append(_tiny_lab_row(100, minute=100, lab_name=lab_name, value=late))

    # stay 200: Lactate=50.0 (above cap=30.0).
    rows.append(_tiny_lab_row(200, minute=30, lab_name="Lactate", value=50.0))

    # stay 400: out-of-window Lactate + NaN Creatinine → both dropped.
    rows.append(_tiny_lab_row(400, minute=10000, lab_name="Lactate", value=2.5))
    rows.append(_tiny_lab_row(400, minute=30, lab_name="Creatinine", value=float("nan")))

    labs = pd.DataFrame(rows)
    return cohort, labs, cfg


# --------------------------------------------------------------------------- #
# Fixture-backed environment — end-to-end with the 50-stay fixture
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def fixture_cohort(cfg):
    return load_cohort(cfg.paths.cohort_csv)


@pytest.fixture(scope="module")
def fixture_labs(cfg):
    return pd.read_csv(cfg.paths.labs_csv)


@pytest.fixture(scope="module")
def fixture_result(cfg, fixture_cohort, fixture_labs) -> LabsExtractionResult:
    return extract_labs(fixture_labs, fixture_cohort, cfg)


# --------------------------------------------------------------------------- #
# Contract tests
# --------------------------------------------------------------------------- #


def test_feature_names_match_user_spec(cfg):
    """Exact ordering: 4 values, then 4 miss channels, in config order."""
    assert build_lab_feature_names(cfg) == [
        "Lactate", "WBC", "Creatinine", "Platelets",
        "Lactate_miss", "WBC_miss", "Creatinine_miss", "Platelets_miss",
    ]


def test_fixture_output_columns_and_order(fixture_result):
    """The 9-column contract: stay_id, 4 values, 4 miss — in that order."""
    df = fixture_result.features
    assert list(df.columns) == [
        "stay_id",
        "Lactate", "WBC", "Creatinine", "Platelets",
        "Lactate_miss", "WBC_miss", "Creatinine_miss", "Platelets_miss",
    ]


def test_fixture_output_shapes_and_dtypes(fixture_result, fixture_cohort):
    df = fixture_result.features
    assert len(df) == len(fixture_cohort)
    assert df.shape == (len(fixture_cohort), 9)
    assert df["stay_id"].dtype == np.int64
    for col in ["Lactate", "WBC", "Creatinine", "Platelets"]:
        assert df[col].dtype == np.float64
        assert not df[col].isna().any(), f"{col} has NaNs — imputation failed"
    for col in ["Lactate_miss", "WBC_miss", "Creatinine_miss", "Platelets_miss"]:
        assert df[col].dtype == np.float64
        assert set(df[col].unique()).issubset({0.0, 1.0})


def test_fixture_row_order_matches_cohort(fixture_result, fixture_cohort):
    """Row i of features.parquet must correspond to fixture_cohort.iloc[i].stay_id.

    This is the row-alignment contract :mod:`sepsis_features.manifest` will
    later assert. Since labs.py excludes nothing, the assertion simplifies
    to exact equality with the input cohort's stay_id ordering.
    """
    expected = fixture_cohort["stay_id"].astype("int64").tolist()
    assert fixture_result.features["stay_id"].tolist() == expected


def test_imputation_stats_keys_cover_all_labs(fixture_result, cfg):
    assert set(fixture_result.imputation_stats.keys()) == set(cfg.labs.features.keys())
    for v in fixture_result.imputation_stats.values():
        assert np.isfinite(v)


# --------------------------------------------------------------------------- #
# Pipeline-level semantics
# --------------------------------------------------------------------------- #


def test_last_value_in_window_wins(tiny_env):
    """For stay 100, each lab has two readings at minutes 10 and 100;
    the minute-100 value is the last in the window and must be chosen."""
    cohort, labs, cfg = tiny_env
    result = extract_labs(labs, cohort, cfg)
    row = result.features[result.features["stay_id"] == 100].iloc[0]
    assert row["Lactate"] == pytest.approx(3.0)
    assert row["WBC"] == pytest.approx(9.0)
    assert row["Creatinine"] == pytest.approx(1.2)
    assert row["Platelets"] == pytest.approx(150.0)
    for miss_col in ["Lactate_miss", "WBC_miss", "Creatinine_miss", "Platelets_miss"]:
        assert row[miss_col] == 0.0


def test_soft_cap_clips_to_boundary(tiny_env):
    """Stay 200's Lactate=50.0 exceeds cap=30.0; PRD §5.2 says clip, not drop.

    After extraction, Lactate must be 30.0 and Lactate_miss = 0 (the
    reading *was* present — we just capped it).
    """
    cohort, labs, cfg = tiny_env
    result = extract_labs(labs, cohort, cfg)
    row = result.features[result.features["stay_id"] == 200].iloc[0]
    assert row["Lactate"] == pytest.approx(30.0)
    assert row["Lactate_miss"] == 0.0


def test_negative_lab_value_is_floored_to_zero(cfg):
    """Defensive lower bound: a corrupt negative lab value must be clipped to 0.

    Labs are physically non-negative. A future pipeline regression that
    emits Lactate=-5 (e.g. bad unit conversion) should snap to 0 rather
    than silently reach the model as a nonsense outlier. PRD §5.2 only
    mandates the upper cap; the 0-floor is an implementation-detail
    safety rail kept in the clip call.
    """
    start = pd.Timestamp("2180-01-01 00:00:00")
    base_stay = {
        "intime": start,
        "outtime": start + pd.Timedelta(hours=24),
        "window_start": start,
        "window_end": start + pd.Timedelta(hours=3),
        "obs_hours": 3,
        "label": 0,
        "time_to_sepsis_hrs": np.nan,
        "age": 60,
        "los_hours": 24.0,
    }
    cohort = pd.DataFrame(
        [
            {"stay_id": 700, "subject_id": 7, "hadm_id": 7, "split": "train", **base_stay},
        ]
    )
    labs = pd.DataFrame(
        [
            # One reading per lab — all present, all negative after corruption.
            _tiny_lab_row(700, minute=30, lab_name="Lactate", value=-5.0),
            _tiny_lab_row(700, minute=30, lab_name="White Blood Cells", value=-1.0),
            _tiny_lab_row(700, minute=30, lab_name="Creatinine", value=-0.5),
            _tiny_lab_row(700, minute=30, lab_name="Platelet Count", value=-10.0),
        ]
    )
    result = extract_labs(labs, cohort, cfg)
    row = result.features[result.features["stay_id"] == 700].iloc[0]
    for name in ["Lactate", "WBC", "Creatinine", "Platelets"]:
        assert row[name] == 0.0, f"{name} was not floored to 0"
        assert row[f"{name}_miss"] == 0.0, f"{name} reading was present; miss should be 0"


def test_no_labs_stay_has_fully_imputed_row(tiny_env):
    """A stay with zero labs must pass through, not be excluded.

    Per PRD §5.2 "informative missingness": stay 300 has no lab rows at
    all. The output must still include it, with:
      - 4 value channels filled with the training-split train mean,
      - 4 miss channels = 1.
    """
    cohort, labs, cfg = tiny_env
    result = extract_labs(labs, cohort, cfg)

    assert 300 in result.features["stay_id"].tolist(), (
        "no-labs stay was excluded; .cursorrules violation"
    )
    row = result.features[result.features["stay_id"] == 300].iloc[0]
    for name in ["Lactate", "WBC", "Creatinine", "Platelets"]:
        assert row[name] == pytest.approx(result.imputation_stats[name]), name
        assert row[f"{name}_miss"] == 1.0, f"{name}_miss"


def test_out_of_window_and_nan_values_are_dropped(tiny_env):
    """Stay 400 has only an out-of-window Lactate and a NaN Creatinine;
    both must be dropped, leaving stay 400 effectively zero-lab (all
    miss=1, all values = training mean)."""
    cohort, labs, cfg = tiny_env
    result = extract_labs(labs, cohort, cfg)
    row = result.features[result.features["stay_id"] == 400].iloc[0]
    for name in ["Lactate", "WBC", "Creatinine", "Platelets"]:
        assert row[f"{name}_miss"] == 1.0, (
            f"{name}_miss should be 1 after out-of-window/NaN drops"
        )
        assert row[name] == pytest.approx(result.imputation_stats[name]), name


def test_no_exclusions_anywhere(fixture_result, fixture_cohort):
    """Informative missingness: len(labs) == len(cohort) always.

    This is the invariant :mod:`sepsis_features.manifest` relies on —
    labs.py never shrinks the cohort. Exclusion belongs to the cohort
    integrity step alone.
    """
    assert len(fixture_result.features) == len(fixture_cohort)


# --------------------------------------------------------------------------- #
# Governance: training-split statistics only
# --------------------------------------------------------------------------- #


def test_imputation_stats_use_get_train_stay_ids_only(monkeypatch, tiny_env):
    """Governance: labs.py must call splits.get_train_stay_ids, not filter locally.

    tiny_env training stays are {100, 400}. Monkeypatch so only {200}
    counts as training. Stay 200 is the val stay with Lactate capped to
    30.0 and no other labs. If labs.py actually uses the monkeypatched
    function, Lactate mean = 30.0 exactly and other labs have zero
    training observations → ``ValueError``.
    """
    cohort, labs, cfg = tiny_env

    def fake_get_train_stay_ids(c: pd.DataFrame) -> set[int]:
        return {200}

    monkeypatch.setattr(labs_mod, "get_train_stay_ids", fake_get_train_stay_ids)
    with pytest.raises(ValueError, match="training"):
        extract_labs(labs, cohort, cfg)


def test_imputation_stats_shared_across_splits(tiny_env):
    """The train mean is the one imputation value used for val/test stays too.

    Stay 100 is the only training stay with labs (the "last value"
    readings). Its last values become the training means verbatim.
    """
    cohort, labs, cfg = tiny_env
    result = extract_labs(labs, cohort, cfg)
    # Stay 100's last-value readings dominate the training mean (stay 400
    # contributes nothing, all its labs got dropped). So means match
    # stay 100's last-value readings exactly.
    assert result.imputation_stats["Lactate"] == pytest.approx(3.0)
    assert result.imputation_stats["WBC"] == pytest.approx(9.0)
    assert result.imputation_stats["Creatinine"] == pytest.approx(1.2)
    assert result.imputation_stats["Platelets"] == pytest.approx(150.0)

    # Stay 300 (test, no labs) must impute with those exact training means.
    row_300 = result.features[result.features["stay_id"] == 300].iloc[0]
    for name in ["Lactate", "WBC", "Creatinine", "Platelets"]:
        assert row_300[name] == pytest.approx(result.imputation_stats[name])


def test_no_training_labs_raises_loudly(tiny_env):
    """If every training stay has zero usable lab observations for a
    given lab, we must raise — not silently impute NaN."""
    cohort, labs, cfg = tiny_env
    # Drop every lab row for the only useful training stay (100) and keep
    # stay 400's rows, which all get dropped by out-of-window/NaN filters.
    labs = labs[labs["stay_id"] != 100]
    with pytest.raises(ValueError, match="training"):
        extract_labs(labs, cohort, cfg)


# --------------------------------------------------------------------------- #
# Artifact I/O
# --------------------------------------------------------------------------- #


def test_save_labs_outputs_writes_all_artifacts(tmp_path, fixture_result):
    paths = save_labs_outputs(fixture_result, tmp_path)
    for key, path in paths.items():
        assert path.exists(), f"{key} missing at {path}"

    import json

    with paths["imputation_stats"].open("r") as fp:
        saved = json.load(fp)
    # Loaded dict must equal the in-memory stats (value semantics) …
    assert saved == fixture_result.imputation_stats
    # … AND the on-disk JSON must have alphabetically sorted keys
    # (io_utils.write_json uses sort_keys=True per .cursorrules). json.load
    # preserves insertion order in 3.7+, so reading it back gives us the
    # exact on-disk key order — assert it is sorted.
    assert list(saved.keys()) == sorted(saved.keys())

    # Re-read the parquet and confirm it round-trips to the same frame.
    reloaded = pd.read_parquet(paths["labs_features"])
    pd.testing.assert_frame_equal(
        reloaded.reset_index(drop=True),
        fixture_result.features.reset_index(drop=True),
    )
