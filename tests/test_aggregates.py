"""Unit tests for sepsis_features.aggregates.

Organization mirrors test_labs.py / test_vitals.py:

1. Fixtures — a tiny hand-built environment and the 50-stay fixture
   dataset.
2. Contract tests — column order, shape, dtypes, **row-alignment with
   cohort**, 55-key imputation_stats.
3. Pipeline tests — per-stat correctness (mean/std/min/max/last/count),
   n=1 std fallback, no-observation stays, GCS triad rule, soft-cap on
   labs, negative-lab floor, out-of-window drop.
4. Governance tests — monkeypatched ``get_train_stay_ids`` + shared
   imputation stats + loud failure when a feature has zero training obs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sepsis_features import aggregates as agg_mod
from sepsis_features.aggregates import (
    STATIC_FEATURE_COLS,
    AggregatesExtractionResult,
    build_all_feature_names,
    build_stat_feature_names,
    extract_aggregates,
    save_aggregates_outputs,
)
from sepsis_features.cohort import load_cohort
from sepsis_features.config import load_config

FIXTURE_CONFIG = Path(__file__).parent.parent / "config.yaml"

ALL_FEATURES = [
    "HR", "RR", "SpO2", "MAP", "SBP", "Temp_F", "GCS_total",
    "Lactate", "WBC", "Creatinine", "Platelets",
]
STATS_ORDER = ("mean", "std", "min", "max", "last", "count")


# --------------------------------------------------------------------------- #
# Tiny hand-built environment — deterministic edge-case coverage
# --------------------------------------------------------------------------- #


def _v_row(stay_id: int, minute: int, name: str, value: float) -> dict:
    return {
        "subject_id": stay_id % 100,
        "stay_id": stay_id,
        "charttime": "2180-01-01 00:00:00",
        "minutes_from_admission": minute,
        "itemid": 0,
        "vital_name": name,
        "valuenum": float(value),
    }


def _l_row(stay_id: int, minute: int, name: str, value: float) -> dict:
    return {
        "subject_id": stay_id % 100,
        "stay_id": stay_id,
        "charttime": "2180-01-01 00:00:00",
        "minutes_from_admission": minute,
        "itemid": 0,
        "lab_name": name,
        "valuenum": float(value),
    }


@pytest.fixture(scope="module")
def cfg():
    return load_config(FIXTURE_CONFIG)


@pytest.fixture
def tiny_env(cfg):
    """A 3-stay environment designed for stat correctness + edge cases:

    - **stay 100 (train)**: HR observations [60, 80, 100] at minutes
      10/60/120. Anchors ``HR_mean=80``, ``HR_std=20`` (ddof=1),
      ``HR_min=60``, ``HR_max=100``, ``HR_last=100``, ``HR_count=3``.
      Also carries one GCS triad (all three in-range) at minute 60, and
      one lab reading each (Lactate=2.0, WBC=8.0, Creatinine=1.0,
      Platelets=200.0) — these are the anchor training observations.
    - **stay 200 (val)**: HR=150 at minute 30 only → ``HR_count=1``,
      ``HR_std=0`` (the single-observation fallback). No GCS, no labs
      — tests informative missingness on multiple modalities
      simultaneously.
    - **stay 300 (test)**: zero observations across every feature →
      every stat = training mean / 0 for count. Confirms the fully-
      imputed row path mirrors labs.py's no-labs contract.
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
        "gender": "M",
        "los_hours": 24.0,
    }
    cohort = pd.DataFrame(
        [
            {"stay_id": 100, "subject_id": 1, "hadm_id": 1, "split": "train", **base_stay},
            {"stay_id": 200, "subject_id": 2, "hadm_id": 2, "split": "val", **base_stay, "gender": "F"},
            {"stay_id": 300, "subject_id": 3, "hadm_id": 3, "split": "test", **base_stay},
        ]
    )

    # Stay 100 gets one anchor reading for every vital so the training
    # imputation means are well-defined for all 11 features.
    v_rows = [
        _v_row(100, 10, "Heart Rate", 60.0),
        _v_row(100, 60, "Heart Rate", 80.0),
        _v_row(100, 120, "Heart Rate", 100.0),
        _v_row(100, 60, "Respiratory Rate", 16.0),
        _v_row(100, 60, "O2 saturation pulseoxymetry", 97.0),
        _v_row(100, 60, "Non Invasive Blood Pressure mean", 80.0),
        _v_row(100, 60, "Non Invasive Blood Pressure systolic", 120.0),
        _v_row(100, 60, "Temperature Fahrenheit", 98.6),
        # Full GCS triad at minute 60.
        _v_row(100, 60, "GCS - Eye Opening", 4.0),
        _v_row(100, 60, "GCS - Verbal Response", 5.0),
        _v_row(100, 60, "GCS - Motor Response", 6.0),
        # Stay 200: a single HR reading.
        _v_row(200, 30, "Heart Rate", 150.0),
    ]
    vitals = pd.DataFrame(v_rows)
    l_rows = [
        _l_row(100, 30, "Lactate", 2.0),
        _l_row(100, 30, "White Blood Cells", 8.0),
        _l_row(100, 30, "Creatinine", 1.0),
        _l_row(100, 30, "Platelet Count", 200.0),
    ]
    labs = pd.DataFrame(l_rows)
    return cohort, vitals, labs, cfg


# --------------------------------------------------------------------------- #
# Fixture-backed environment (50 stays)
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def fixture_cohort(cfg):
    return load_cohort(cfg.paths.cohort_csv)


@pytest.fixture(scope="module")
def fixture_vitals(cfg):
    return pd.read_csv(cfg.paths.vitals_csv)


@pytest.fixture(scope="module")
def fixture_labs(cfg):
    return pd.read_csv(cfg.paths.labs_csv)


@pytest.fixture(scope="module")
def fixture_result(
    cfg, fixture_cohort, fixture_vitals, fixture_labs
) -> AggregatesExtractionResult:
    return extract_aggregates(fixture_vitals, fixture_labs, fixture_cohort, cfg)


# --------------------------------------------------------------------------- #
# Contract tests
# --------------------------------------------------------------------------- #


def test_feature_names_match_user_spec(cfg):
    """11 features × 6 stats = 66 stat names; order is feature-major, stat-minor."""
    names = build_stat_feature_names(cfg)
    assert len(names) == 66
    expected_head = [f"HR_{s}" for s in STATS_ORDER]
    expected_tail = [f"Platelets_{s}" for s in STATS_ORDER]
    assert names[:6] == expected_head
    assert names[-6:] == expected_tail
    # GCS_total sits at position 6 (7th feature).
    assert names[6 * 6 : 7 * 6] == [f"GCS_total_{s}" for s in STATS_ORDER]


def test_build_all_feature_names_appends_static_features(cfg):
    """The 68-name list is 66 stats + (age, gender_M) in that fixed order."""
    names = build_all_feature_names(cfg)
    assert len(names) == 68
    assert names[:66] == build_stat_feature_names(cfg)
    assert names[-2:] == list(STATIC_FEATURE_COLS)
    assert names[-2:] == ["age", "gender_M"]


def test_fixture_output_columns_and_dtypes(fixture_result, fixture_cohort):
    df = fixture_result.features
    assert len(df) == len(fixture_cohort)
    # Total column count: stay_id + label + split + 66 stats + age + gender_M = 71.
    assert df.shape == (len(fixture_cohort), 71)
    assert list(df.columns[:3]) == ["stay_id", "label", "split"]
    assert list(df.columns[-2:]) == ["age", "gender_M"]
    assert df["stay_id"].dtype == np.int64
    assert df["label"].dtype == np.int64
    # Count columns int64; other stat columns float64.
    for feat in ALL_FEATURES:
        assert df[f"{feat}_count"].dtype == np.int64, f"{feat}_count"
        for stat in ("mean", "std", "min", "max", "last"):
            assert df[f"{feat}_{stat}"].dtype == np.float64, f"{feat}_{stat}"
            assert not df[f"{feat}_{stat}"].isna().any(), (
                f"{feat}_{stat} has NaNs — imputation failed"
            )
    # Static features: int64, non-null, in-domain.
    assert df["age"].dtype == np.int64
    assert df["gender_M"].dtype == np.int64
    assert not df["age"].isna().any()
    assert not df["gender_M"].isna().any()
    assert df["age"].between(18, 120).all()
    assert df["gender_M"].isin([0, 1]).all()


def test_fixture_static_features_mirror_cohort(fixture_result, fixture_cohort):
    """Age is passed through unchanged; gender_M == (gender == 'M')."""
    df = fixture_result.features
    assert df["age"].tolist() == fixture_cohort["age"].astype("int64").tolist()
    expected_gender_m = (fixture_cohort["gender"] == "M").astype("int64").tolist()
    assert df["gender_M"].tolist() == expected_gender_m


def test_feature_names_in_result_match_68_column_layout(fixture_result, cfg):
    """The dataclass's ``feature_names`` contract tracks the 68-name layout."""
    assert fixture_result.feature_names == build_all_feature_names(cfg)
    assert fixture_result.feature_names[-2:] == ["age", "gender_M"]


def test_fixture_row_order_matches_cohort(fixture_result, fixture_cohort):
    expected = fixture_cohort["stay_id"].astype("int64").tolist()
    assert fixture_result.features["stay_id"].tolist() == expected


def test_imputation_stats_keys_cover_all_imputable_columns(fixture_result):
    """55 keys = 11 features × 5 imputable stats (count is never imputed)."""
    stats = fixture_result.imputation_stats
    assert len(stats) == 55
    for feat in ALL_FEATURES:
        for stat in ("mean", "std", "min", "max", "last"):
            assert f"{feat}_{stat}" in stats
        assert f"{feat}_count" not in stats
    for v in stats.values():
        assert np.isfinite(v)


# --------------------------------------------------------------------------- #
# Pipeline-level semantics
# --------------------------------------------------------------------------- #


def test_stat_values_for_multi_observation_stay(tiny_env):
    """Stay 100 has HR = [60, 80, 100] → exact expected stats."""
    cohort, vitals, labs, cfg = tiny_env
    result = extract_aggregates(vitals, labs, cohort, cfg)
    row = result.features[result.features["stay_id"] == 100].iloc[0]
    assert row["HR_mean"] == pytest.approx(80.0)
    assert row["HR_std"] == pytest.approx(20.0)  # ddof=1 over [60, 80, 100]
    assert row["HR_min"] == pytest.approx(60.0)
    assert row["HR_max"] == pytest.approx(100.0)
    assert row["HR_last"] == pytest.approx(100.0)  # latest by minutes=120
    assert row["HR_count"] == 3


def test_single_observation_stay_has_std_zero(tiny_env):
    """Stay 200 has a single HR reading; std must be 0, not NaN."""
    cohort, vitals, labs, cfg = tiny_env
    result = extract_aggregates(vitals, labs, cohort, cfg)
    row = result.features[result.features["stay_id"] == 200].iloc[0]
    assert row["HR_count"] == 1
    assert row["HR_std"] == 0.0
    assert row["HR_mean"] == pytest.approx(150.0)
    assert row["HR_min"] == pytest.approx(150.0)
    assert row["HR_max"] == pytest.approx(150.0)
    assert row["HR_last"] == pytest.approx(150.0)


def test_no_observation_stay_is_fully_imputed(tiny_env):
    """Stay 300 has no data → every imputable stat = training mean,
    every count column = 0. Informative-missingness contract.

    Uses stay 100's anchor readings to derive the expected training mean
    (stay 200 has only HR, so 100 is the only fully-covered training
    stay). For HR specifically, training mean of HR_mean is the mean of
    stay 100's HR_mean (80.0) and stay 200's HR_mean (150.0), averaged →
    115.0. But both stays are in training in the tiny env? Stay 200 is
    `val`. So training includes only stay 100 → HR_mean fallback = 80.0.
    """
    cohort, vitals, labs, cfg = tiny_env
    result = extract_aggregates(vitals, labs, cohort, cfg)
    row = result.features[result.features["stay_id"] == 300].iloc[0]

    # Every count column = 0.
    for feat in ALL_FEATURES:
        assert row[f"{feat}_count"] == 0, f"{feat}_count should be 0"

    # Every imputable stat matches the training mean.
    for feat in ALL_FEATURES:
        for stat in ("mean", "std", "min", "max", "last"):
            col = f"{feat}_{stat}"
            assert row[col] == pytest.approx(result.imputation_stats[col]), col


def test_gcs_total_requires_full_triad(cfg):
    """A stay with only eye + motor (no verbal) at a timestamp produces
    zero GCS_total observations (the synthesized time series is empty).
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
        "gender": "M",
        "los_hours": 24.0,
    }
    cohort = pd.DataFrame(
        [
            # Training stay with full triad so imputation means are well-defined.
            {"stay_id": 100, "subject_id": 1, "hadm_id": 1, "split": "train", **base_stay},
            # Target stay: only 2-of-3 components → GCS_total count = 0.
            {"stay_id": 200, "subject_id": 2, "hadm_id": 2, "split": "val", **base_stay},
        ]
    )
    vitals = pd.DataFrame(
        [
            # Stay 100 — full triad + anchors for the other 6 vitals (for
            # imputation means, so the pipeline doesn't fail out).
            _v_row(100, 60, "GCS - Eye Opening", 4.0),
            _v_row(100, 60, "GCS - Verbal Response", 5.0),
            _v_row(100, 60, "GCS - Motor Response", 6.0),
            _v_row(100, 60, "Heart Rate", 80.0),
            _v_row(100, 60, "Respiratory Rate", 16.0),
            _v_row(100, 60, "O2 saturation pulseoxymetry", 97.0),
            _v_row(100, 60, "Non Invasive Blood Pressure mean", 80.0),
            _v_row(100, 60, "Non Invasive Blood Pressure systolic", 120.0),
            _v_row(100, 60, "Temperature Fahrenheit", 98.6),
            # Stay 200 — only 2 of 3 GCS components.
            _v_row(200, 60, "GCS - Eye Opening", 4.0),
            _v_row(200, 60, "GCS - Motor Response", 6.0),
        ]
    )
    labs = pd.DataFrame(
        [
            _l_row(100, 30, "Lactate", 2.0),
            _l_row(100, 30, "White Blood Cells", 8.0),
            _l_row(100, 30, "Creatinine", 1.0),
            _l_row(100, 30, "Platelet Count", 200.0),
        ]
    )
    result = extract_aggregates(vitals, labs, cohort, cfg)
    row_200 = result.features[result.features["stay_id"] == 200].iloc[0]
    assert row_200["GCS_total_count"] == 0, (
        "GCS_total should require all 3 components at a shared timestamp; "
        "got a nonzero count for a 2-of-3 stay"
    )


def test_lab_soft_cap_applies_in_aggregates(cfg):
    """Aggregates must re-apply labs.py's [0, cap] clip independently.

    Lactate=100.0 (above cap=30.0) should land as 30.0 in mean/max/last;
    negative Creatinine should land at 0.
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
        "gender": "M",
        "los_hours": 24.0,
    }
    cohort = pd.DataFrame(
        [
            {"stay_id": 100, "subject_id": 1, "hadm_id": 1, "split": "train", **base_stay},
        ]
    )
    # Need anchors for every vital so imputation means exist.
    vitals = pd.DataFrame(
        [
            _v_row(100, 30, "Heart Rate", 80.0),
            _v_row(100, 30, "Respiratory Rate", 16.0),
            _v_row(100, 30, "O2 saturation pulseoxymetry", 97.0),
            _v_row(100, 30, "Non Invasive Blood Pressure mean", 80.0),
            _v_row(100, 30, "Non Invasive Blood Pressure systolic", 120.0),
            _v_row(100, 30, "Temperature Fahrenheit", 98.6),
            _v_row(100, 60, "GCS - Eye Opening", 4.0),
            _v_row(100, 60, "GCS - Verbal Response", 5.0),
            _v_row(100, 60, "GCS - Motor Response", 6.0),
        ]
    )
    labs = pd.DataFrame(
        [
            _l_row(100, 10, "Lactate", 100.0),  # above cap=30 → clip to 30
            _l_row(100, 30, "Creatinine", -5.0),  # below 0 → clip to 0
            _l_row(100, 30, "White Blood Cells", 8.0),
            _l_row(100, 30, "Platelet Count", 200.0),
        ]
    )
    result = extract_aggregates(vitals, labs, cohort, cfg)
    row = result.features[result.features["stay_id"] == 100].iloc[0]
    assert row["Lactate_max"] == pytest.approx(30.0)
    assert row["Lactate_last"] == pytest.approx(30.0)
    assert row["Creatinine_min"] == pytest.approx(0.0)


def test_out_of_window_observations_dropped(cfg):
    """A vital at minute=10000 for a 3-hour window must be dropped."""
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
        "gender": "M",
        "los_hours": 24.0,
    }
    # Two training stays — stay 100 anchors every feature; stay 200 has
    # only an out-of-window reading, so its counts should be 0 for
    # everything.
    cohort = pd.DataFrame(
        [
            {"stay_id": 100, "subject_id": 1, "hadm_id": 1, "split": "train", **base_stay},
            {"stay_id": 200, "subject_id": 2, "hadm_id": 2, "split": "val", **base_stay},
        ]
    )
    vitals = pd.DataFrame(
        [
            _v_row(100, 30, "Heart Rate", 80.0),
            _v_row(100, 30, "Respiratory Rate", 16.0),
            _v_row(100, 30, "O2 saturation pulseoxymetry", 97.0),
            _v_row(100, 30, "Non Invasive Blood Pressure mean", 80.0),
            _v_row(100, 30, "Non Invasive Blood Pressure systolic", 120.0),
            _v_row(100, 30, "Temperature Fahrenheit", 98.6),
            _v_row(100, 60, "GCS - Eye Opening", 4.0),
            _v_row(100, 60, "GCS - Verbal Response", 5.0),
            _v_row(100, 60, "GCS - Motor Response", 6.0),
            # Stay 200: way past the 180-minute window end.
            _v_row(200, 10000, "Heart Rate", 120.0),
        ]
    )
    labs = pd.DataFrame(
        [
            _l_row(100, 30, "Lactate", 2.0),
            _l_row(100, 30, "White Blood Cells", 8.0),
            _l_row(100, 30, "Creatinine", 1.0),
            _l_row(100, 30, "Platelet Count", 200.0),
        ]
    )
    result = extract_aggregates(vitals, labs, cohort, cfg)
    row = result.features[result.features["stay_id"] == 200].iloc[0]
    assert row["HR_count"] == 0


def test_no_exclusions_at_aggregates_level(fixture_result, fixture_cohort):
    """Same informative-missingness contract vitals/labs/radiology enforce."""
    assert len(fixture_result.features) == len(fixture_cohort)


def test_metadata_columns_preserved(fixture_result, fixture_cohort):
    """stay_id / label / split come straight from the cohort row-for-row."""
    df = fixture_result.features
    assert df["stay_id"].tolist() == fixture_cohort["stay_id"].astype("int64").tolist()
    assert df["label"].tolist() == fixture_cohort["label"].astype("int64").tolist()
    assert df["split"].tolist() == fixture_cohort["split"].astype(str).tolist()


# --------------------------------------------------------------------------- #
# Static features: binary encoding, domain assertions
# --------------------------------------------------------------------------- #


def test_gender_m_binary_encoding_in_tiny_env(tiny_env):
    """Stay 100 is M → gender_M=1; stay 200 is F → gender_M=0."""
    cohort, vitals, labs, cfg = tiny_env
    result = extract_aggregates(vitals, labs, cohort, cfg)
    df = result.features
    assert int(df.loc[df["stay_id"] == 100, "gender_M"].iloc[0]) == 1
    assert int(df.loc[df["stay_id"] == 200, "gender_M"].iloc[0]) == 0
    assert int(df.loc[df["stay_id"] == 300, "gender_M"].iloc[0]) == 1  # base_stay M


def test_age_pass_through_in_tiny_env(tiny_env):
    """Age is passed through untouched (no stats, no imputation)."""
    cohort, vitals, labs, cfg = tiny_env
    result = extract_aggregates(vitals, labs, cohort, cfg)
    # Every cohort stay sets age=60 in the tiny_env base_stay.
    assert (result.features["age"] == 60).all()


def test_gender_null_raises_loudly(tiny_env):
    """A silent 'gender.isna() maps to 0' path would be a compliance bug."""
    cohort, vitals, labs, cfg = tiny_env
    cohort = cohort.copy()
    cohort["gender"] = cohort["gender"].astype(object)
    cohort.loc[0, "gender"] = None
    with pytest.raises(ValueError, match="gender"):
        extract_aggregates(vitals, labs, cohort, cfg)


def test_gender_unexpected_value_raises_loudly(tiny_env):
    """'U' / 'Unknown' would silently map to 0 under a naive ==; must raise."""
    cohort, vitals, labs, cfg = tiny_env
    cohort = cohort.copy()
    cohort["gender"] = cohort["gender"].astype(object)
    cohort.loc[0, "gender"] = "U"
    with pytest.raises(ValueError, match="gender"):
        extract_aggregates(vitals, labs, cohort, cfg)


def test_age_null_raises_loudly(tiny_env):
    """Age is asserted non-null in the extractor; a silent NaN would poison
    the feature matrix."""
    cohort, vitals, labs, cfg = tiny_env
    cohort = cohort.copy()
    cohort["age"] = cohort["age"].astype("Float64")
    cohort.loc[0, "age"] = pd.NA
    with pytest.raises(ValueError, match="age"):
        extract_aggregates(vitals, labs, cohort, cfg)


def test_age_out_of_range_raises_loudly(tiny_env):
    cohort, vitals, labs, cfg = tiny_env
    cohort = cohort.copy()
    cohort.loc[0, "age"] = 200  # above clinical ceiling
    with pytest.raises(ValueError, match=r"(age|\[18, 120\])"):
        extract_aggregates(vitals, labs, cohort, cfg)


# --------------------------------------------------------------------------- #
# Governance: training-split statistics only
# --------------------------------------------------------------------------- #


def test_imputation_stats_use_get_train_stay_ids_only(monkeypatch, tiny_env):
    """Flip the training set to {200} (the singleton-HR val stay).
    HR_mean's training mean should then = 150.0 (stay 200's only value),
    not 80.0 (stay 100's). And every other feature has zero training
    obs under this flip → ValueError."""
    cohort, vitals, labs, cfg = tiny_env

    def fake_get_train_stay_ids(c: pd.DataFrame) -> set[int]:
        return {200}

    monkeypatch.setattr(agg_mod, "get_train_stay_ids", fake_get_train_stay_ids)
    with pytest.raises(ValueError, match="training"):
        extract_aggregates(vitals, labs, cohort, cfg)


def test_imputation_stats_shared_across_splits(tiny_env):
    """Stay 300's (test) imputed HR_mean equals the training mean computed
    from stay 100 alone (80.0) — *not* a per-split recomputation."""
    cohort, vitals, labs, cfg = tiny_env
    result = extract_aggregates(vitals, labs, cohort, cfg)
    assert result.imputation_stats["HR_mean"] == pytest.approx(80.0)
    row_300 = result.features[result.features["stay_id"] == 300].iloc[0]
    assert row_300["HR_mean"] == pytest.approx(80.0)


def test_no_training_observations_raises_loudly(tiny_env):
    """Dropping every training row must fail with a clear message."""
    cohort, vitals, labs, cfg = tiny_env
    # Remove every observation for the only training stay.
    vitals = vitals[vitals["stay_id"] != 100]
    labs = labs[labs["stay_id"] != 100]
    with pytest.raises(ValueError, match="training"):
        extract_aggregates(vitals, labs, cohort, cfg)


# --------------------------------------------------------------------------- #
# Artifact I/O
# --------------------------------------------------------------------------- #


def test_save_aggregates_outputs_round_trip(tmp_path, fixture_result):
    paths = save_aggregates_outputs(fixture_result, tmp_path)
    for key, path in paths.items():
        assert path.exists(), f"{key} missing at {path}"

    reloaded = pd.read_parquet(paths["aggregates"])
    pd.testing.assert_frame_equal(
        reloaded.reset_index(drop=True),
        fixture_result.features.reset_index(drop=True),
    )

    import json

    with paths["imputation_stats"].open("r") as fp:
        saved = json.load(fp)
    assert saved == fixture_result.imputation_stats
    assert list(saved.keys()) == sorted(saved.keys())
