"""Unit tests for sepsis_features.vitals.

Organization
------------
1. Fixtures — one tiny hand-built environment for edge-case tests and one
   fixture-backed environment for end-to-end sanity.
2. Contract tests — feature name ordering, shapes, dtypes.
3. Pipeline tests — outlier filter, GCS assembly, imputation, deltas,
   padding semantics.
4. Governance tests — the .cursorrules "training-split statistics only"
   rule, monkeypatched so a bug would be visible rather than theoretical.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from sepsis_features import vitals as vitals_mod
from sepsis_features.cohort import load_cohort
from sepsis_features.config import load_config
from sepsis_features.vitals import (
    DELTA_MISS_SLICE,
    DELTA_SLICE,
    N_FEATURES,
    RAW_MISS_SLICE,
    RAW_SLICE,
    VitalsExtractionResult,
    build_feature_names,
    extract_vitals,
    save_vitals_outputs,
)

FIXTURE_CONFIG = Path(__file__).parent.parent / "config.yaml"


# --------------------------------------------------------------------------- #
# Tiny hand-built environment — deterministic coverage of edge cases
# --------------------------------------------------------------------------- #


def _tiny_vitals_row(stay_id: int, minute: int, vital_name: str, value: float) -> dict:
    return {
        "stay_id": stay_id,
        "charttime": "2180-01-01 00:00:00",
        "minutes_from_admission": minute,
        "itemid": 0,
        "vital_name": vital_name,
        "valuenum": float(value),
    }


@pytest.fixture(scope="module")
def cfg():
    return load_config(FIXTURE_CONFIG)


@pytest.fixture
def tiny_env(cfg):
    """A 3-stay environment crafted for deterministic edge-case coverage.

    - **stay 100** (split=``val``, ``true_length=3``): all 7 raw features
      present at bin 0 only; bins 1–2 entirely missing. The
      "short-window forward-fill" test relies on this shape.
    - **stay 200** (split=``train``, ``true_length=5``): dense HR=60 across
      all 5 bins, other vitals at bin 0 only. Anchors the training mean for
      HR at 60.0 (bin 0 also includes HR=60 alongside other features).
    - **stay 300** (split=``test``, ``true_length=3``): **no vitals at all**
      → exercises the "informative missingness" path: included in the output
      with a fully-imputed tensor and miss=1 everywhere.
    """
    start = pd.Timestamp("2180-01-01 00:00:00")
    cohort = pd.DataFrame(
        [
            {
                "stay_id": 100,
                "subject_id": 1,
                "hadm_id": 1,
                "split": "val",
                "intime": start,
                "outtime": start + pd.Timedelta(hours=24),
                "window_start": start,
                "window_end": start + pd.Timedelta(hours=3),
                "obs_hours": 3,
                "label": 0,
                "time_to_sepsis_hrs": np.nan,
                "age": 60,
                "los_hours": 24.0,
            },
            {
                "stay_id": 200,
                "subject_id": 2,
                "hadm_id": 2,
                "split": "train",
                "intime": start,
                "outtime": start + pd.Timedelta(hours=24),
                "window_start": start,
                "window_end": start + pd.Timedelta(hours=5),
                "obs_hours": 5,
                "label": 1,
                "time_to_sepsis_hrs": 8.0,
                "age": 65,
                "los_hours": 24.0,
            },
            {
                "stay_id": 300,
                "subject_id": 3,
                "hadm_id": 3,
                "split": "test",
                "intime": start,
                "outtime": start + pd.Timedelta(hours=24),
                "window_start": start,
                "window_end": start + pd.Timedelta(hours=3),
                "obs_hours": 3,
                "label": 0,
                "time_to_sepsis_hrs": np.nan,
                "age": 70,
                "los_hours": 24.0,
            },
        ]
    )

    rows: list[dict] = []
    # stay 100: every raw feature populated at bin 0 only.
    stay_100_bin0_values = {
        "Heart Rate": 90.0,
        "Respiratory Rate": 16.0,
        "O2 saturation pulseoxymetry": 97.0,
        "Non Invasive Blood Pressure mean": 80.0,
        "Non Invasive Blood Pressure systolic": 120.0,
        "Temperature Fahrenheit": 98.6,
        "GCS - Eye Opening": 4.0,
        "GCS - Verbal Response": 5.0,
        "GCS - Motor Response": 6.0,
    }
    for name, value in stay_100_bin0_values.items():
        rows.append(_tiny_vitals_row(100, minute=10, vital_name=name, value=value))

    # stay 200: HR every hour (5 bins), other vitals only at bin 0.
    for h in range(5):
        rows.append(_tiny_vitals_row(200, minute=h * 60 + 5, vital_name="Heart Rate", value=60.0))
    other_at_bin0 = {
        "Respiratory Rate": 18.0,
        "O2 saturation pulseoxymetry": 96.0,
        "Non Invasive Blood Pressure mean": 75.0,
        "Non Invasive Blood Pressure systolic": 110.0,
        "Temperature Fahrenheit": 99.0,
        "GCS - Eye Opening": 3.0,
        "GCS - Verbal Response": 4.0,
        "GCS - Motor Response": 5.0,
    }
    for name, value in other_at_bin0.items():
        rows.append(_tiny_vitals_row(200, minute=10, vital_name=name, value=value))

    vitals = pd.DataFrame(rows)
    return cohort, vitals, cfg


# --------------------------------------------------------------------------- #
# Fixture-backed environment — end-to-end with ~50 stays of random-ish data
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def fixture_cohort(cfg):
    return load_cohort(cfg.paths.cohort_csv)


@pytest.fixture(scope="module")
def fixture_vitals(cfg):
    return pd.read_csv(cfg.paths.vitals_csv)


@pytest.fixture(scope="module")
def fixture_result(cfg, fixture_cohort, fixture_vitals) -> VitalsExtractionResult:
    return extract_vitals(fixture_vitals, fixture_cohort, cfg)


# --------------------------------------------------------------------------- #
# Contract tests
# --------------------------------------------------------------------------- #


def test_feature_names_match_user_spec(cfg):
    """The exact 20-slot ordering the downstream model's SepsisDataset depends on."""
    assert build_feature_names(cfg) == [
        "HR", "RR", "SpO2", "MAP", "SBP", "Temp_F", "GCS_total",
        "HR_delta", "RR_delta", "SpO2_delta",
        "HR_miss", "RR_miss", "SpO2_miss", "MAP_miss", "SBP_miss",
        "Temp_F_miss", "GCS_miss",
        "HR_delta_miss", "RR_delta_miss", "SpO2_delta_miss",
    ]


def test_slice_constants_cover_all_20_positions():
    """The four documented slices must partition [0, 20) with no overlap."""
    positions = set()
    for sl in (RAW_SLICE, DELTA_SLICE, RAW_MISS_SLICE, DELTA_MISS_SLICE):
        positions |= set(range(*sl.indices(N_FEATURES)))
    assert positions == set(range(N_FEATURES))


def test_fixture_output_shapes_and_dtypes(fixture_result, fixture_cohort, cfg):
    r = fixture_result
    # No exclusions in vitals.py — every cohort row appears in the tensor.
    expected_n = len(fixture_cohort)
    assert r.features.shape == (expected_n, cfg.window.max_bins, N_FEATURES)
    assert r.features.dtype == torch.float32
    assert r.lengths.shape == (expected_n,)
    assert r.lengths.dtype == torch.int64
    assert len(r.stay_ids) == expected_n
    assert len(r.feature_names) == N_FEATURES
    assert set(r.imputation_stats.keys()) == set(r.feature_names[RAW_SLICE])
    assert not torch.isnan(r.features).any().item()
    assert r.lengths.min().item() >= 3
    assert r.lengths.max().item() <= cfg.window.max_bins


def test_fixture_row_order_matches_cohort(fixture_result, fixture_cohort):
    """Row i of features must correspond to fixture_cohort.iloc[i].stay_id.

    This is the invariant :mod:`sepsis_features.manifest` will later assert
    against ``cohort_clean.parquet`` — since ``vitals.py`` now excludes
    nothing, the assertion simplifies to exact equality with the input
    cohort's stay_id ordering.
    """
    expected = [int(s) for s in fixture_cohort["stay_id"].tolist()]
    assert fixture_result.stay_ids == expected


# --------------------------------------------------------------------------- #
# Pipeline-level semantics
# --------------------------------------------------------------------------- #


def test_no_vitals_stay_has_fully_imputed_tensor(tiny_env):
    """A stay with zero recorded vitals must pass through, not be excluded.

    Per PRD §5.1 "informative missingness": stay 300 has no vitals rows at
    all. The output must still include it, with:
      - 7 raw channels filled with the training-split train mean,
      - 3 delta channels = 0 (constant values → zero deltas),
      - 7 raw-miss channels = 1 across every real bin,
      - 3 delta-miss channels = 1 across every real bin (both operands
        were originally missing),
      - pad bins ``[true_length:max_bins]`` entirely zero on every channel.
    """
    cohort, vitals, cfg = tiny_env
    result = extract_vitals(vitals, cohort, cfg)

    assert 300 in result.stay_ids, "no-vitals stay was excluded; .cursorrules violation"

    row = result.stay_ids.index(300)
    tl = int(result.lengths[row].item())
    assert tl == 3

    f = result.features[row].numpy()  # (21, 20)

    # 7 raw channels = train mean across every real bin.
    raw_block = f[:tl, RAW_SLICE]
    raw_names = result.feature_names[RAW_SLICE]
    for j, name in enumerate(raw_names):
        expected = result.imputation_stats[name]
        np.testing.assert_allclose(raw_block[:, j], expected, atol=1e-6, err_msg=name)

    # 3 delta channels = 0.
    delta_block = f[:tl, DELTA_SLICE]
    np.testing.assert_array_equal(delta_block, np.zeros_like(delta_block))

    # 7 raw-miss channels = 1 across every real bin.
    raw_miss_block = f[:tl, RAW_MISS_SLICE]
    np.testing.assert_array_equal(raw_miss_block, np.ones_like(raw_miss_block))

    # 3 delta-miss channels = 1 across every real bin.
    delta_miss_block = f[:tl, DELTA_MISS_SLICE]
    np.testing.assert_array_equal(delta_miss_block, np.ones_like(delta_miss_block))

    # Pad bins all zero on every channel.
    pad_block = f[tl:, :]
    np.testing.assert_array_equal(pad_block, np.zeros_like(pad_block))


def test_outlier_value_is_treated_as_missing(cfg):
    """HR=770 (real-data artifact max) must be dropped, leaving that bin NaN→imputed."""
    start = pd.Timestamp("2180-01-01 00:00:00")
    cohort = pd.DataFrame(
        [
            {
                "stay_id": 400,
                "subject_id": 4,
                "hadm_id": 4,
                "split": "train",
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
        ]
    )
    vitals = pd.DataFrame(
        [
            _tiny_vitals_row(400, minute=10, vital_name="Heart Rate", value=770.0),  # artifact
            _tiny_vitals_row(400, minute=70, vital_name="Heart Rate", value=80.0),
            # plus at least one valid reading for every other feature at bin 1 so
            # the stay isn't trivially all-missing for those and the train mean
            # for HR becomes 80.0 exactly.
            _tiny_vitals_row(400, minute=70, vital_name="Respiratory Rate", value=16.0),
            _tiny_vitals_row(400, minute=70, vital_name="O2 saturation pulseoxymetry", value=97.0),
            _tiny_vitals_row(400, minute=70, vital_name="Non Invasive Blood Pressure mean", value=80.0),
            _tiny_vitals_row(400, minute=70, vital_name="Non Invasive Blood Pressure systolic", value=120.0),
            _tiny_vitals_row(400, minute=70, vital_name="Temperature Fahrenheit", value=98.6),
            _tiny_vitals_row(400, minute=70, vital_name="GCS - Eye Opening", value=4.0),
            _tiny_vitals_row(400, minute=70, vital_name="GCS - Verbal Response", value=5.0),
            _tiny_vitals_row(400, minute=70, vital_name="GCS - Motor Response", value=6.0),
        ]
    )
    result = extract_vitals(vitals, cohort, cfg)
    assert result.imputation_stats["HR"] == pytest.approx(80.0)
    # Bin 0 should be HR-imputed (since the 770 was dropped) → miss indicator = 1.
    row = result.stay_ids.index(400)
    hr_idx = result.feature_names.index("HR")
    hr_miss_idx = result.feature_names.index("HR_miss")
    assert result.features[row, 0, hr_miss_idx].item() == 1.0
    assert result.features[row, 0, hr_idx].item() == pytest.approx(80.0)  # train mean fallback


def test_gcs_total_requires_all_three_components(cfg):
    """GCS_total is NaN for a bin with only eye + motor (verbal missing)."""
    start = pd.Timestamp("2180-01-01 00:00:00")
    cohort = pd.DataFrame(
        [
            {
                "stay_id": 500,
                "subject_id": 5,
                "hadm_id": 5,
                "split": "train",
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
        ]
    )
    # Bin 0: only eye + motor (no verbal) → GCS_total must be NaN → miss=1.
    # Bin 1: all three present → GCS_total = 4+5+6 = 15 → miss=0.
    rows = [
        _tiny_vitals_row(500, minute=10, vital_name="GCS - Eye Opening", value=4.0),
        _tiny_vitals_row(500, minute=10, vital_name="GCS - Motor Response", value=6.0),
        _tiny_vitals_row(500, minute=70, vital_name="GCS - Eye Opening", value=4.0),
        _tiny_vitals_row(500, minute=70, vital_name="GCS - Verbal Response", value=5.0),
        _tiny_vitals_row(500, minute=70, vital_name="GCS - Motor Response", value=6.0),
        # Ensure every non-GCS feature has some data so the train mean can be computed.
        _tiny_vitals_row(500, minute=10, vital_name="Heart Rate", value=80.0),
        _tiny_vitals_row(500, minute=10, vital_name="Respiratory Rate", value=16.0),
        _tiny_vitals_row(500, minute=10, vital_name="O2 saturation pulseoxymetry", value=97.0),
        _tiny_vitals_row(500, minute=10, vital_name="Non Invasive Blood Pressure mean", value=80.0),
        _tiny_vitals_row(500, minute=10, vital_name="Non Invasive Blood Pressure systolic", value=120.0),
        _tiny_vitals_row(500, minute=10, vital_name="Temperature Fahrenheit", value=98.6),
    ]
    result = extract_vitals(pd.DataFrame(rows), cohort, cfg)
    gcs_idx = result.feature_names.index("GCS_total")
    gcs_miss_idx = result.feature_names.index("GCS_miss")
    row = result.stay_ids.index(500)
    # Bin 0: GCS_total was missing (only 2 components); miss=1; after impute it
    # holds the train mean (which equals 15.0 here, bin 1 being the only training
    # observation). So assert miss=1 and value==train mean.
    assert result.features[row, 0, gcs_miss_idx].item() == 1.0
    assert result.features[row, 0, gcs_idx].item() == pytest.approx(
        result.imputation_stats["GCS_total"]
    )
    assert result.features[row, 1, gcs_miss_idx].item() == 0.0
    assert result.features[row, 1, gcs_idx].item() == pytest.approx(15.0)


# --------------------------------------------------------------------------- #
# Short-window forward-fill (the user-requested acceptance test)
# --------------------------------------------------------------------------- #


def test_short_window_full_data_in_bin0_forward_fills(tiny_env):
    """true_length=3, data only in bin 0. Requested contract:

    - bin 0 (real, data present): miss = 0 for all 7 raw features
    - bins 1, 2 (real but forward-filled): miss = 1 for all 7 raw features
    - bins 3–20 (padding): **every one of 20 channels = 0**, including miss

    Deltas for HR/RR/SpO2 at bin 0 are 0 by convention; at bins 1/2 they are
    0 by arithmetic (forward-fill leaves values unchanged), delta_miss
    follows orig_miss.
    """
    cohort, vitals, cfg = tiny_env
    result = extract_vitals(vitals, cohort, cfg)

    # stay 100 is the short-window case.
    row = result.stay_ids.index(100)
    tl = int(result.lengths[row].item())
    assert tl == 3

    f = result.features[row].numpy()  # (21, 20)

    # Raw values: bin 0 has the injected values; bins 1 and 2 forward-filled to match.
    hr_idx = result.feature_names.index("HR")
    for bin_i in range(3):
        assert f[bin_i, hr_idx] == pytest.approx(90.0)

    # Raw missingness: bin 0 → 0s, bins 1 and 2 → 1s.
    raw_miss_block = f[:, RAW_MISS_SLICE]  # (21, 7)
    np.testing.assert_array_equal(raw_miss_block[0], np.zeros(7, dtype="float32"))
    np.testing.assert_array_equal(raw_miss_block[1], np.ones(7, dtype="float32"))
    np.testing.assert_array_equal(raw_miss_block[2], np.ones(7, dtype="float32"))

    # Deltas at bin 0 = 0 by convention; bins 1/2 also 0 because forward-fill
    # propagated identical values.
    delta_block = f[:, DELTA_SLICE]
    np.testing.assert_array_equal(delta_block[0:3], np.zeros((3, 3), dtype="float32"))

    # Delta missingness: bin 0 = orig_miss[0, raw_idx] = 0; bin 1 = OR(miss[1], miss[0]) = 1.
    delta_miss_block = f[:, DELTA_MISS_SLICE]
    np.testing.assert_array_equal(delta_miss_block[0], np.zeros(3, dtype="float32"))
    np.testing.assert_array_equal(delta_miss_block[1], np.ones(3, dtype="float32"))
    np.testing.assert_array_equal(delta_miss_block[2], np.ones(3, dtype="float32"))

    # Padding bins: every channel zero, including miss.
    pad_block = f[tl:, :]
    assert pad_block.shape == (cfg.window.max_bins - tl, N_FEATURES)
    np.testing.assert_array_equal(pad_block, np.zeros_like(pad_block))


def test_pad_bins_all_zero_on_every_real_stay(fixture_result, cfg):
    """Defense against "miss indicator leaking into pad bins" regressions."""
    for row in range(fixture_result.features.shape[0]):
        tl = int(fixture_result.lengths[row].item())
        if tl < cfg.window.max_bins:
            pad = fixture_result.features[row, tl:, :].numpy()
            assert np.all(pad == 0.0), f"pad not zero for row {row}, stay_id={fixture_result.stay_ids[row]}"


def test_delta_at_bin_zero_is_zero(fixture_result):
    """delta[0] = 0 by convention (PRD §5.1)."""
    deltas_at_0 = fixture_result.features[:, 0, DELTA_SLICE].numpy()
    np.testing.assert_array_equal(deltas_at_0, np.zeros_like(deltas_at_0))


# --------------------------------------------------------------------------- #
# Governance: training-split statistics only
# --------------------------------------------------------------------------- #


def test_imputation_stats_use_get_train_stay_ids_only(monkeypatch, tiny_env):
    """Governance: vitals.py must call splits.get_train_stay_ids, not filter locally.

    The tiny_env has stay 200 in ``train`` with HR=60.0 and stay 100 in
    ``val`` with HR=90.0. We monkeypatch ``get_train_stay_ids`` to return
    **only stay 100**. If vitals.py actually uses it, the train mean for
    HR becomes 90.0. If it silently bypasses it via
    ``cohort[cohort.split=='train']``, the mean stays 60.0 and this test
    fires.
    """
    cohort, vitals, cfg = tiny_env

    def fake_get_train_stay_ids(c: pd.DataFrame) -> set[int]:
        return {100}

    monkeypatch.setattr(vitals_mod, "get_train_stay_ids", fake_get_train_stay_ids)
    result = extract_vitals(vitals, cohort, cfg)
    assert result.imputation_stats["HR"] == pytest.approx(90.0), (
        "extract_vitals ignored the monkeypatched get_train_stay_ids and "
        "used a local split filter — .cursorrules violation."
    )


def test_imputation_stats_shared_across_splits(tiny_env):
    """The train mean is the one imputation value used for val stays too.

    stay 100 (``val``) has all 7 features at bin 0, nothing at bins 1/2.
    Forward-fill handles bins 1/2 here, but because stay 100 is in val and
    the spec forbids per-split stats, ``imputation_stats`` must still be
    computed from the training split's data alone. We verify this by
    checking that ``imputation_stats["HR"]`` equals the training HR mean
    (60.0 in the tiny env — exclusively from stay 200).
    """
    cohort, vitals, cfg = tiny_env
    result = extract_vitals(vitals, cohort, cfg)
    # HR mean on the training set: stay 200 has HR=60.0 at five bins → mean = 60.0.
    assert result.imputation_stats["HR"] == pytest.approx(60.0)
    # RR mean on the training set: stay 200 has RR=18.0 at bin 0 only → mean = 18.0.
    assert result.imputation_stats["RR"] == pytest.approx(18.0)


def test_no_training_vitals_raises_loudly(tiny_env):
    """If every training stay is excluded, we must fail loudly — not impute with NaN."""
    cohort, vitals, cfg = tiny_env
    # Drop every vital row for the sole training stay (200).
    vitals = vitals[vitals["stay_id"] != 200]
    with pytest.raises(ValueError, match="training"):
        extract_vitals(vitals, cohort, cfg)


# --------------------------------------------------------------------------- #
# Artifact I/O
# --------------------------------------------------------------------------- #


def test_save_vitals_outputs_writes_all_artifacts(tmp_path, fixture_result):
    paths = save_vitals_outputs(fixture_result, tmp_path)
    for key, path in paths.items():
        assert path.exists(), f"{key} missing at {path}"

    # Spot-check that feature_names.json round-trips to the exact user contract.
    import json

    with paths["feature_names_json"].open("r") as fp:
        saved = json.load(fp)
    assert saved == fixture_result.feature_names
