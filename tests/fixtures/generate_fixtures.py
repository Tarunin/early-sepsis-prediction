"""Generate synthetic fixtures for the sepsis feature extraction pipeline.

Produces four CSVs that match the PRD §3 schemas exactly, written to
``tests/fixtures/data/``. Every downstream module can be developed and tested
against these fixtures while the real MIMIC-IV CSVs are being regenerated
upstream by a teammate.

Cohort composition
------------------
50 stays total — 10 positive, 40 negative — across ~45 unique subjects.
A handful of subjects have two stays so the subject-level split logic can be
exercised later.

Variable observation windows (3h–21h) follow PRD §6.1:
    positives:  window_end = intime + (time_to_sepsis_hrs − 3) hours
    negatives:  window_end = intime + (duration drawn from the set of
                 positive durations, seeded at 42)

Edge cases included (so downstream modules have something real to defend)
    - ≥1 stay with zero vitals rows      (tests exclusion emission)
    - Several stays with zero radiology  (matches real ≈58% no-coverage)
    - ≥1 stay with exactly one lab row
    - ≥1 positive with tts = 6  (minimum 3h window)
    - ≥1 positive with tts = 24 (maximum 21h window)
    - A small fraction of out-of-range vital values (monitor artifacts)

Run
---
    uv run python tests/fixtures/generate_fixtures.py

All randomness is seeded. Re-running overwrites the four CSVs byte-identically.

Clinical note:
    Real MIMIC itemids are used (e.g. Heart Rate = 220045) so the fixtures
    look authentic to anyone familiar with MIMIC; feature extraction pivots
    on the string names (vital_name / lab_name) per PRD §5.1–§5.2, so the
    exact itemid values are cosmetic.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SEED: int = 42
N_POSITIVES: int = 10
N_NEGATIVES: int = 40
N_STAYS: int = N_POSITIVES + N_NEGATIVES
BASE_INTIME: datetime = datetime(2150, 1, 1, 8, 0, 0)
OUT_OF_RANGE_FRACTION: float = 0.03

# Paths: tests/fixtures/generate_fixtures.py → parents[2] = project root.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CONFIG_PATH: Path = PROJECT_ROOT / "config.yaml"
OUT_DIR: Path = PROJECT_ROOT / "tests" / "fixtures" / "data"

# Real MIMIC-IV itemids for authenticity; feature extraction keys on name strings.
ITEMID: dict[str, int] = {
    "Heart Rate": 220045,
    "Respiratory Rate": 220210,
    "O2 saturation pulseoxymetry": 220277,
    "Non Invasive Blood Pressure mean": 220181,
    "Non Invasive Blood Pressure systolic": 220179,
    "Temperature Fahrenheit": 223761,
    "GCS - Eye Opening": 220739,
    "GCS - Verbal Response": 223900,
    "GCS - Motor Response": 223901,
    "Lactate": 50813,
    "White Blood Cells": 51301,
    "Creatinine": 50912,
    "Platelet Count": 51265,
}

# Clinically plausible sampling distributions: (mean, sd) per vital.
# Kept narrower than the PRD clip ranges so most values pass the outlier filter.
VITAL_SAMPLE_PARAMS: dict[str, tuple[float, float]] = {
    "Heart Rate": (82.0, 18.0),
    "Respiratory Rate": (18.0, 5.0),
    "O2 saturation pulseoxymetry": (96.0, 3.0),
    "Non Invasive Blood Pressure mean": (82.0, 15.0),
    "Non Invasive Blood Pressure systolic": (122.0, 20.0),
    "Temperature Fahrenheit": (98.6, 1.3),
}

LAB_SAMPLE_PARAMS: dict[str, tuple[float, float]] = {
    "Lactate": (1.6, 1.0),
    "White Blood Cells": (11.0, 4.5),
    "Creatinine": (1.3, 0.8),
    "Platelet Count": (220.0, 90.0),
}

RADIOLOGY_TEMPLATES: list[str] = [
    "Portable chest radiograph. Bilateral patchy opacities, concerning for "
    "multifocal pneumonia. No pneumothorax. Cardiac silhouette within normal "
    "limits. Impression: findings most consistent with infectious process.",
    "CT abdomen and pelvis with contrast. No acute intra-abdominal process. "
    "Mild bowel wall thickening in the descending colon, nonspecific. No "
    "free air or free fluid. Impression: no acute surgical pathology.",
    "Chest X-ray, single view. Low lung volumes with bibasilar atelectasis. "
    "No focal consolidation or effusion. Endotracheal tube terminates 4 cm "
    "above the carina. Impression: stable postoperative chest.",
    "Portable AP chest. Worsening bilateral airspace opacities since prior. "
    "Differential includes pulmonary edema versus multifocal pneumonia in "
    "the appropriate clinical context. No pneumothorax.",
]

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("generate_fixtures")


def load_config() -> dict:
    """Load config.yaml from the project root.

    Clinical note:
        The fixture generator is the only file in the repo that hardcodes any
        clinical-domain strings (distribution parameters above). All *canonical*
        name strings come from config.yaml so that renaming a feature in config
        propagates here automatically.
    """
    with CONFIG_PATH.open("r") as fp:
        return yaml.safe_load(fp)


def _iso(ts: datetime) -> str:
    """Format timestamp the way MIMIC-IV exports: 'YYYY-MM-DD HH:MM:SS'."""
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def _assign_splits(cohort: pd.DataFrame) -> pd.Series:
    """Assign train/val/test to each stay via its subject_id.

    Deterministic (no RNG) so fixtures produce exactly 35/5/10 stays with
    a uniform 20% positive rate in every split — i.e. the strictest form of
    PRD §6.2's tolerance bounds. Random stratified splits on only 50 stays
    introduce enough variance that the ±5% ratio or <2% positive-rate-spread
    bounds fail on unlucky seeds; deterministic assignment removes the
    fixture-specific noise while still exercising the read-and-validate
    pipeline exactly the same as real data.

    Subject map (built to match the subject_id scheme in build_cohort):
        - Positive-only subjects 20001–20005 (each also owns one negative
          repeat stay 45..49): all → train.
        - Positive-only subjects 20006–20007: → train.
        - Positive-only subject 20008:        → val.
        - Positive-only subjects 20009–20010: → test.
        - Unique-negative subjects 20011–20033 (23): → train.
        - Unique-negative subjects 20034–20037 (4):  → val.
        - Unique-negative subjects 20038–20045 (8):  → test.

    Final stay counts: train=35 (7 pos), val=5 (1 pos), test=10 (2 pos).
    """
    train_subjects: set[int] = set(range(20001, 20008)) | set(range(20011, 20034))
    val_subjects: set[int] = {20008} | set(range(20034, 20038))
    test_subjects: set[int] = set(range(20009, 20011)) | set(range(20038, 20046))

    def _lookup(subject_id: int) -> str:
        if subject_id in train_subjects:
            return "train"
        if subject_id in val_subjects:
            return "val"
        if subject_id in test_subjects:
            return "test"
        raise ValueError(f"subject_id {subject_id} not in any split bucket")

    return cohort["subject_id"].apply(_lookup)


def build_cohort(rng: np.random.Generator) -> pd.DataFrame:
    """Build the 50-row cohort frame with windowing per PRD §6.1.

    Returns:
        pd.DataFrame with columns in the exact order of PRD §3 ``cohort.csv``
        (13 columns, including ``obs_hours`` and ``split``).
    """
    # --- positive time_to_sepsis_hrs: force min=6 and max=24 edge cases, rest
    # ---   uniformly spaced across [6, 24] so we exercise the whole range.
    positive_tts = np.array([6.0, 24.0] + list(rng.uniform(6.0, 24.0, N_POSITIVES - 2)))
    positive_tts = np.round(positive_tts, 1)
    positive_durations_h = positive_tts - 3.0

    # --- negative window durations: sample from positive duration set, seeded.
    negative_durations_h = rng.choice(positive_durations_h, size=N_NEGATIVES, replace=True)
    negative_durations_h = np.round(negative_durations_h, 1)

    # --- subjects: ~45 unique; ensure a handful repeat so split-leakage tests
    # ---   have something to catch. Stays 0..44 get their own subject;
    # ---   stays 45..49 reuse subjects 0..4.
    stay_ids = np.arange(10001, 10001 + N_STAYS)
    subject_ids = np.array([20001 + i if i < 45 else 20001 + (i - 45) for i in range(N_STAYS)])
    hadm_ids = np.arange(30001, 30001 + N_STAYS)

    # --- labels & durations wired together.
    labels = np.concatenate([np.ones(N_POSITIVES, dtype=int), np.zeros(N_NEGATIVES, dtype=int)])
    tts_values: list[float | None] = [float(t) for t in positive_tts] + [None] * N_NEGATIVES
    durations_h = np.concatenate([positive_durations_h, negative_durations_h])

    rows: list[dict] = []
    for idx in range(N_STAYS):
        intime = BASE_INTIME + timedelta(hours=int(rng.integers(0, 24 * 365)))
        duration_h = float(durations_h[idx])
        window_end = intime + timedelta(hours=duration_h)
        # ICU LOS: well over 4h, and always outlasts the window so §6.1 holds.
        outtime = window_end + timedelta(hours=float(rng.uniform(6.0, 72.0)))
        age = int(rng.integers(18, 95))
        gender = "M" if rng.random() < 0.55 else "F"

        rows.append(
            {
                "stay_id": int(stay_ids[idx]),
                "subject_id": int(subject_ids[idx]),
                "hadm_id": int(hadm_ids[idx]),
                "intime": _iso(intime),
                "outtime": _iso(outtime),
                "age": age,
                "gender": gender,
                "label": int(labels[idx]),
                "time_to_sepsis_hrs": tts_values[idx],
                "window_start": _iso(intime),
                "window_end": _iso(window_end),
            }
        )

    cohort = pd.DataFrame(rows)

    # obs_hours: integer hours between intime and window_end, matching the
    # upstream SQL's convenience column (PRD §3) and the windowing module's
    # ceil-based true_length convention. The real 52,467-stay cohort matches
    # ceil exactly (verified 2026-04-21); round() would disagree on any
    # non-integer-hour window (e.g. 17h06m).
    intime = pd.to_datetime(cohort["intime"])
    window_end = pd.to_datetime(cohort["window_end"])
    cohort["obs_hours"] = np.ceil(
        (window_end - intime).dt.total_seconds() / 3600.0
    ).astype("int64")

    # split: pre-assigned subject-level stratified split (PRD §6.2).
    cohort["split"] = _assign_splits(cohort)

    # Lock column order to PRD §3 (13 columns).
    return cohort[
        [
            "stay_id",
            "subject_id",
            "hadm_id",
            "intime",
            "outtime",
            "age",
            "gender",
            "label",
            "time_to_sepsis_hrs",
            "window_start",
            "window_end",
            "obs_hours",
            "split",
        ]
    ]


def _window_minutes(row: pd.Series) -> int:
    """Window length in whole minutes from the cohort row's intime/window_end."""
    start = pd.to_datetime(row["window_start"])
    end = pd.to_datetime(row["window_end"])
    return int((end - start).total_seconds() // 60)


def build_vitals(cohort: pd.DataFrame, rng: np.random.Generator, no_vitals_stay_id: int) -> pd.DataFrame:
    """Emit LONG-format vitals rows per PRD §3. Matches ~42 rows/stay on average.

    Clinical note:
        A small OUT_OF_RANGE_FRACTION of values are deliberately shoved past
        the clip ranges (e.g. HR=770) — real MIMIC has monitor-artifact spikes
        and the PRD §5.1 outlier filter is a load-bearing defense. Tests need
        something to filter.
    """
    vital_names: list[str] = list(VITAL_SAMPLE_PARAMS.keys())
    gcs_names: list[str] = ["GCS - Eye Opening", "GCS - Verbal Response", "GCS - Motor Response"]
    gcs_ranges: dict[str, tuple[int, int]] = {
        "GCS - Eye Opening": (1, 4),
        "GCS - Verbal Response": (1, 5),
        "GCS - Motor Response": (1, 6),
    }

    records: list[dict] = []
    for _, stay in cohort.iterrows():
        stay_id = int(stay["stay_id"])
        if stay_id == no_vitals_stay_id:
            continue  # zero-vitals edge case

        intime = pd.to_datetime(stay["intime"])
        window_mins = _window_minutes(stay)

        # ~6 rows/hour of continuous vitals + ~1 GCS assessment/hour:
        window_hours = max(1, window_mins // 60)
        n_continuous = window_hours * 6
        n_gcs = window_hours

        for _ in range(n_continuous):
            minute = int(rng.integers(0, window_mins))
            name = vital_names[int(rng.integers(0, len(vital_names)))]
            mean, sd = VITAL_SAMPLE_PARAMS[name]
            value = float(rng.normal(mean, sd))
            if rng.random() < OUT_OF_RANGE_FRACTION:
                # Spike past the clip range so the outlier filter has work to do.
                value = float(rng.choice([5.0, 770.0, 7_000.0]))
            records.append(
                {
                    "stay_id": stay_id,
                    "charttime": _iso(intime + timedelta(minutes=minute)),
                    "minutes_from_admission": minute,
                    "itemid": ITEMID[name],
                    "vital_name": name,
                    "valuenum": round(value, 2),
                }
            )

        for _ in range(n_gcs):
            minute = int(rng.integers(0, window_mins))
            for gcs_name in gcs_names:
                lo, hi = gcs_ranges[gcs_name]
                # Skew high (most ICU patients alert enough to score near max).
                value = int(np.clip(rng.normal(hi - 0.5, 0.8), lo, hi))
                records.append(
                    {
                        "stay_id": stay_id,
                        "charttime": _iso(intime + timedelta(minutes=minute)),
                        "minutes_from_admission": minute,
                        "itemid": ITEMID[gcs_name],
                        "vital_name": gcs_name,
                        "valuenum": float(value),
                    }
                )

    vitals = pd.DataFrame.from_records(records)
    return vitals[["stay_id", "charttime", "minutes_from_admission", "itemid", "vital_name", "valuenum"]]


def build_labs(cohort: pd.DataFrame, rng: np.random.Generator, one_lab_stay_id: int) -> pd.DataFrame:
    """Emit LONG-format labs rows per PRD §3. ~3 rows/stay on average."""
    lab_names: list[str] = list(LAB_SAMPLE_PARAMS.keys())

    records: list[dict] = []
    for _, stay in cohort.iterrows():
        stay_id = int(stay["stay_id"])
        subject_id = int(stay["subject_id"])
        intime = pd.to_datetime(stay["intime"])
        window_mins = _window_minutes(stay)

        n_labs = 1 if stay_id == one_lab_stay_id else int(rng.integers(2, 6))
        for _ in range(n_labs):
            minute = int(rng.integers(0, window_mins))
            name = lab_names[int(rng.integers(0, len(lab_names)))]
            mean, sd = LAB_SAMPLE_PARAMS[name]
            # Lognormal-ish for creatinine/lactate, normal for WBC/platelets.
            if name in {"Lactate", "Creatinine"}:
                value = float(np.abs(rng.normal(mean, sd)) + 0.1)
            else:
                value = float(max(rng.normal(mean, sd), 0.1))
            records.append(
                {
                    "subject_id": subject_id,
                    "stay_id": stay_id,
                    "charttime": _iso(intime + timedelta(minutes=minute)),
                    "minutes_from_admission": minute,
                    "itemid": ITEMID[name],
                    "lab_name": name,
                    "valuenum": round(value, 2),
                }
            )

    labs = pd.DataFrame.from_records(records)
    return labs[["subject_id", "stay_id", "charttime", "minutes_from_admission", "itemid", "lab_name", "valuenum"]]


def build_radiology(cohort: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Emit radiology rows per PRD §3. ~42% stay coverage; some stays have 2+ reports."""
    records: list[dict] = []
    note_counter = 40001

    for _, stay in cohort.iterrows():
        stay_id = int(stay["stay_id"])
        subject_id = int(stay["subject_id"])
        intime = pd.to_datetime(stay["intime"])
        window_mins = _window_minutes(stay)

        # 42% chance of any report; of those, 25% get two reports.
        if rng.random() >= 0.42:
            continue
        n_reports = 2 if rng.random() < 0.25 else 1

        # Sort minutes ascending so downstream "chronological concat" is well-defined.
        minutes = sorted(int(rng.integers(0, max(window_mins, 1))) for _ in range(n_reports))
        for minute in minutes:
            template = RADIOLOGY_TEMPLATES[int(rng.integers(0, len(RADIOLOGY_TEMPLATES)))]
            records.append(
                {
                    "stay_id": stay_id,
                    "subject_id": subject_id,
                    "note_id": f"NOTE{note_counter:06d}",
                    "charttime": _iso(intime + timedelta(minutes=minute)),
                    "minutes_from_admission": minute,
                    "report_text": template,
                }
            )
            note_counter += 1

    radiology = pd.DataFrame.from_records(records)
    return radiology[["stay_id", "subject_id", "note_id", "charttime", "minutes_from_admission", "report_text"]]


def main() -> None:
    cfg = load_config()
    # Sanity-check that the vital/lab names in config match what this generator
    # emits. This is the canary for "someone renamed a feature in config.yaml
    # and forgot to update the fixture generator."
    cfg_vitals = set(cfg["vitals"]["features"][k]["source"] for k in cfg["vitals"]["features"])
    cfg_gcs = set(cfg["vitals"]["gcs"]["components"][k]["source"] for k in cfg["vitals"]["gcs"]["components"])
    cfg_labs = set(cfg["labs"]["features"][k]["source"] for k in cfg["labs"]["features"])
    missing = (cfg_vitals | cfg_gcs | cfg_labs) - set(ITEMID.keys())
    if missing:
        raise RuntimeError(
            f"config.yaml names not covered by ITEMID map in this fixture "
            f"generator: {sorted(missing)}. Update ITEMID and "
            f"VITAL_SAMPLE_PARAMS / LAB_SAMPLE_PARAMS accordingly."
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    cohort = build_cohort(rng)
    # Pick the edge-case stays from the already-built cohort so they're deterministic.
    no_vitals_stay = int(cohort.iloc[5]["stay_id"])       # a positive, zero vitals
    one_lab_stay = int(cohort.iloc[12]["stay_id"])        # a negative, exactly 1 lab

    vitals = build_vitals(cohort, rng, no_vitals_stay_id=no_vitals_stay)
    labs = build_labs(cohort, rng, one_lab_stay_id=one_lab_stay)
    radiology = build_radiology(cohort, rng)

    cohort_path = OUT_DIR / "cohort.csv"
    vitals_path = OUT_DIR / "vitals_raw.csv"
    labs_path = OUT_DIR / "labs_raw.csv"
    radiology_path = OUT_DIR / "Radiology_reports.csv"

    # Canary: obs_hours must equal ceil((window_end − window_start) / 3600s).
    # Catches any future refactor that diverges the fixture from the
    # windowing module's convention (the real data matches exactly as of
    # 2026-04-21; if this ever drifts we want a loud failure here, not a
    # quiet off-by-one downstream).
    _ws = pd.to_datetime(cohort["window_start"])
    _we = pd.to_datetime(cohort["window_end"])
    _expected_obs = np.ceil((_we - _ws).dt.total_seconds() / 3600.0).astype("int64")
    _mismatch = cohort["obs_hours"].astype("int64") != _expected_obs
    if _mismatch.any():
        bad = cohort.loc[_mismatch, ["stay_id", "window_start", "window_end", "obs_hours"]].copy()
        bad["expected_obs_hours"] = _expected_obs[_mismatch].values
        raise AssertionError(
            "obs_hours does not match ceil((window_end − window_start) / 3600s); "
            f"fixture is internally inconsistent:\n{bad.to_string(index=False)}"
        )

    cohort.to_csv(cohort_path, index=False)
    vitals.to_csv(vitals_path, index=False)
    labs.to_csv(labs_path, index=False)
    radiology.to_csv(radiology_path, index=False)

    log.info("Wrote %s (%d rows)", cohort_path.relative_to(PROJECT_ROOT), len(cohort))
    log.info("Wrote %s (%d rows)", vitals_path.relative_to(PROJECT_ROOT), len(vitals))
    log.info("Wrote %s (%d rows)", labs_path.relative_to(PROJECT_ROOT), len(labs))
    log.info("Wrote %s (%d rows)", radiology_path.relative_to(PROJECT_ROOT), len(radiology))
    log.info(
        "Edge cases: no-vitals stay_id=%d, one-lab stay_id=%d, %d stays with zero radiology.",
        no_vitals_stay,
        one_lab_stay,
        N_STAYS - radiology["stay_id"].nunique(),
    )


if __name__ == "__main__":
    main()
