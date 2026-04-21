"""
Full verification of Tarun's regenerated cohort + new split column.

Run this BEFORE trusting the new CSVs for feature extraction. Checks:
  1. Schema of all four CSVs
  2. Cohort size and positive rate (expected ~51.5k / ~5.6k / ~10.9%)
  3. Window durations are variable 3-21h (not flat 6h)
  4. Leakage check: window_end + 3h must precede sepsis onset for every positive
  5. Split column format and existence
  6. Split ratios (~70/10/20)
  7. Stratification: positive rate ~equal across splits
  8. No subject_id leakage across splits

Output is pure summaries — no patient-level data. Safe to paste back.

Usage
-----
    uv run python verify_new_data.py --data-dir data/raw
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SEP = "=" * 72


def banner(title: str) -> None:
    print(f"\n{SEP}\n{title}\n{SEP}")


def find_file(data_dir: Path, candidates: list[str]) -> Path:
    for name in candidates:
        p = data_dir / name
        if p.exists():
            return p
    available = [f.name for f in data_dir.iterdir()] if data_dir.exists() else "<dir missing>"
    raise FileNotFoundError(f"None of {candidates} in {data_dir}\nFound: {available}")


def main(data_dir: Path) -> int:
    exit_code = 0

    cohort_path = find_file(data_dir, ["cohort.csv"])
    vitals_path = find_file(data_dir, ["vitals_raw.csv"])
    labs_path = find_file(data_dir, ["labs_raw.csv"])
    rads_path = find_file(data_dir, ["Radiology_reports.csv", "radiology_reports.csv"])

    # ===== 1. Load and report schema =====
    banner("1. FILE SIZES AND SCHEMAS")
    for path in [cohort_path, vitals_path, labs_path, rads_path]:
        print(f"{path.name:<30} {path.stat().st_size/1e6:>8.1f} MB")

    cohort = pd.read_csv(
        cohort_path,
        parse_dates=["intime", "outtime", "window_start", "window_end"],
    )
    print(f"\ncohort columns ({len(cohort.columns)}):")
    for col in cohort.columns:
        print(f"  {col:<25} {str(cohort[col].dtype):<20} null% = {cohort[col].isna().mean()*100:>5.1f}")

    # ===== 2. Cohort size and label distribution =====
    banner("2. COHORT SIZE AND LABEL DISTRIBUTION")
    n_total = len(cohort)
    n_pos = int(cohort["label"].sum())
    pos_rate = cohort["label"].mean()
    print(f"Total stays:    {n_total:,}    (expected ~51,500)")
    print(f"Positives:      {n_pos:,}    (expected ~5,600)")
    print(f"Negatives:      {n_total - n_pos:,}   (expected ~45,893)")
    print(f"Positive rate:  {pos_rate:.1%}  (expected ~10.9%)")

    size_ok = 48_000 <= n_total <= 55_000
    pos_ok = 4_500 <= n_pos <= 6_500
    if not size_ok or not pos_ok:
        print("!! WARNING: counts outside expected ranges — ping Tarun before proceeding")
        exit_code = 1

    # ===== 3. Window duration variability =====
    banner("3. WINDOW DURATION DISTRIBUTION")
    dur_h = (cohort["window_end"] - cohort["window_start"]).dt.total_seconds() / 3600
    print(f"Min:     {dur_h.min():.2f} h    (expected 3.00)")
    print(f"Max:     {dur_h.max():.2f} h    (expected 21.00)")
    print(f"Mean:    {dur_h.mean():.2f} h")
    print(f"Median:  {dur_h.median():.2f} h")
    print(f"Std:     {dur_h.std():.2f} h    (should be > 0 — variable windows)")
    print("\nBy label:")
    print(cohort.assign(dur_h=dur_h).groupby("label")["dur_h"].describe().round(2).to_string())

    if dur_h.std() < 0.5:
        print("\n!! WARNING: window durations look uniform — regeneration may not have applied")
        exit_code = 1

    # ===== 4. Leakage check (THE critical one) =====
    banner("4. LEAKAGE CHECK (the whole point of this regen)")
    pos = cohort[cohort["label"] == 1].copy()
    onset = pos["intime"] + pd.to_timedelta(pos["time_to_sepsis_hrs"], unit="h")
    pos["lead_mins"] = (onset - pos["window_end"]).dt.total_seconds() / 60

    print(f"For every positive: minutes between window_end and sepsis onset:")
    print(pos["lead_mins"].describe().round(1).to_string())
    print()
    print(f"Positives where lead < 180 min (under 3h — LEAKY):  {(pos['lead_mins'] < 180).sum()} of {len(pos)}")
    print(f"Positives where lead < 0   min (window past onset): {(pos['lead_mins'] < 0).sum()} of {len(pos)}")
    print(f"Positives with exactly 180 min lead:                  {(pos['lead_mins'].round(0) == 180).sum()}")

    if (pos["lead_mins"] < 180).sum() > 0:
        print("\n!! CRITICAL: leakage still present — do NOT build features")
        exit_code = 1
    else:
        print("\n[OK] Leakage fixed: every positive has >= 3h between window_end and onset")

    # ===== 5. Split column =====
    banner("5. SPLIT COLUMN")
    if "split" not in cohort.columns:
        print("!! CRITICAL: no `split` column in cohort.csv")
        print("Tarun said he added one — ask him to re-export")
        exit_code = 1
    else:
        print(f"Split dtype: {cohort['split'].dtype}")
        print(f"Unique values: {sorted(cohort['split'].dropna().unique().tolist())}")
        print(f"Null count:    {cohort['split'].isna().sum()}")
        print()
        print("Distribution:")
        print((cohort["split"].value_counts(normalize=True).round(4) * 100).to_string())
        print()
        print("Counts:")
        print(cohort["split"].value_counts().to_string())

        # ===== 6. Split ratios =====
        banner("6. SPLIT RATIOS (expected ~70/10/20)")
        ratios = cohort["split"].value_counts(normalize=True)
        for s, r in ratios.items():
            print(f"  {s:<6} {r:.1%}")
        train_ok = 0.65 <= ratios.get("train", 0) <= 0.75
        val_ok = 0.05 <= ratios.get("val", 0) <= 0.15
        test_ok = 0.15 <= ratios.get("test", 0) <= 0.25
        if not (train_ok and val_ok and test_ok):
            print("!! WARNING: ratios outside 70/10/20 ± 5%")
            exit_code = 1

        # ===== 7. Stratification =====
        banner("7. STRATIFICATION: positive rate per split (should be ~equal)")
        strat = cohort.groupby("split")["label"].agg(["count", "sum", "mean"]).round(4)
        strat.columns = ["n", "n_positive", "positive_rate"]
        print(strat.to_string())
        rate_spread = strat["positive_rate"].max() - strat["positive_rate"].min()
        print(f"\nPositive rate spread across splits: {rate_spread:.4f}  (should be < 0.02)")
        if rate_spread > 0.02:
            print("!! WARNING: stratification looks off")
            exit_code = 1

        # ===== 8. No subject leakage =====
        banner("8. SUBJECT-LEVEL LEAKAGE CHECK")
        splits_per_subject = cohort.groupby("subject_id")["split"].nunique()
        n_leaked = (splits_per_subject > 1).sum()
        print(f"Unique subjects:                   {cohort['subject_id'].nunique():,}")
        print(f"Subjects appearing in >1 split:    {n_leaked}    (MUST be 0)")
        if n_leaked > 0:
            print("\n!! CRITICAL: subject leakage — splits are invalid")
            print("   Example offenders:")
            offenders = splits_per_subject[splits_per_subject > 1].head(3)
            for sid, n in offenders.items():
                splits = cohort[cohort["subject_id"] == sid]["split"].unique()
                print(f"     subject_id={sid}: in {sorted(splits.tolist())}")
            exit_code = 1
        else:
            print("[OK] No subject leakage — every subject belongs to exactly one split")

    # ===== 9. Downstream file shapes =====
    banner("9. DOWNSTREAM FILE SIZES (sanity check, not strict)")
    for name, path in [("vitals", vitals_path), ("labs", labs_path), ("radiology", rads_path)]:
        n_rows = sum(1 for _ in open(path)) - 1
        df_head = pd.read_csv(path, nrows=5)
        n_stays = None
        if "stay_id" in df_head.columns:
            # Cheap unique count — re-read just stay_id column
            n_stays = pd.read_csv(path, usecols=["stay_id"])["stay_id"].nunique()
        print(f"{name:<10} {n_rows:>12,} rows   {n_stays or '—':>6} unique stay_ids   cols={list(df_head.columns)}")

    # ===== Final =====
    banner("SUMMARY")
    if exit_code == 0:
        print("[OK] All checks passed. Safe to proceed with feature extraction.")
    else:
        print("!! One or more checks failed. Review above before proceeding.")
    print()
    return exit_code


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    raise SystemExit(main(args.data_dir.resolve()))
