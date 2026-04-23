# PRD: Sepsis Feature Extraction Pipeline

**Owner:** Eric Fu · **Team:** Tarun Sethi, Dhanrithii Deepa · **Course:** ML final project
**Last updated:** 2026-04-21

---

## 1. Context

We are building a multimodal ML system to predict sepsis onset 3 hours before clinical diagnosis in ICU patients, using MIMIC-IV v3.1. See the accompanying proposal for full scientific framing.

This repository covers **feature extraction and data processing only**. Model training, evaluation, and SHAP analysis live in a sibling repository owned by teammates.

**Cohort:** 57,120 ICU stays (11,227 sepsis positive, 45,893 negative), per proposal §2.2.

---

## 2. Scope

### In scope (this repo)

1. Load and validate the four raw CSVs delivered by teammates.
2. Build a clean cohort table with sepsis labels and windowing metadata.
3. Generate patient-level 70/10/20 train/val/test splits (no leakage).
4. Extract three modalities keyed on `stay_id`:
   - **Vitals**: `(T × 10)` time-series tensors with missingness masks.
   - **Labs**: fixed-size vectors (last value + missingness indicator).
   - **Radiology**: tokenized text (max 512 tokens, ClinicalBERT tokenizer) and pre-computed `[CLS]` embeddings (dim 768).
5. Build baseline aggregated features for sklearn models (mean, std, min, max, last per vital/lab).
6. Emit a single `manifest.json` that ties everything together.

### Out of scope

- Training any model (Temporal Transformer, Late Fusion, XGBoost, etc.).
- Evaluation metrics, cross-validation loops, SHAP.
- Re-querying BigQuery / MIMIC-IV (teammates already did this).

---

## 3. Inputs (schemas confirmed 2026-04-21)

All inputs live in `data/raw/`. Schemas below are **verified against the actual CSVs**.

### `cohort.csv` — post-regen (13 columns), no nulls except `time_to_sepsis_hrs`

| Column                 | Dtype    | Notes                                                                                  |
| ---------------------- | -------- | -------------------------------------------------------------------------------------- |
| `stay_id`              | int64    | **Primary key** across all downstream artifacts.                                       |
| `subject_id`           | int64    | Patient ID. Used for patient-level splits.                                             |
| `hadm_id`              | int64    | Hospital admission ID.                                                                 |
| `intime`               | str      | Parse as datetime. ICU admission.                                                      |
| `outtime`              | str      | Parse as datetime. ICU discharge.                                                      |
| `age`                  | int64    |                                                                                        |
| `gender`               | str      |                                                                                        |
| `label`                | int64    | 1 = sepsis positive, 0 = negative. Post-regen ~10.9% positive rate.                    |
| `time_to_sepsis_hrs`   | float    | Hours from `intime` to sepsis onset. Null for negatives. **Regression target.**        |
| `window_start`         | str      | Parse as datetime. Start of observation window (== `intime`).                          |
| `window_end`           | str      | Parse as datetime. End of observation window (3h before onset for positives; equivalent-duration for negatives). |
| `obs_hours`            | int64    | Observation window duration in hours, equals `(window_end − intime)_hours`. Convenience column from upstream SQL; no nulls. |
| `split`                | str      | Pre-assigned split ∈ {`train`, `val`, `test`}, stratified on `label` and grouped by `subject_id`. Pipeline **validates**, does not recompute. See §6.2. |

### `vitals_raw.csv` — 2,393,367 rows, LONG format (~42 rows/stay)

| Column                   | Dtype  | Notes                                                                                  |
| ------------------------ | ------ | -------------------------------------------------------------------------------------- |
| `stay_id`                | int64  |                                                                                        |
| `charttime`              | str    | Parse as datetime.                                                                     |
| `minutes_from_admission` | int64  | **Use this directly for time-bin assignment.** Simpler and more robust than timestamp arithmetic. |
| `itemid`                 | int64  | MIMIC item code.                                                                       |
| `vital_name`             | str    | Human-readable name. Pivot key.                                                        |
| `valuenum`               | float  | Measurement value.                                                                     |

### `labs_raw.csv` — 181,830 rows, LONG format (~3.2 rows/stay)

| Column                   | Dtype  | Notes                                                                                  |
| ------------------------ | ------ | -------------------------------------------------------------------------------------- |
| `subject_id`             | int64  |                                                                                        |
| `stay_id`                | int64  |                                                                                        |
| `charttime`              | str    | Parse as datetime.                                                                     |
| `minutes_from_admission` | int64  |                                                                                        |
| `itemid`                 | int64  |                                                                                        |
| `lab_name`               | str    | Pivot key.                                                                             |
| `valuenum`               | float  |                                                                                        |

### `Radiology_reports.csv` — 24,032 rows (~42% stay coverage)

| Column                   | Dtype  | Notes                                                                                  |
| ------------------------ | ------ | -------------------------------------------------------------------------------------- |
| `stay_id`                | int64  | Join key.                                                                              |
| `subject_id`             | int64  | Redundant with `stay_id`; kept for convenience.                                        |
| `note_id`                | str    | Unique report ID (useful for deduplication if concat is needed).                       |
| `charttime`              | str    | Parse as datetime.                                                                     |
| `minutes_from_admission` | int64  |                                                                                        |
| `report_text`            | str    | Raw report body. Feed to ClinicalBERT tokenizer.                                       |

### ⚠️ Windowing: cohort regeneration required

**Discovery (2026-04-21):** The current `window_start`/`window_end` columns encode a fixed 6h window from `intime` for every stay. This is inconsistent with the proposal's 3h-lead prediction task — for ~70% of positives (`time_to_sepsis_hrs < 9h`) the window extends into the lead period, and for ~30% of positives the window contains data from after sepsis onset (direct label leakage).

**Decision:** Re-run the cohort SQL with the proposal's original design (see §6 for full spec). The feature pipeline in this repo assumes the **regenerated** cohort, not the current one. Do not build features against the current `cohort.csv`.

**Post-regeneration expectations:**
- ~5,600 positives (down from 11,227), ~10.9% positive rate
- Variable observation windows: 3h–21h (positives) with duration-matched negatives
- `window_end` per positive = `intime + (time_to_sepsis_hrs − 3) hours`

### Radiology: multiple reports per stay are possible

24,032 reports across ~57k stays (~34% unique-stay coverage). Many stays have 0 reports; some have 2+. Per PRD §5.3: for each stay, take all in-window reports (within the **regenerated** per-stay `[window_start, window_end]`), order by `charttime`, concatenate with a single space separator. If total exceeds 512 tokens after tokenization, use `truncation=True` with `truncation_side="left"` to retain the most recent report.

---

## 4. Outputs

All outputs land under `data/processed/` and are keyed on `stay_id`. Format is **Parquet for tabular, `.pt` for tensors, JSON for the manifest**. This is the cleanest pattern for a downstream PyTorch `Dataset`:

- Parquet is columnar, typed, and ~10× faster than CSV.
- `.pt` files load directly with `torch.load()` and preserve dtypes / shapes.
- The manifest is the single source of truth linking everything.

### 4.1 File layout

```
data/processed/
├── manifest.json                   # single entry point
├── cohort_clean.parquet            # one row per stay_id (post-exclusion), with split assignment
├── excluded_stays.parquet          # dropped stay_ids + reason
├── vitals/
│   ├── sequences.pt                # Tensor(N, 21, 20) — padded to max window length (21 bins)
│   ├── lengths.pt                  # Tensor(N,) int32 — true bins per stay (3 to 21)
│   └── feature_names.json          # names of the 20 features, in order
├── labs/
│   └── features.parquet            # one row per stay_id: 4 values + 4 missingness flags
├── radiology/
│   ├── token_ids.pt                # Tensor(N, 512) int64, pad-truncated
│   ├── attention_mask.pt           # Tensor(N, 512) int64
│   ├── cls_embeddings.pt           # Tensor(N, 768) float32 (from Colab)
│   └── stay_ids.pt                 # Tensor(N,) int64, alignment with the above
└── baseline/
    └── aggregates.parquet          # one row per stay_id: sklearn-ready feature vector
                                    # (66 windowed stat features + age + gender_M)
```

All tensors are row-aligned to `cohort_clean.parquet`: row `i` in the parquet corresponds to index `i` in every `.pt` file. This is enforced at manifest-build time via an assertion.

**Vitals padding convention:** sequences are right-padded with zeros to the max window length (21 bins). Teammates derive attention masks from `lengths.pt` in their `DataLoader`:
```python
attn_mask = torch.arange(21).unsqueeze(0) < lengths.unsqueeze(1)   # (N, 21) bool
```

### 4.2 Manifest schema

`manifest.json` contains:

```json
{
  "created_at": "ISO8601",
  "n_stays": 51493,
  "n_positive": 5600,
  "positive_rate": 0.109,
  "splits": {"train": 36045, "val": 5149, "test": 10299},
  "feature_spec": {
    "vitals": {"shape": [21, 20], "note": "padded to 21 bins; 10 values + 10 missingness indicators per bin"},
    "labs":   {"dim": 8,  "note": "4 values + 4 missingness indicators"},
    "text":   {"token_dim": 512, "embedding_dim": 768}
  },
  "paths": { ... relative paths to each artifact ... },
  "stats": {
    "missing_rates": {"HR": 0.33, ...},
    "median_sequence_length": ...,
    "p95_sequence_length": ...,
    "sequence_length_histogram": { ... }
  }
}
```

Exact `n_stays` / `n_positive` depend on the regenerated cohort; values above are rough estimates from the ≥6h floor + duration-matched negatives plus the 2.2% no-vitals exclusion.

Teammates' `SepsisDataset(torch.utils.data.Dataset)` reads this manifest, loads the tensors once at init, and yields per-stay samples by index.

---

## 5. Feature specs

### 5.1 Vitals (padded `(N, 21, 20)` tensor, variable true length per stay)

Observation windows are variable (3–21 hours) under the regenerated cohort. Resample each stay to 1-hour bins, then right-pad with zeros to the max length of 21 bins. Store as a single `(N, 21, 20)` tensor plus a `lengths.pt` of shape `(N,)` giving each stay's true bin count. Teammates derive attention masks from lengths.

**Feature list — 10 values per time bin, in this order:**

| #  | Feature     | Source `vital_name`                           | Clip range (clinically plausible)             |
|----|-------------|-----------------------------------------------|-----------------------------------------------|
| 1  | HR          | `Heart Rate`                                  | [20, 220] bpm                                 |
| 2  | RR          | `Respiratory Rate`                            | [4, 60]                                       |
| 3  | SpO2        | `O2 saturation pulseoxymetry`                 | [50, 100] percent                             |
| 4  | MAP         | `Non Invasive Blood Pressure mean`            | [30, 180] mmHg                                |
| 5  | SBP         | `Non Invasive Blood Pressure systolic`        | [40, 250] mmHg                                |
| 6  | Temp_F      | `Temperature Fahrenheit`                      | [80, 110] **(data is in °F — do not convert)**|
| 7  | GCS_total   | sum of the 3 GCS components (see below)       | [3, 15]                                       |
| 8  | HR_delta    | `HR[t] - HR[t-1]`, `delta[0] = 0`             | (post-imputation)                             |
| 9  | RR_delta    | `RR[t] - RR[t-1]`                             | (post-imputation)                             |
| 10 | SpO2_delta  | `SpO2[t] - SpO2[t-1]`                         | (post-imputation)                             |

Followed by **10 binary missingness indicators** (`1` = the raw value was missing or out-of-range before imputation). Padded bins at the end of short sequences have all 20 features = 0; they are distinguished from real data only by `lengths.pt`.

**Outlier handling (BEFORE binning).** For each `vital_name`, drop rows where `valuenum` is outside the clip range above. Observed maxes in the raw data include HR=770, RR=7,000,400, SBP=1,025,100 — monitor/entry artifacts that would destroy normalization statistics if left in. Out-of-range → treat as missing, not clip-to-boundary.

**GCS handling.** Data has three separate components: `GCS - Eye Opening` (1–4), `GCS - Verbal Response` (1–5), `GCS - Motor Response` (1–6). For each 1-hour bin, compute per-component mean, round to nearest integer, then `GCS_total = eye + verbal + motor`. A bin's `GCS_total` is only valid if **all three** components have at least one measurement in that bin; otherwise mark missing.

**Resampling using `minutes_from_admission`:**
- **Step 0 (defense in depth):** call `windowing.filter_to_window(vitals_df, cohort)` to drop any event with `minutes_from_admission` outside `[0, (window_end − window_start)_minutes]`. Upstream re-exports are *supposed* to be strictly in-window, but a silent off-by-one here would leak post-onset vitals into the feature set. This is a **strict drop**, not a clamp — use `filter_to_window`, not just the clamping done by `assign_time_bins`.
- For each stay, compute `true_length = ceil((window_end - intime)_minutes / 60)` — will be 3–21.
- `bin = min(minutes_from_admission // 60, true_length - 1)` — bin ∈ {0, 1, ..., true_length − 1}.
- Within each `(stay_id, vital_name, bin)` group, take the mean `valuenum`.

**Imputation (training-split statistics only), applied per stay, within true length only:**
1. Forward-fill within each stay's true-length sequence.
2. For leading NaNs, fall back to the **training-split** training mean per `vital_name`.
3. Compute the 3 delta features after imputation.
4. Right-pad to 21 bins with zeros.
5. Final shape per stay: `(21, 20)` = 7 raw + 3 deltas + 10 missingness.

**Informative missingness — no-vitals stays are kept, not excluded.** In the April 2026 regen, 2,302 stays (~4.4% of the cohort) have zero rows in `vitals_raw.csv` for any of the 9 tracked `vital_name`s. An exclusion audit showed these stays are **66.5% sepsis-positive** (vs. ~12.5% cohort baseline) with **mean window 4.1h** (vs. 7.0h baseline) — the absence of routine vitals is highly concentrated among rapid-onset positives. Dropping them would silently remove ~27% of the positive cohort and bias model evaluation toward easier cases. Instead, these stays contribute a fully-imputed feature tensor: the 7 raw channels are filled with the training-split mean, the 3 delta channels are zero (constant values → zero deltas), and the 10 miss channels are 1 across every real bin so the downstream model can learn from this signal directly. `lengths.pt` is still set from `compute_true_length(cohort)`; these are windows that *existed*, we simply have no data for them. See `.cursorrules` "Informative missingness is data, not dirt."

**Excluded stays.** The only exclusion category for vitals is `window_too_short` (handled in the cohort integrity step, not in `vitals.py`). Dropped `stay_id`s are written to `data/processed/excluded_stays.parquet` by `01_build_cohort.py`:
- `window_too_short`: stays with `(window_end − window_start) < 3h`. The upstream SQL used a slightly looser `time_to_sepsis_hrs` floor than PRD §6.1, leaving ~20 positive stays with 2h–3h observation windows. Rather than loosen the PRD, exclude them here so the padded tensor's minimum real sequence length is still 3 bins. Expected count: ~20.

`vitals.py` itself raises on any unexpected error rather than silently excluding. Downstream modules (`labs.py`, `radiology.py`) follow the same policy.

### 5.2 Labs (per-stay fixed vector, dim 8)

**Feature list — 4 values + 4 missingness indicators:**

| # | Feature    | Source `lab_name`    | Units (confirmed) | Soft cap (clinically extreme but possible) |
|---|------------|----------------------|-------------------|--------------------------------------------|
| 1 | Lactate    | `Lactate`            | mmol/L            | cap at 30                                  |
| 2 | WBC        | `White Blood Cells`  | K/μL              | cap at 200                                 |
| 3 | Creatinine | `Creatinine`         | mg/dL             | cap at 20                                  |
| 4 | Platelets  | `Platelet Count`     | K/μL              | cap at 1500                                |

**Bilirubin is excluded** per proposal (2.4% coverage, insufficient to impute).

**Value handling.** Labs are cleaner than vitals (no egregious outliers — the observed maxes like Lactate=37 are biologically possible in severe shock). Use **soft caps**: clip-to-boundary values beyond the cap rather than treating as missing.

**Extraction:** for each stay, keep rows where `minutes_from_admission ≤ (window_end − intime)_minutes`, and for each `lab_name` take the **last** `valuenum` by `charttime` (equivalently by `minutes_from_admission`). If the stay has zero measurements for a lab, missingness indicator = 1 and the value is imputed with **training-split training mean** per lab.

### 5.3 Radiology (per-stay text)

- Use latest report in the window. If multiple, concatenate in chronological order.
- Tokenize with `emilyalsentzer/Bio_ClinicalBERT`, `max_length=512`, `truncation=True`, `padding="max_length"`.
- Stays with no report: `token_ids` = all pad, `attention_mask` = all zeros, `cls_embedding` = zero vector. Flag in manifest.
- Embedding step runs on **free Colab T4**, not locally. See §7.

### 5.4 Baseline aggregates (for sklearn models)

Per stay, for each vital and lab: mean, std, min, max, last, plus count of observations — 11 features × 6 stats = 66 windowed columns. One wide row per stay in `aggregates.parquet`.

**Static per-stay features (appended after the 66 stat columns, in this fixed order):**

| # | Feature    | Dtype  | Source                                | Encoding                                                    |
|---|------------|--------|---------------------------------------|-------------------------------------------------------------|
| 1 | `age`      | int64  | `cohort["age"]`                       | Pass-through. Integrity check asserts `age ∈ [18, 120]` with zero nulls. |
| 2 | `gender_M` | int64  | `cohort["gender"]`                    | Binary: 1 if `gender == "M"`, 0 if `gender == "F"`. Single column, **not one-hot**. Integrity check asserts `gender ∈ {"M", "F"}` with zero nulls. |

Static features are **not windowed, not aggregated, not imputed, not scaled**. Any scaling/standardization required by downstream models (e.g. LogReg) is the consumer's responsibility — `aggregates.parquet` stores raw values so every model (RF, LogReg, XGBoost) starts from the same source of truth. Scaling should be fit on the train split and applied (not re-fit) to val/test.

Total column count in `aggregates.parquet`: 3 metadata (`stay_id`, `label`, `split`) + 66 stats + 2 static = **71 columns**.

---

## 6. Cohort & splits

### 6.1 Cohort regeneration specification

The current `cohort.csv` is not usable as-is (see §3 windowing note). The regenerated cohort SQL must produce a `cohort.csv` with the following logic:

**Exclusions (applied in order):**
1. Age < 18
2. ICU LOS < 4h
3. `time_to_sepsis_hrs < 6h` for positives (new; guarantees ≥3h observation window + 3h lead)
4. `time_to_sepsis_hrs > 24h` for positives (unchanged)

**Window assignment:**
- **Positives:** `window_start = intime`, `window_end = intime + (time_to_sepsis_hrs − 3) hours`. Window duration ranges 3h–21h.
- **Negatives:** sample `window_duration` from the empirical positive distribution (e.g., draw uniformly from the set of positive window durations, seeded at 42). Set `window_start = intime`, `window_end = intime + window_duration`. This satisfies the proposal's "equivalent duration window" requirement and prevents observation-count bias.

**Downstream re-filtering:**
- `vitals_raw.csv`, `labs_raw.csv`, `Radiology_reports.csv` must be re-exported filtered to each stay's new `[window_start, window_end]`.

**Integrity assertions** (required to pass before feature extraction runs):
- For all positives: `window_end + 3h ≤ intime + time_to_sepsis_hrs`.
- For all stays: `(window_end − window_start)` ∈ [3h, 21h].
- No `subject_id` assignment leakage (enforced at split time, not cohort time).

**Expected post-regeneration counts:**
- Positives: ~5,600 (down from 11,227).
- Negatives: 45,893 (unchanged; just re-windowed).
- Total: ~51,500 stays, ~10.9% positive rate.

### 6.2 Splits (validation only)

Splits are assigned **upstream** in `cohort.csv`'s `split` column (values ∈ {`train`, `val`, `test`}, stratified on `label`, grouped by `subject_id`). This pipeline **reads** that column as the source of truth and **validates** it; it does **not** recompute splits.

The `validate_splits` module enforces all of the following. Any failure halts the pipeline:

1. **Column present, values valid.** A `split` column exists on `cohort.csv` and every value is in `{train, val, test}`.
2. **No nulls.** `cohort["split"].isna().sum() == 0`.
3. **Ratios within tolerance.** For each split, `|observed_fraction − target| ≤ 0.05`, where targets are `train=0.70, val=0.10, test=0.20`.
4. **Stratification.** The positive rate in each split, `mean(label==1)`, has a max−min spread strictly less than `0.02` across the three splits.
5. **Zero subject-level leakage.** No `subject_id` appears in more than one split.

The `split` column is **copied unchanged** into `cohort_clean.parquet` after exclusions are applied; exclusion of a stay does not alter the split assignments of any other stays.

---

## 7. Compute strategy

- **Local (Eric's machine)**: cohort, splits, windowing, vitals, labs, tokenization, baseline aggregates. All CPU-bound pandas/numpy work.
- **Colab free (T4)**: pre-compute ClinicalBERT `[CLS]` embeddings over tokenized radiology reports. Single pass, batch size 32, expected ~15–30 min for 35k reports. The output is a single `cls_embeddings.pt` file pulled back into `data/processed/radiology/`.

See `notebooks/99_colab_clinicalbert.ipynb` for the Colab runbook.

---

## 8. Acceptance criteria

A teammate should be able to clone this repo, `uv sync`, drop the four raw CSVs into `data/raw/`, run `uv run sepsis-features all`, and end up with `data/processed/` fully populated — with the Colab embedding step as the only manual detour.

- [ ] All scripts idempotent (re-running produces identical outputs given identical inputs).
- [ ] All random operations seeded.
- [ ] Every extractor function has a unit test using a 10-row synthetic fixture.
- [ ] `manifest.json` validates against a Pydantic schema.
- [ ] No `subject_id` leakage across splits (asserted).
- [ ] Missingness rates logged match those in proposal §2.2 within ±2%.
- [ ] Teammates can construct `SepsisDataset` from the manifest alone, no code-reading required.

---

## 9. Non-goals & open questions

- **We are not optimizing for speed.** Clarity and correctness over micro-optimization.
- **We are not building a web UI.** Stay in Python.
- **Resolved 2026-04-21**:
  - Windowing: proposal-faithful Option 2(ii) — variable windows ending at `onset − 3h` for positives, duration-matched for negatives, with `time_to_sepsis_hrs ≥ 6h` floor.
  - Schemas, vital/lab name mappings, clip ranges, GCS handling, padding convention — all locked (see §3, §5, and `config.yaml`).
- **Remaining dependency**: cohort must be regenerated per §6.1 before feature extraction runs. Feature pipeline code can be developed against the current CSVs for unit testing, but the production run must use the regenerated cohort.
