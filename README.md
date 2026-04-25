# Early Sepsis Prediction Using Time-Series Data and Clinical Notes

A multimodal machine learning pipeline for early sepsis prediction on MIMIC-IV ICU data, addressing both binary onset classification and time-to-sepsis regression at a 3-hour prediction horizon.

**Authors:** Tarun Sethi, Dhanrithii Deepa, Eric Fu  
**Course:** CS 6140 Machine Learning, Northeastern University, Spring 2026

---

## Results

### Classification (Test Set, n=10,320)

| Model | AUROC | AUPRC | F1 | Sens@Spec0.9 |
|---|---|---|---|---|
| Logistic Regression | 0.7004 | 0.2046 | 0.2853 | 0.2748 |
| Random Forest | 0.8340 | 0.4703 | 0.4517 | 0.5232 |
| Temporal Transformer | **0.9775** | **0.8920** | **0.8169** | **0.9691** |
| ClinicalBERT† | 0.6451 | 0.2411 | 0.3061 | 0.2246 |
| Late Fusion (LR+RF+Transformer) | 0.9770 | 0.8391 | 0.8243 | 0.9727 |

†ClinicalBERT evaluated on report-patient subset only (n=3,083, 15.3% positive rate)

### Regression (Test Set, n=1,099 positive patients)

| Model | MAE (hrs) | RMSE (hrs) |
|---|---|---|
| Random Forest | 2.33 | 3.03 |
| XGBoost | 1.93 | 2.62 |
| Transformer | 2.05 | 2.81 |
| Regression Fusion (RF+XGB+Transformer) | **1.91** | **2.60** |

Naive baseline MAE: 3.76 hrs

---

## Figures

### ROC Curves
<img src="docs/figures/roc_curves.png" width="700"/>

### Precision-Recall Curves
<img src="docs/figures/pr_curves.png" width="700"/>

### Regression: Predicted vs Actual Time to Sepsis
<img src="docs/figures/regression_predictions.png" width="900"/>

---

## Dataset

This project uses [MIMIC-IV](https://physionet.org/content/mimiciv/), a freely accessible ICU EHR dataset from Beth Israel Deaconess Medical Center. Access requires completing the PhysioNet credentialing process.

- 51,065 ICU stays (10.1% sepsis positive)
- Sepsis-3 definition (SOFA score increase ≥ 2 with suspected infection)
- 3-hour prediction horizon before clinical diagnosis
- Train/val/test split: 35,678 / 5,067 / 10,320 (stratified by subject_id)

---

## Repository Structure

```
├── notebooks/
│   ├── logistic_regression.ipynb    # Logistic Regression classifier
│   ├── XGBoost_RF_baseline.ipynb    # Random Forest classifier + XGBoost regressor
│   ├── temporal_transformer.ipynb   # Temporal Transformer (classification + regression)
│   ├── clinicalbert.ipynb           # ClinicalBERT frozen classifier
│   ├── late_fusion.ipynb            # Classification + regression fusion
│   └── visualizations.ipynb        # All figures
├── scripts/
│   ├── 01_build_cohort.py           # Cohort construction with Sepsis-3 labels
│   ├── 02_extract_vitals.py         # Vital sign time-series extraction
│   ├── 03_extract_labs.py           # Laboratory value extraction
│   ├── 04_extract_radiology.py      # Radiology report extraction
│   ├── 05_extract_aggregates.py     # Summary statistics matrix (68 features)
│   └── 06_build_manifest.py         # Row-alignment manifest
├── src/sepsis_features/             # Core pipeline library
├── tests/                           # Governance test suite
└── docs/
    ├── figures/                     # All model figures
    └── predictions/                 # Final model test predictions
```

---

## Setup

### Requirements

```bash
pip install uv
uv sync
```

Or with pip:

```bash
pip install -r requirements.txt
```

### Data

1. Obtain MIMIC-IV access at [physionet.org](https://physionet.org/content/mimiciv/)
2. Update `config.yaml` with your MIMIC-IV data path
3. Run the pipeline scripts in order:

```bash
python scripts/01_build_cohort.py
python scripts/02_extract_vitals.py
python scripts/03_extract_labs.py
python scripts/04_extract_radiology.py
python scripts/05_extract_aggregates.py
python scripts/06_build_manifest.py
```

### Running Models

All model notebooks are designed to run in Google Colab with a T4 GPU (free tier). Mount your Google Drive and update `YOUR_FOLDER` in each notebook to your project folder name.

```python
from google.colab import drive
drive.mount('/content/drive')

DRIVE_BASE = '/content/drive/MyDrive/YOUR_FOLDER'
```

Notebook run order:
1. `logistic_regression.ipynb` -- Logistic Regression classifier
2. `XGBoost_RF_baseline.ipynb` -- Random Forest classifier + XGBoost regressor 
3. `temporal_transformer.ipynb` -- Temporal Transformer classifier + regressor 
4. `clinicalbert.ipynb` -- ClinicalBERT frozen classifier 
5. `late_fusion.ipynb` -- Classification and regression fusion (requires outputs from 1-3)
6. `visualizations.ipynb` -- All figures (requires all outputs)

---

## Pipeline Design

### Missingness as Signal

Rather than excluding stays with missing modalities, we preserve missingness indicators as features. Measurement-count columns (`HR_count`, `SpO2_count`, etc.) are among the top predictors in the Random Forest baseline -- stays with zero in-window vitals have a 53.7% sepsis-positive rate, nearly 5x the cohort baseline.

### Leakage Prevention

All imputation statistics are computed exclusively on the training split and reused identically for validation and test. Every feature extractor re-enforces the observation window at extraction time, independent of upstream SQL filters. These constraints are verified by a governance test suite in `tests/`.

### Feature Sets

| Task | Features | Source |
|---|---|---|
| Classification (LR, RF) | 68 aggregate stats + age + gender | `aggregates.parquet` |
| Classification (Transformer) | Raw time-series (21 timesteps × 20 features) | `vitals.pt` |
| Classification (BERT) | CLS embeddings (768-dim) | `cls_embeddings.pt` |
| Regression (all models) | 57 aggregate stats (leaky cols removed) | `aggregates.parquet` |

---

## Tests

```bash
pytest tests/
```

The test suite covers cohort construction, feature extraction, split integrity, and imputation governance.

---

## References

1. Alsentzer et al. Publicly Available Clinical BERT Embeddings. *Clinical NLP Workshop*, 2019.
2. Che et al. Recurrent Neural Networks for Multivariate Time Series with Missing Values. *Scientific Reports*, 2018.
3. Huang et al. Fusion of Medical Imaging and Electronic Health Records Using Deep Learning. *npj Digital Medicine*, 2020.
4. Johnson et al. MIMIC-IV, a Freely Accessible Electronic Health Record Dataset. *Scientific Data*, 2023.
5. Kapoor and Narayanan. Leakage and the Reproducibility Crisis in Machine-Learning-Based Science. *Patterns*, 2023.
6. Kumar et al. Duration of Hypotension Before Initiation of Effective Antimicrobial Therapy. *Critical Care Medicine*, 2006.
7. Lauritsen et al. Explainable Artificial Intelligence Model to Predict Acute Critical Illness from EHR. *Nature Communications*, 2020.
8. Little and Rubin. Statistical Analysis with Missing Data. *Wiley*, 2019.
9. Reyna et al. Early Prediction of Sepsis from Clinical Data: The PhysioNet Challenge 2019. *Computing in Cardiology*, 2020.
10. Rhee et al. Incidence and Trends of Sepsis in US Hospitals. *JAMA*, 2017.
11. Seymour et al. Time to Treatment and Mortality During Mandated Emergency Care for Sepsis. *NEJM*, 2017.
12. Seymour et al. Assessment of Clinical Criteria for Sepsis (Sepsis-3). *JAMA*, 2016.
13. Singer et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). *JAMA*, 2016.
