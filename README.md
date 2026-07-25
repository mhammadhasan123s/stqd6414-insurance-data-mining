# Medical Insurance Cost — Data Transformation & Reduction

> **Course:** STQD6414 — Data Mining
> **Assignment:** Presentation 2 (10 marks)
> **Institution:** Universiti Kebangsaan Malaysia (UKM)
> **Dataset:** Medical Insurance Cost — Kaggle
> **Link:** https://www.kaggle.com/datasets/mosapabdelghany/medical-insurance-cost-dataset

---

## Research Objective

Apply data transformation (normalization, discretization, smoothing) and data reduction (numerosity and dimensionality) to the medical insurance dataset to prepare it for downstream analysis.

---

## Repository Structure

```
stqd6414-dm-assignment2/
├── data/
│   └── raw/
│       └── insurance.csv             ← original dataset (1,338 rows × 7 columns)
├── R/
│   └── DM_Assignment2_Final.R        ← SINGLE script: full pipeline
├── docs/
│   └── Presentation_2.pdf            ← Assignment brief
└── README.md
```

---

## Dataset

| Variable | Type | Description |
|---|---|---|
| `age` | numeric | Policyholder age (18–64) |
| `sex` | categorical | Gender (male/female) |
| `bmi` | numeric | Body Mass Index (15.96–53.13) |
| `children` | numeric | Number of dependants (0–5) |
| `smoker` | categorical | Smoking status (yes/no) |
| `region` | categorical | US residential region (4 levels) |
| `charges` | numeric | Annual insurance cost (USD) — target variable |

- **1,338 rows, zero missing values**
- `charges` is strongly right-skewed (skewness ≈ 1.51) → main normalization target
- `bmi` is near-normal (skewness ≈ 0.28) → mild transformation needed

---

## Pipeline

```
Raw Data → Normalization → Discretization → Smoothing → Reduction → Output
```

| Section | Methods | Plots |
|---|---|---|
| 1 · Understanding | str(), summary(), skewness | — |
| 2 · Normalization | Box-Cox (charges & BMI) + Z-score (BMI) | 8 |
| 3 · Discretization | Equal-Width, Equal-Frequency, ChiM supervised | 3 |
| 4 · Smoothing | Box Kernel, Normal Kernel, Moving Average × 2 vars | 6 |
| 5 · Reduction | Stratified Sampling, AIC selection, PCA | 3 |
| 6 · Summary | Full pipeline stats printed | — |

---

## Normalization

| Variable | Skewness Before | Method | Skewness After |
|---|---|---|---|
| `charges` | 1.51 | Box-Cox (λ ≈ 0.08) | ≈ −0.09 |
| `bmi` | 0.28 | Box-Cox (λ ≈ 1.9) | ≈ 0.00 |
| `bmi` (scale) | — | Z-score (on Box-Cox result) | Mean=0, SD=1 |

**When to use:**
- **Box-Cox** — skewed data; automatically finds the best power transformation
- **Z-score** — when variables need the same scale for model comparison

---

## Discretization

| Method | Variable | Bins | Type |
|---|---|---|---|
| Equal-Width | BMI (normalised) | 5 | Unsupervised |
| Equal-Frequency | Charges (normalised) | 5 | Unsupervised |
| ChiM | Charges (normalised) vs Smoker | Data-driven | Supervised |

---

## Smoothing

Applied to **Age vs Charges** and **BMI vs Charges**:

| Method | Key Parameter | Colour |
|---|---|---|
| Box Kernel (`ksmooth`) | bandwidth = 3 | Red |
| Normal Kernel (`ksmooth`) | bandwidth = 2 | Blue |
| Moving Average (`stats::filter`) | window = 20 (Age), 5 (BMI) | Dark Green |

**Finding:** Normal Kernel provides the smoothest continuous trend. Window size differs between Age (w=20) and BMI (w=5) because BMI values are more densely distributed along the x-axis.

---

## Data Reduction

| Method | Type | Before | After | Info Retained |
|---|---|---|---|---|
| Stratified Sampling (10%) | Numerosity | 1,338 rows | ~134 rows | ~90% (class proportions preserved) |
| AIC Feature Selection | Dimensionality | 3 variables | 3 variables | 100% (all variables informative) |
| PCA | Dimensionality | 3 variables | 1 component (PC1) | ~43% of variance |

**AIC conclusion:** `charges ~ age + bmi + children` is the best model. No variable can be eliminated without information loss.

**PCA conclusion:** PC1 alone explains ~43% of variance; PC1+PC2 explain ~76%. Retaining PC1+PC2 is recommended if an 80% threshold is needed.

---

## How to Run

### Requirements
- R ≥ 4.1
- Packages: `MASS`, `moments`, `ggplot2`, `discretization`, `dplyr`, `knitr`
  (all auto-installed by the script)

### Steps
```r
setwd("path/to/stqd6414-dm-assignment2")
source("R/DM_Assignment2_Final.R")
```

---

## Script History (consolidated)

| Draft file | Content | Status |
|---|---|---|
| `pre2_normalization.R` | Normalization only (Box-Cox + Z-score) | Replaced |
| `pre2_step2_3_4.R` | Normalization + Discretization + Smoothing; `choose.files()` issues | Replaced |
| `presentation2-1122.R` | Most complete — all 5 sections but with `install.packages()` inline | Replaced |
| `step4.R` | Smoothing only (duplicate of section in above) | Replaced |
| **`DM_Assignment2_Final.R`** | Clean, portable, complete pipeline | **Use this** |
