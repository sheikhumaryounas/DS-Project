# Home Credit Default Risk — Leak-Free Binary Classification Pipeline

Data Science course project (Fall 2026). We predict whether a loan applicant will face payment
difficulties (`TARGET = 1`) or repay on time (`TARGET = 0`) using the **Home Credit Default Risk**
dataset, following all six project phases: data cleaning, EDA & statistical testing, feature engineering &
imbalance handling, classification modeling, evaluation & explainability, and documentation.

## Final leaderboard (held-out test split, 46,127 applications)

ROC-AUC is the primary metric (5-fold stratified CV on the training split + held-out test). Precision / Recall /
F1 are for class 1 at the default 0.50 threshold and at the threshold tuned on the validation split.

| Model Name | ROC-AUC CV (mean ± std) | Test ROC-AUC | Precision@0.50 | Recall@0.50 | F1@0.50 | Tuned Threshold | Precision@tuned | Recall@tuned | F1@tuned | Log-Loss | Brier Score |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Random Forest (300 trees, max_depth=18, balanced_subsample) | 0.7508 ± 0.0063 | 0.7553 | 0.2269 | 0.4388 | 0.2991 | 0.5226 | 0.2374 | 0.3915 | 0.2956 | 0.4335 | 0.1338 |
| Vanilla Logistic Regression (no penalty, balanced) | 0.7508 ± 0.0066 | 0.7541 | 0.1633 | 0.6890 | 0.2641 | 0.6715 | 0.2344 | 0.4052 | 0.2970 | 0.5881 | 0.2012 |
| L2 Logistic Regression (Ridge, C=0.1, balanced) | 0.7508 ± 0.0067 | 0.7541 | 0.1638 | 0.6898 | 0.2647 | 0.6673 | 0.2330 | 0.4133 | 0.2980 | 0.5883 | 0.2013 |
| L1 Logistic Regression (Lasso, C=0.1, balanced) | 0.7508 ± 0.0068 | 0.7540 | 0.1636 | 0.6893 | 0.2645 | 0.6590 | 0.2289 | 0.4262 | 0.2979 | 0.5884 | 0.2014 |
| Decision Tree (max_depth=6, min_leaf=200, balanced) | 0.7253 ± 0.0057 | 0.7303 | 0.1549 | 0.6560 | 0.2507 | 0.6868 | 0.2165 | 0.3945 | 0.2796 | 0.6044 | 0.2082 |

**Takeaways:** Random Forest has the highest test ROC-AUC, the three logistic regressions are practically tied with it,
and the L2 Logistic Regression (C = 0.1) is the recommended interpretable scorecard (odds ratios in notebook 05).
Thresholds are tuned on the validation split by maximising class-1 F1.

## Repository structure

```
├── notebooks/                  # executed Jupyter notebooks (run in order)
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_modeling.ipynb
│   └── 05_evaluation.ipynb
├── src/                        # reusable, modular code imported by the notebooks
│   ├── config.py               # paths, split sizes, constants
│   ├── cleaning.py             # stateless cleaning (sentinel flag, day->year, XNA, drop policy)
│   ├── features.py             # 9 engineered domain features
│   ├── preprocessing.py        # leak-free ColumnTransformer (winsorizer, imputers + flags, OHE, TargetEncoder, scalers)
│   └── evaluation.py           # threshold tuning, metrics, leaderboard
├── cleaned_data/               # cleaned train / validation / test splits + cleaned application_test (csv.gz)
├── dashboard/app.py            # Streamlit dashboard that renders any executed notebook
├── reports/                    # final PDF report, leaderboard, figures, CSV/JSON outputs, predictions
├── slides/                     # viva slides (PDF)
├── data/                       # raw CSVs (git-ignored, see below)
└── requirements.txt            # pinned dependencies
```

## Setup

```bash
git clone https://github.com/sheikhumaryounas/DS-Project.git
cd DS-Project
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset download

The raw CSV files are **not** committed (`data/` is in `.gitignore`).

1. Download `home-credit-default-risk.zip` from Google Classroom (GCR).
2. Extract the three CSV files into `data/raw/` (ignore the `__MACOSX/` and `.DS_Store` entries):

```bash
mkdir -p data/raw
unzip -j home-credit-default-risk.zip "home-credit-default-risk/*.csv" -d data/raw
```

Expected files and shapes (verified in notebook 01):

| File | Rows | Columns |
|---|---|---|
| `data/raw/application_train.csv` | 307,511 | 122 |
| `data/raw/application_test.csv` | 48,744 | 121 |
| `data/raw/HomeCredit_columns_description.csv` | 219 | 5 |

## Reproducing the results

Run the notebooks in order (from the `notebooks/` folder or with nbconvert):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_cleaning.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_feature_engineering.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_modeling.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/05_evaluation.ipynb
```

* `01` writes the cleaned datasets to `cleaned_data/`.
* `04` saves fitted pipelines to `models/` (git-ignored) and predictions / CV scores to `reports/`.
* `05` writes `reports/leaderboard.csv` and the evaluation figures.

If you only want to use the provided cleaned datasets, you can skip `01` and start from `02`.

## Dashboard

The dashboard accepts an executed notebook and displays it (sections, tables, figures, outline) together with
the model leaderboard:

```bash
streamlit run dashboard/app.py
```

Upload any `.ipynb` file in the sidebar, or pick one of the project notebooks from `notebooks/`.

## Leak-free design

1. Stateless row-wise fixes only (sentinel flag, day → year conversion, placeholder → NaN) before the split.
2. **Stratified 70 / 15 / 15 train / validation / test split** before anything is fitted.
3. Drop list, imputers (+ missingness flags), winsorization caps, encoders (in-fold `TargetEncoder`), scalers and
   class weights are learned on the training rows only — and re-learned inside every CV fold via `Pipeline`.
4. Hyper-parameters and decision thresholds are chosen on the validation split; the test split is used once.

## Report & slides

* Consolidated report: [`reports/Home_Credit_Default_Risk_Report.pdf`](reports/Home_Credit_Default_Risk_Report.pdf)
* Viva slides: [`slides/Home_Credit_Default_Risk_Slides.pdf`](slides/Home_Credit_Default_Risk_Slides.pdf)
