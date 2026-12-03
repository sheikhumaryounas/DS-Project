| Model Name | ROC-AUC CV (mean ± std) | Test ROC-AUC | Precision@0.50 | Recall@0.50 | F1@0.50 | Tuned Threshold | Precision@tuned | Recall@tuned | F1@tuned | Log-Loss | Brier Score |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Random Forest (300 trees, max_depth=18, balanced_subsample) | 0.7508 ± 0.0063 | 0.7553 | 0.2269 | 0.4388 | 0.2991 | 0.5226 | 0.2374 | 0.3915 | 0.2956 | 0.4335 | 0.1338 |
| Vanilla Logistic Regression (no penalty, balanced) | 0.7508 ± 0.0066 | 0.7541 | 0.1633 | 0.6890 | 0.2641 | 0.6715 | 0.2344 | 0.4052 | 0.2970 | 0.5881 | 0.2012 |
| L2 Logistic Regression (Ridge, C=0.1, balanced) | 0.7508 ± 0.0067 | 0.7541 | 0.1638 | 0.6898 | 0.2647 | 0.6673 | 0.2330 | 0.4133 | 0.2980 | 0.5883 | 0.2013 |
| L1 Logistic Regression (Lasso, C=0.1, balanced) | 0.7508 ± 0.0068 | 0.7540 | 0.1636 | 0.6893 | 0.2645 | 0.6590 | 0.2289 | 0.4262 | 0.2979 | 0.5884 | 0.2014 |
| Decision Tree (max_depth=6, min_leaf=200, balanced) | 0.7253 ± 0.0057 | 0.7303 | 0.1549 | 0.6560 | 0.2507 | 0.6868 | 0.2165 | 0.3945 | 0.2796 | 0.6044 | 0.2082 |