| Model Name | ROC-AUC CV (mean ± std) | Test ROC-AUC | Precision@0.50 | Recall@0.50 | F1@0.50 | Tuned Threshold | Precision@tuned | Recall@tuned | F1@tuned | Log-Loss | Brier Score |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Random Forest (300 trees, max_depth=18, balanced_subsample) | 0.7508 ± 0.0060 | 0.7544 | 0.2273 | 0.4412 | 0.3001 | 0.5200 | 0.2351 | 0.3982 | 0.2956 | 0.4354 | 0.1345 |
| L2 Logistic Regression (Ridge, C=0.1, balanced) | 0.7509 ± 0.0067 | 0.7541 | 0.1636 | 0.6893 | 0.2645 | 0.6630 | 0.2302 | 0.4202 | 0.2974 | 0.5882 | 0.2013 |
| Vanilla Logistic Regression (no penalty, balanced) | 0.7508 ± 0.0066 | 0.7541 | 0.1636 | 0.6896 | 0.2644 | 0.6672 | 0.2328 | 0.4133 | 0.2978 | 0.5883 | 0.2013 |
| L1 Logistic Regression (Lasso, C=0.1, balanced) | 0.7508 ± 0.0067 | 0.7540 | 0.1635 | 0.6893 | 0.2643 | 0.6822 | 0.2419 | 0.3861 | 0.2975 | 0.5885 | 0.2014 |
| Decision Tree (max_depth=6, min_leaf=200, balanced) | 0.7253 ± 0.0057 | 0.7303 | 0.1549 | 0.6560 | 0.2507 | 0.6868 | 0.2165 | 0.3945 | 0.2796 | 0.6044 | 0.2082 |