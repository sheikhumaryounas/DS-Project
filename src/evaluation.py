"""Phase 5 - evaluation helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (brier_score_loss, f1_score, log_loss, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


def best_f1_threshold(y_true, proba) -> float:
    """Threshold that maximises class-1 F1 (chosen on the validation split)."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.nanargmax(f1[:-1])])


def class1_metrics(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
    }


def evaluate_model(name, y_test, p_test, threshold, cv_scores) -> dict:
    at50 = class1_metrics(y_test, p_test, 0.5)
    tuned = class1_metrics(y_test, p_test, threshold)
    p_clip = np.clip(p_test, 1e-15, 1 - 1e-15)
    return {
        "Model Name": name,
        "CV ROC-AUC (mean)": np.mean(cv_scores),
        "CV ROC-AUC (std)": np.std(cv_scores),
        "Test ROC-AUC": roc_auc_score(y_test, p_test),
        "Precision@0.50": at50["precision"],
        "Recall@0.50": at50["recall"],
        "F1@0.50": at50["f1"],
        "Tuned Threshold": threshold,
        "Precision@tuned": tuned["precision"],
        "Recall@tuned": tuned["recall"],
        "F1@tuned": tuned["f1"],
        "Log-Loss": log_loss(y_test, p_clip),
        "Brier Score": brier_score_loss(y_test, p_test),
    }


def format_leaderboard(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.insert(1, "ROC-AUC CV (mean ± std)",
               out["CV ROC-AUC (mean)"].map("{:.4f}".format) + " ± "
               + out["CV ROC-AUC (std)"].map("{:.4f}".format))
    out = out.drop(columns=["CV ROC-AUC (mean)", "CV ROC-AUC (std)"])
    return out.sort_values("Test ROC-AUC", ascending=False).reset_index(drop=True)
