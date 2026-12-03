"""Phase 3 - domain feature engineering (row-wise, leak-free)."""
from __future__ import annotations

import numpy as np
import pandas as pd

ENGINEERED_FEATURES = {
    "CREDIT_INCOME_RATIO": "Loan amount relative to annual income (leverage).",
    "ANNUITY_INCOME_RATIO": "Yearly instalment as a share of income (debt-service burden).",
    "CREDIT_TERM": "Annuity / credit = yearly repayment rate (inverse of loan length).",
    "GOODS_CREDIT_RATIO": "Price of goods / credit (how much of the loan is backed by goods).",
    "EMPLOYED_AGE_RATIO": "Years employed / age (job stability over working life).",
    "INCOME_PER_PERSON": "Income divided by family size (disposable income per member).",
    "EXT_SOURCE_MEAN": "Mean of the three external credit scores (aggregation).",
    "EXT_SOURCE_STD": "Disagreement between the external credit scores (aggregation).",
    "DOCUMENT_COUNT": "Number of documents provided (aggregation of FLAG_DOCUMENT_*).",
}


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.replace(0, np.nan)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["CREDIT_INCOME_RATIO"] = _safe_div(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"])
    df["ANNUITY_INCOME_RATIO"] = _safe_div(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"])
    df["CREDIT_TERM"] = _safe_div(df["AMT_ANNUITY"], df["AMT_CREDIT"])
    df["GOODS_CREDIT_RATIO"] = _safe_div(df["AMT_GOODS_PRICE"], df["AMT_CREDIT"])
    df["EMPLOYED_AGE_RATIO"] = _safe_div(df["YEARS_EMPLOYED"], df["AGE_YEARS"])
    df["INCOME_PER_PERSON"] = _safe_div(df["AMT_INCOME_TOTAL"], df["CNT_FAM_MEMBERS"])
    ext = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in df.columns]
    df["EXT_SOURCE_MEAN"] = df[ext].mean(axis=1)
    df["EXT_SOURCE_STD"] = df[ext].std(axis=1)
    docs = [c for c in df.columns if c.startswith("FLAG_DOCUMENT_")]
    df["DOCUMENT_COUNT"] = df[docs].sum(axis=1)
    return df
