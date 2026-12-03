"""Phase 1 - stateless (row-wise) cleaning steps.

Every function here only looks at a single row at a time (no statistics are
learned from the data), so it is safe to apply before the train/validation/test
split without leaking information. Anything that *learns* from data (imputers,
winsorization caps, encoders, scalers) lives in ``preprocessing.py`` and is fit
on the training split only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DAYS_EMPLOYED_SENTINEL, EXPECTED_SHAPES, MISSING_DROP_THRESHOLD

# Day-count columns stored as negative "days before application"
DAY_COLUMNS = {
    "DAYS_BIRTH": "AGE_YEARS",
    "DAYS_EMPLOYED": "YEARS_EMPLOYED",
    "DAYS_ID_PUBLISH": "YEARS_ID_PUBLISH",
    "DAYS_REGISTRATION": "YEARS_REGISTRATION",
    "DAYS_LAST_PHONE_CHANGE": "YEARS_LAST_PHONE_CHANGE",
}

# Rare / placeholder categorical codes that really mean "unknown"
RARE_TO_NAN = {
    "CODE_GENDER": ["XNA"],
    "NAME_FAMILY_STATUS": ["Unknown"],
}

BUILDING_SUFFIXES = ("_AVG", "_MODE", "_MEDI")


def check_shapes(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Compare the received shapes with the shapes listed in the brief."""
    rows = []
    for name, df in (("application_train.csv", train), ("application_test.csv", test)):
        exp = EXPECTED_SHAPES[name]
        rows.append({"file": name, "received_rows": df.shape[0], "received_cols": df.shape[1],
                     "expected_rows": exp[0], "expected_cols": exp[1],
                     "match": df.shape == exp})
    return pd.DataFrame(rows)


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    """Missing count and percentage for every column that has nulls."""
    miss = df.isna().sum()
    out = pd.DataFrame({"missing": miss, "missing_pct": 100 * miss / len(df)})
    return out[out.missing > 0].sort_values("missing_pct", ascending=False)


def building_duplicate_columns(columns) -> list[str]:
    """_MODE / _MEDI numeric building statistics that duplicate the _AVG version."""
    cols = set(columns)
    drop = []
    for c in columns:
        for suf in ("_MODE", "_MEDI"):
            if c.endswith(suf):
                base = c[: -len(suf)] + "_AVG"
                if base in cols:
                    drop.append(c)
    return drop


def columns_to_drop(train: pd.DataFrame, threshold: float = MISSING_DROP_THRESHOLD) -> list[str]:
    """Columns dropped by the cleaning policy (decided on the training data only)."""
    miss = train.isna().mean()
    high_missing = miss[miss > threshold].index.tolist()
    dup_building = building_duplicate_columns(train.columns)
    return sorted(set(high_missing) | set(dup_building))


def clean_frame(df: pd.DataFrame, drop_cols: list[str] | None = None) -> pd.DataFrame:
    """Apply all stateless cleaning steps to a raw application table."""
    df = df.copy()

    # 1) DAYS_EMPLOYED sentinel -> flag + NaN
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL).astype(int)
    df.loc[df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL, "DAYS_EMPLOYED"] = np.nan

    # 2) negative day counts -> positive years
    for src, dst in DAY_COLUMNS.items():
        df[dst] = (-df[src]) / 365.25
        df = df.drop(columns=src)

    # 3) rare / placeholder categories -> NaN (imputed later inside the pipeline)
    for col, bad in RARE_TO_NAN.items():
        df[col] = df[col].where(~df[col].isin(bad), np.nan)

    # ORGANIZATION_TYPE == 'XNA' is a *structural* value (pensioners / unemployed),
    # so we keep it as its own explicit level instead of treating it as missing.
    df["ORGANIZATION_TYPE"] = df["ORGANIZATION_TYPE"].replace({"XNA": "Not_Applicable"})

    # 4) policy-based column drops
    if drop_cols:
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df


def iqr_outlier_summary(df: pd.DataFrame, cols) -> pd.DataFrame:
    """IQR (1.5x) and percentile based outlier diagnostics."""
    rows = []
    for c in cols:
        s = df[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append({
            "column": c, "Q1": q1, "Q3": q3, "IQR": iqr, "lower_fence": lo, "upper_fence": hi,
            "n_outliers_iqr": int(((s < lo) | (s > hi)).sum()),
            "pct_outliers_iqr": 100 * ((s < lo) | (s > hi)).mean(),
            "p01": s.quantile(0.01), "p99": s.quantile(0.99), "max": s.max(),
        })
    return pd.DataFrame(rows).set_index("column")
