"""Phase 3 - leak-free encoding & scaling pipeline.

All transformers below *learn* statistics (percentile caps, medians, modes,
category levels, target means, scaling parameters). They are wrapped in a
single scikit-learn ``ColumnTransformer`` so that, inside cross-validation or
when fitting on the training split, nothing is ever learned from validation /
test rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, RobustScaler,
                                   StandardScaler, TargetEncoder)

from .config import ID_COL, RANDOM_STATE, TARGET

# Heavily right-skewed money columns -> winsorize + log1p + RobustScaler
SKEWED_AMOUNT_COLS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
                      "AMT_GOODS_PRICE", "INCOME_PER_PERSON"]
HIGH_CARD_THRESHOLD = 10  # categoricals with more levels than this -> target encoding


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to percentiles learned on the data passed to ``fit``."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def _to_object(X):
    return pd.DataFrame(X).astype(object).where(pd.DataFrame(X).notna(), np.nan)


def split_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Assign every feature column to a preprocessing group."""
    feats = [c for c in df.columns if c not in (TARGET, ID_COL)]
    cat = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
    num = [c for c in feats if c not in cat]
    high_card = [c for c in cat if df[c].nunique() > HIGH_CARD_THRESHOLD]
    low_card = [c for c in cat if c not in high_card]
    binary = [c for c in num if df[c].dropna().nunique() <= 2]
    skewed = [c for c in SKEWED_AMOUNT_COLS if c in num]
    continuous = [c for c in num if c not in binary and c not in skewed]
    return {"skewed": skewed, "continuous": continuous, "binary": binary,
            "low_card": low_card, "high_card": high_card}


def build_preprocessor(df: pd.DataFrame, high_card_encoder: str = "target") -> ColumnTransformer:
    groups = split_columns(df)

    skewed_pipe = Pipeline([
        ("winsor", Winsorizer(0.01, 0.99)),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", RobustScaler()),
    ])
    cont_pipe = Pipeline([
        ("winsor", Winsorizer(0.01, 0.99)),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    binary_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent", add_indicator=True)),
    ])
    # Mode imputation + One-Hot Encoding, with the binary missingness flags kept
    # *outside* the encoder (otherwise every flag would be one-hot encoded twice).
    low_card_pipe = Pipeline([
        ("to_obj", FunctionTransformer(_to_object, feature_names_out="one-to-one")),
        ("impute_encode_flag", FeatureUnion([
            ("encoded", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ])),
            ("flags", MissingIndicator(features="missing-only", error_on_new=False)),
        ], verbose_feature_names_out=False)),
    ])
    if high_card_encoder == "target":
        hc_encoder = TargetEncoder(target_type="binary", cv=5, shuffle=True,
                                   random_state=RANDOM_STATE)
    else:  # frequency encoding alternative
        hc_encoder = FrequencyEncoder()
    high_card_pipe = Pipeline([
        ("to_obj", FunctionTransformer(_to_object, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encode", hc_encoder),
        ("scale", StandardScaler()),
    ])

    return ColumnTransformer([
        ("skewed", skewed_pipe, groups["skewed"]),
        ("continuous", cont_pipe, groups["continuous"]),
        ("binary", binary_pipe, groups["binary"]),
        ("low_card", low_card_pipe, groups["low_card"]),
        ("high_card", high_card_pipe, groups["high_card"]),
    ], remainder="drop", verbose_feature_names_out=True)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each category by its relative frequency in the fitting data."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.maps_ = [X[c].value_counts(normalize=True).to_dict() for c in X.columns]
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = np.column_stack([X.iloc[:, i].map(m).fillna(0.0).astype(float).values
                               for i, m in enumerate(self.maps_)])
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)
