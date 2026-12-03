"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "cleaned_data"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

TRAIN_RAW = RAW_DIR / "application_train.csv"
TEST_RAW = RAW_DIR / "application_test.csv"
DICT_RAW = RAW_DIR / "HomeCredit_columns_description.csv"

EXPECTED_SHAPES = {
    "application_train.csv": (307_511, 122),
    "application_test.csv": (48_744, 121),
}

TARGET = "TARGET"
ID_COL = "SK_ID_CURR"
RANDOM_STATE = 42

# Split proportions (train / validation / test)
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Columns with more than this share of missing values are dropped
MISSING_DROP_THRESHOLD = 0.60

# Sentinel value used by Home Credit for "not employed" (pensioners / unemployed)
DAYS_EMPLOYED_SENTINEL = 365243

for _d in (CLEAN_DIR, REPORTS_DIR, FIG_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
