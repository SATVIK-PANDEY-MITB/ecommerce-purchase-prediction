"""Paths and experiment settings, shared by every script and notebook."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Set UCI_DATA_DIR to keep the (large) data somewhere other than ./data.
DATA_DIR = Path(os.environ.get("UCI_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT / "models"
LEGACY_MODEL_DIR = MODEL_DIR / "legacy"
REPORTS_DIR = ROOT / "reports"

SEED = 42
RAW_FILES = {"oct": "2019-Oct.csv", "nov": "2019-Nov.csv"}
USER_FRACTION = 0.05

# Prediction task: at a cutoff, use the previous LOOKBACK_DAYS of behaviour to
# predict whether a user purchases during the next HORIZON_DAYS.
LOOKBACK_DAYS = 14
HORIZON_DAYS = 7
TRAIN_CUTOFFS = ["2019-10-15", "2019-10-22", "2019-10-29"]  # labels end 4 Nov
VALID_CUTOFF = "2019-11-08"  # labels 8-14 Nov: before the 15-17 Nov tracking anomaly
TEST_CUTOFF = "2019-11-24"  # labels 24-30 Nov: the last full week of data
