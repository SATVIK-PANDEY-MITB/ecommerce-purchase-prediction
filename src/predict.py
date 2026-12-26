"""Score users with the saved model.

Input: a CSV of events with the raw dataset's columns (event_time, event_type,
product_id, category_id, price, user_id, user_session). Include at least the 14
days before the cutoff. Events at or after the cutoff are ignored.

    python -m src.predict --events examples/sample_events.csv --cutoff 2019-11-24
"""

import argparse

import joblib
import pandas as pd

from src.config import MODEL_DIR
from src.features import build_features
from src.train import predict_calibrated

REQUIRED = ["event_time", "event_type", "product_id", "category_id",
            "price", "user_id", "user_session"]


def score_users(events, cutoff, bundle=None):
    """Return purchase probability for each user active before the cutoff."""
    missing = [c for c in REQUIRED if c not in events.columns]
    if missing:
        raise ValueError(f"events is missing columns: {missing}")
    # Only load model files you trust: joblib/pickle can execute code.
    bundle = bundle or joblib.load(MODEL_DIR / "conversion_model.joblib")
    X = build_features(events, cutoff)
    if X.empty:
        raise ValueError("no events in the lookback window before the cutoff")
    p = predict_calibrated(bundle["model"], bundle["calibrator"], X)
    return pd.DataFrame(
        {"purchase_probability": p, "predicted_buyer": p >= bundle["threshold"]}, index=X.index
    ).sort_values("purchase_probability", ascending=False)


def read_events(path):
    events = pd.read_csv(path)
    times = pd.to_datetime(events["event_time"], utc=True)
    return events.assign(event_time=times.dt.tz_localize(None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True)
    parser.add_argument("--cutoff", required=True, help="prediction time in UTC, e.g. 2019-11-24")
    parser.add_argument("--output", help="optional CSV path")
    args = parser.parse_args()
    result = score_users(read_events(args.events), args.cutoff)
    if args.output:
        result.to_csv(args.output)
    print(result.round(4).to_string())
