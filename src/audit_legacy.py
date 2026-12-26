"""Leakage audit of the original (January 2026) modelling dataset.

Reproduces the ROC-AUC of ~0.998 reported by notebook 06 and shows where it
comes from. Reads the original ``ml_ready_user_events.csv``, which cannot be
regenerated exactly because notebook 03 was executed out of order.

    python -m src.audit_legacy --data path/to/ml_ready_user_events.csv
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from src.config import INTERIM_DIR, LEGACY_MODEL_DIR, PROCESSED_DIR, RAW_FILES, REPORTS_DIR

DROP = [
    "user_id", "user_session", "product_id", "purchases",
    "first_purchase_time", "first_purchase_time_x", "first_purchase_time_y",
]
DATETIME = ["event_time", "session_start", "session_end", "first_purchase_time"]


def notebook_06_matrix(df):
    """Same transformations, in the same order, as notebook 06."""
    funnel = pd.crosstab(df["user_session"], df["event_type"]).rename(
        columns={"view": "views", "cart": "carts", "purchase": "purchases"}
    )[["views", "carts", "purchases"]]
    funnel["view_to_cart_rate"] = funnel["carts"] / (funnel["views"] + 1)
    funnel["cart_to_purchase_rate"] = funnel["purchases"] / (funnel["carts"] + 1)
    df = df.merge(funnel.reset_index(), on="user_session", how="left")
    categories = df.groupby("user_id")["category_code"].nunique()
    df["unique_categories"] = df["user_id"].map(categories)
    for col in DATETIME:
        if col in df.columns:
            parsed = pd.to_datetime(df[col], errors="coerce")
            df[col] = parsed.astype("int64") // 10**9
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype("category").cat.codes
    X = df.drop(columns=DROP + ["user_converted"], errors="ignore")
    return X, df["user_converted"]


def fit_and_score(X, y, train, test):
    model = LGBMClassifier(
        n_estimators=500, max_depth=8, learning_rate=0.03,
        class_weight="balanced", random_state=42, verbose=-1, n_jobs=8,
    )
    model.fit(X.iloc[train], y.iloc[train])
    return score(y.iloc[test], model.predict_proba(X.iloc[test])[:, 1])


def score(y, p):
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "n_test": int(len(y)),
        "test_positive_rate": float(np.mean(y)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=PROCESSED_DIR / "ml_ready_user_events.csv")
    args = parser.parse_args()

    raw = pd.read_csv(args.data)
    X, y = notebook_06_matrix(raw.copy())
    rows = np.arange(len(X))
    train, test = train_test_split(rows, test_size=0.2, stratify=y, random_state=42)

    is_purchase = (raw["event_type"] == "purchase").to_numpy()
    viewers = raw.loc[raw["event_type"] == "view", "user_id"].unique()
    no_view = (~raw["user_id"].isin(viewers)).to_numpy()
    in_train = set(raw["user_id"].iloc[train])
    facts = {
        "rows": len(raw),
        "users": int(raw["user_id"].nunique()),
        "events_per_user": len(raw) / raw["user_id"].nunique(),
        "positive_rows": int(y.sum()),
        "positive_rows_that_are_the_purchase_event": int((is_purchase & (y == 1)).sum()),
        # Blank when none of the user's sampled events is a view, i.e. the only
        # sampled event is a cart or purchase: a disguised copy of the label.
        "viewed_price_missing_given_positive": float(no_view[y == 1].mean()),
        "viewed_price_missing_given_negative": float(no_view[y == 0].mean()),
        "purchase_rows_labelled_negative": int((is_purchase & (y == 0)).sum()),
        "test_rows_whose_user_is_in_train": float(
            raw["user_id"].iloc[test].isin(in_train).mean()
        ),
    }

    # With the raw purchaser lists (python -m src.data), check the labels themselves.
    lists = [INTERIM_DIR / f"purchasers_{m}.parquet" for m in RAW_FILES]
    if all(p.exists() for p in lists):
        buyers = pd.concat([pd.read_parquet(p) for p in lists])["user_id"]
        label = raw.groupby("user_id")["user_converted"].max()
        negative = label.index[label == 0]
        facts["users_labelled_negative"] = len(negative)
        facts["users_labelled_negative_who_purchased"] = int(negative.isin(buyers).sum())

    results = {}
    saved = joblib.load(LEGACY_MODEL_DIR / "conversion_lgbm_model.joblib")
    results["Saved LightGBM, original split"] = score(
        y.iloc[test], saved.predict_proba(X.iloc[test])[:, 1]
    )
    results["cart_to_purchase_rate alone, no model"] = score(
        y.iloc[test], X["cart_to_purchase_rate"].iloc[test]
    )
    clean = X.drop(columns=["event_type", "cart_to_purchase_rate"])
    results["Retrained without event_type, cart_to_purchase_rate"] = fit_and_score(
        clean, y, train, test
    )

    # A conversion model never gets to see the purchase event as an input row.
    kept = np.flatnonzero(~is_purchase)
    a, b = train_test_split(kept, test_size=0.2, stratify=y.iloc[kept], random_state=42)
    results["+ purchase-event rows removed"] = fit_and_score(clean, y, a, b)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    a, b = next(splitter.split(kept, groups=raw["user_id"].iloc[kept]))
    results["+ no user in both train and test"] = fit_and_score(
        clean, y, kept[a], kept[b]
    )
    # Every aggregate was computed over all of a user's or session's events,
    # including the purchase. Keep only attributes of the event row itself.
    row_only = X[["price", "event_hour", "event_day", "event_weekday", "is_weekend",
                  "category_code", "category_id", "brand"]]
    results["+ user/session aggregates removed"] = fit_and_score(
        row_only, y, kept[a], kept[b]
    )

    REPORTS_DIR.mkdir(exist_ok=True)
    out = {"facts": facts, "results": results}
    (REPORTS_DIR / "legacy_leakage_audit.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(facts, indent=2))
    print(pd.DataFrame(results).T.round(4).to_string())


if __name__ == "__main__":
    main()
