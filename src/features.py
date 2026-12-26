"""Point-in-time user features and labels.

``build_features`` is used by both training and inference, so the two cannot
drift apart. It discards every event at or after the cutoff before computing
anything.
"""

import numpy as np
import pandas as pd

from src.config import HORIZON_DAYS, LOOKBACK_DAYS

FEATURES = [
    "views", "carts", "purchases", "views_last_1d", "views_last_3d",
    "sessions", "active_days", "unique_products", "unique_categories",
    "views_per_session", "product_repeat_rate",
    "mean_viewed_price", "max_viewed_price", "spend",
    "carted_not_purchased", "last_session_events", "last_session_carts",
    "hours_since_last_event", "hours_since_last_cart", "hours_since_last_purchase",
    "hours_since_first_event",
]


def build_features(events, cutoff):
    """One row per user with any activity in the lookback window before cutoff."""
    cutoff = pd.Timestamp(cutoff)
    start = cutoff - pd.Timedelta(days=LOOKBACK_DAYS)
    df = events[(events["event_time"] >= start) & (events["event_time"] < cutoff)]
    df = df.sort_values(["user_id", "event_time"], kind="stable")

    kind = df["event_type"].astype(str)
    view, cart, buy = kind == "view", kind == "cart", kind == "purchase"
    hours = (cutoff - df["event_time"]).dt.total_seconds() / 3600
    user = df["user_id"]
    out = pd.DataFrame(index=pd.Index(np.sort(user.unique()), name="user_id"))

    def add(name, series, fill=0.0):
        out[name] = series.reindex(out.index).fillna(fill)

    add("views", view.groupby(user).sum())
    add("carts", cart.groupby(user).sum())
    add("purchases", buy.groupby(user).sum())
    add("views_last_1d", (view & (hours <= 24)).groupby(user).sum())
    add("views_last_3d", (view & (hours <= 72)).groupby(user).sum())
    add("sessions", df.groupby("user_id")["user_session"].nunique())
    add("active_days", df["event_time"].dt.normalize().groupby(user).nunique())
    add("unique_products", df.groupby("user_id")["product_id"].nunique())
    add("unique_categories", df.groupby("user_id")["category_id"].nunique())
    out["views_per_session"] = out["views"] / out["sessions"]
    out["product_repeat_rate"] = 1 - out["unique_products"] / user.value_counts().reindex(out.index)

    # A price of 0 is a missing price in this dataset. Users with no priced
    # view get 0; no NaNs leave this function.
    priced = df[view & (df["price"] > 0)].groupby("user_id")["price"]
    add("mean_viewed_price", priced.mean())
    add("max_viewed_price", priced.max())
    add("spend", df[buy].groupby("user_id")["price"].sum())

    pairs = df[["user_id", "product_id"]]
    carted = pd.MultiIndex.from_frame(pairs[cart]).unique()
    bought = pd.MultiIndex.from_frame(pairs[buy]).unique()
    add("carted_not_purchased", carted.difference(bought).to_frame(index=False).groupby("user_id").size())

    last_session = df["user_session"] == user.map(df.groupby("user_id")["user_session"].last())
    add("last_session_events", last_session.groupby(user).sum())
    add("last_session_carts", (last_session & cart).groupby(user).sum())

    never = LOOKBACK_DAYS * 24  # "not within the lookback window"
    by_user = hours.groupby(user)
    add("hours_since_last_event", by_user.min(), never)
    add("hours_since_first_event", by_user.max(), never)
    add("hours_since_last_cart", hours[cart].groupby(user[cart]).min(), never)
    add("hours_since_last_purchase", hours[buy].groupby(user[buy]).min(), never)
    return out[FEATURES].astype("float64")


def build_labels(events, cutoff, user_ids):
    """1 if the user purchases in [cutoff, cutoff + HORIZON_DAYS), else 0."""
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=HORIZON_DAYS)
    window = (events["event_time"] >= cutoff) & (events["event_time"] < end)
    buyers = events.loc[window & (events["event_type"] == "purchase"), "user_id"].unique()
    return pd.Series(np.isin(user_ids, buyers).astype(int), index=user_ids, name="converted")


def build_snapshot(events, cutoff):
    X = build_features(events, cutoff)
    return X, build_labels(events, cutoff, X.index)
