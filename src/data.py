"""Sample complete user histories from the raw monthly event files.

The original notebooks sampled random *events*, which leaves about one event
per user and destroys session and user history. This samples *users* (by a
deterministic hash of ``user_id``) and keeps every event they generated.

    python -m src.data               # both months
    python -m src.data --month oct   # one month (the two can run in parallel)
"""

import argparse
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv
import pyarrow.parquet as pq

from src.config import INTERIM_DIR, RAW_DIR, RAW_FILES, USER_FRACTION


def in_sample(user_id, fraction=USER_FRACTION):
    """Deterministic pseudo-random user sample, identical in every month."""
    mixed = (np.asarray(user_id, dtype=np.uint64) * np.uint64(2654435761)) % np.uint64(2**32)
    return mixed < np.uint64(int(fraction * 2**32))


def extract(month):
    """Stream one raw file, writing sampled events and a small raw summary."""
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    pa.set_cpu_count(6)
    reader = pv.open_csv(
        RAW_DIR / RAW_FILES[month],
        read_options=pv.ReadOptions(block_size=8 << 20),
        convert_options=pv.ConvertOptions(
            column_types={"event_time": pa.string(), "user_id": pa.int64()}
        ),
    )
    kept, purchasers, counts, rows = [], [], {}, 0
    for batch in reader:
        rows += batch.num_rows
        for item in pc.value_counts(batch["event_type"]).to_pylist():
            counts[item["values"]] = counts.get(item["values"], 0) + item["counts"]
        users = batch["user_id"].to_numpy()
        bought = pc.equal(batch["event_type"], "purchase").to_numpy(zero_copy_only=False)
        purchasers.append(np.unique(users[bought]))
        kept.append(batch.filter(pa.array(in_sample(users))))

    df = pa.Table.from_batches(kept).to_pandas()
    df["event_time"] = pd.to_datetime(df["event_time"].str.slice(0, 19))
    df["user_session"] = pd.util.hash_array(df["user_session"].fillna("").to_numpy(object))
    for col in ["event_type", "category_code", "brand"]:
        df[col] = df[col].astype("category")
    df.to_parquet(INTERIM_DIR / f"events_{month}.parquet", index=False)

    purchasers = np.unique(np.concatenate(purchasers))
    pq.write_table(
        pa.table({"user_id": purchasers}), INTERIM_DIR / f"purchasers_{month}.parquet"
    )
    summary = {
        "raw_rows": rows,
        "raw_event_counts": counts,
        "raw_purchasing_users": int(len(purchasers)),
        "sampled_rows": int(len(df)),
        "sampled_users": int(df["user_id"].nunique()),
        "sampled_event_counts": {k: int(v) for k, v in df["event_type"].value_counts().items()},
    }
    (INTERIM_DIR / f"summary_{month}.json").write_text(json.dumps(summary, indent=2))
    print(month, json.dumps(summary, indent=2))


def load_events():
    """Sampled events for both months, exact duplicate rows removed."""
    parts = [pd.read_parquet(INTERIM_DIR / f"events_{m}.parquet") for m in RAW_FILES]
    df = pd.concat(parts, ignore_index=True).drop_duplicates()
    return df.sort_values(["user_id", "event_time"], kind="stable", ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", choices=list(RAW_FILES))
    args = parser.parse_args()
    for name in [args.month] if args.month else RAW_FILES:
        extract(name)
