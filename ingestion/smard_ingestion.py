
import json
import time
import argparse
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import requests
from tqdm import tqdm


BASE_URL = "https://www.smard.de/app/chart_data"

# SMARD dataset configuration
DATASETS = {
    "solar": {
        "filter": 4068,
        "region": "DE",
        "unit": "MWh"
    },
    "wind_onshore": {
        "filter": 4067,
        "region": "DE",
        "unit": "MWh"
    },
    "wind_offshore": {
        "filter": 1225,
        "region": "DE",
        "unit": "MWh"
    },
    "load": {
        "filter": 410,
        "region": "DE",
        "unit": "MWh"
    },
    "price": {
        "filter": 4169,
        "region": "DE-LU",
        "unit": "EUR/MWh"
    }
}

RAW_DIR = Path("data/raw/smard")
PROCESSED_DIR = Path("data/processed")

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

session = requests.Session()
session.headers.update({
    "User-Agent": "renewable-bess-optimizer/1.0"
})


def fetch_json(url):
    """Fetch JSON with basic retry handling."""

    for attempt in range(3):
        try:
            response = session.get(url, timeout=30)
            response.raise_for_status()
            return response.json()

        except requests.RequestException:
            if attempt == 2:
                raise

            time.sleep(2 ** attempt)


def fetch_dataset(name, config, start_date, end_date):

    filter_id = config["filter"]
    region = config["region"]
    unit = config["unit"]

    resolution = "hour"

    print(f"\nDownloading {name}...")

    # Step 1: Get available timestamps
    index_url = (
        f"{BASE_URL}/{filter_id}/{region}/"
        f"index_{resolution}.json"
    )

    index_data = fetch_json(index_url)
    timestamps = index_data["timestamps"]

    start_ms = int(
        pd.Timestamp(start_date, tz="UTC").timestamp() * 1000
    )

    end_ms = int(
        (pd.Timestamp(end_date, tz="UTC") +
         pd.Timedelta(days=1)).timestamp() * 1000
    )

    # Step 2: Select relevant weekly chunks
    selected = [
        ts for ts in timestamps
        if start_ms - 7 * 24 * 60 * 60 * 1000 <= ts <= end_ms
    ]

    records = []
    raw_chunks = []

    # Step 3: Download weekly data
    for ts in tqdm(selected, desc=name):

        url = (
            f"{BASE_URL}/{filter_id}/{region}/"
            f"{filter_id}_{region}_{resolution}_{ts}.json"
        )

        payload = fetch_json(url)
        raw_chunks.append(payload)

        for timestamp, value in payload.get("series", []):

            if value is None:
                continue

            records.append({
                "timestamp": timestamp,
                "metric": name,
                "value": float(value),
                "unit": unit,
                "region": region,
                "filter_id": filter_id,
                "source": "SMARD"
            })

        # Avoid unnecessarily rapid requests
        time.sleep(0.2)

    # Save original downloaded JSON
    raw_file = RAW_DIR / f"{name}.json"

    with open(raw_file, "w", encoding="utf-8") as file:
        json.dump(raw_chunks, file)

    if not records:
        print(f"No records found for {name}")
        return pd.DataFrame()

    # Step 4: Transform timestamps
    df = pd.DataFrame(records)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        unit="ms",
        utc=True
    )

    df = df.drop_duplicates(
        subset=["timestamp", "metric"]
    )

    df = df[
        (df["timestamp"] >= pd.Timestamp(start_date, tz="UTC")) &
        (df["timestamp"] < pd.Timestamp(end_date, tz="UTC")
         + pd.Timedelta(days=1))
    ]

    df = df.sort_values("timestamp").reset_index(drop=True)

    print(f"{name}: {len(df)} records downloaded")

    return df


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--start",
        default="2025-01-01"
    )

    parser.add_argument(
        "--end",
        default=datetime.now(timezone.utc).strftime("%Y-%m-%d")
    )

    args = parser.parse_args()

    all_data = []

    for name, config in DATASETS.items():

        df = fetch_dataset(
            name,
            config,
            args.start,
            args.end
        )

        if not df.empty:
            all_data.append(df)

    if not all_data:
        raise RuntimeError("No data downloaded.")

    final_df = pd.concat(
        all_data,
        ignore_index=True
    )

    output_file = PROCESSED_DIR / "smard_hourly.parquet"

    final_df.to_parquet(
        output_file,
        index=False
    )

    print("\nDownload completed!")
    print("Total records:", len(final_df))
    print("Output:", output_file)

    print("\nDataset summary:")
    print(
        final_df.groupby("metric")["value"]
        .agg(["count", "min", "max", "mean"])
    )


if __name__ == "__main__":
    main()
