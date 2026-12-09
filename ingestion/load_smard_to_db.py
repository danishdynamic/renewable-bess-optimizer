import os
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv

load_dotenv()

FILE = "data/processed/smard_hourly.parquet"
BATCH_SIZE = 2000

# Database connection
DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": os.getenv("DB_PORT", "5432"),
    "dbname": os.getenv("DB_NAME", "energy_db"),
    "user": os.getenv("DB_USER", "energy_user"),
    "password": os.getenv("DB_PASSWORD", "dev_password_change_me"),
}

# Read processed SMARD data
df = pd.read_parquet(FILE)

# Keep only the expected metrics
valid_metrics = {
    "solar",
    "wind_onshore",
    "wind_offshore",
    "load",
    "price",
}

unexpected = set(df["metric"].unique()) - valid_metrics
if unexpected:
    raise ValueError(f"Unexpected metrics found: {unexpected}")

if df.duplicated(subset=["timestamp", "metric"]).any():
    raise ValueError("Duplicate timestamp/metric records found.")

if df[["timestamp", "metric", "value"]].isnull().any().any():
    raise ValueError("Null timestamp, metric, or value found.")

# Hourly MWh per one-hour interval = average MW.
generation_df = df[df["metric"].isin(
    ["solar", "wind_onshore", "wind_offshore"]
)]

generation_rows = [
    (
        row.timestamp.to_pydatetime(),
        "DE",
        row.metric,
        float(row.value),
        "SMARD",
    )
    for row in generation_df.itertuples(index=False)
]

# Keep load and price in their respective bidding zones.
load_df = df[df["metric"] == "load"]
price_df = df[df["metric"] == "price"]

market_rows = []

for row in load_df.itertuples(index=False):
    market_rows.append((
        row.timestamp.to_pydatetime(),
        "DE",
        None,
        float(row.value),
        "SMARD",
    ))

for row in price_df.itertuples(index=False):
    market_rows.append((
        row.timestamp.to_pydatetime(),
        "DE-LU",
        float(row.value),
        None,
        "SMARD",
    ))

generation_sql = """
    INSERT INTO energy_generation
        (time, region, source, generation_mw, data_source)
    VALUES %s
    ON CONFLICT (time, region, source)
    DO UPDATE SET
        generation_mw = EXCLUDED.generation_mw,
        data_source = EXCLUDED.data_source;
"""

market_sql = """
    INSERT INTO energy_market
        (time, bidding_zone, price_eur_mwh, load_mw, data_source)
    VALUES %s
    ON CONFLICT (time, bidding_zone)
    DO UPDATE SET
        price_eur_mwh = COALESCE(
            EXCLUDED.price_eur_mwh,
            energy_market.price_eur_mwh
        ),
        load_mw = COALESCE(
            EXCLUDED.load_mw,
            energy_market.load_mw
        ),
        data_source = EXCLUDED.data_source;
"""


def insert_in_batches(cursor, sql, rows, label):
    total = 0

    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]

        execute_values(
            cursor,
            sql,
            batch,
            page_size=BATCH_SIZE,
        )

        total += len(batch)

    print(f"{label}: processed {total:,} rows")


def main():
    print(f"Loaded {len(df):,} records from Parquet.")
    print(f"Generation rows: {len(generation_rows):,}")
    print(f"Market rows: {len(market_rows):,}")

    connection = psycopg2.connect(**DB_CONFIG)

    try:
        with connection:
            with connection.cursor() as cursor:
                insert_in_batches(
                    cursor,
                    generation_sql,
                    generation_rows,
                    "Generation",
                )

                insert_in_batches(
                    cursor,
                    market_sql,
                    market_rows,
                    "Market",
                )

        print("\nSMARD data successfully loaded into TimescaleDB.")

    finally:
        connection.close()


if __name__ == "__main__":
    main()