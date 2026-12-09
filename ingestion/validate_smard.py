
import pandas as pd

FILE = "data/processed/smard_hourly.parquet"

df = pd.read_parquet(FILE)

print("\n========== DATA QUALITY REPORT ==========")

# 1. Dataset size
print("\nTotal records:", len(df))

# 2. Date range
print("\nDate range:")
print("Start:", df["timestamp"].min())
print("End:", df["timestamp"].max())

# 3. Records per metric
print("\nRecords per metric:")
print(df.groupby("metric").size())

# 4. Duplicate records
duplicates = df.duplicated(
    subset=["timestamp", "metric"]
).sum()

print("\nDuplicate records:", duplicates)

# 5. Missing values
print("\nMissing values:")
print(df.isnull().sum())

# 6. Statistical summary
print("\nValue statistics:")
print(
    df.groupby("metric")["value"]
    .agg(["count", "min", "max", "mean", "std"])
)

# 7. Missing hourly timestamps
expected = pd.date_range(
    start=df["timestamp"].min(),
    end=df["timestamp"].max(),
    freq="h"
)

print("\nMissing timestamps by metric:")

for metric in df["metric"].unique():

    actual = pd.DatetimeIndex(
        df.loc[df["metric"] == metric, "timestamp"]
    )

    missing = expected.difference(actual)

    print(f"{metric}: {len(missing)}")

# 8. Negative values
print("\nNegative values:")
print(
    df.groupby("metric")["value"]
    .apply(lambda x: (x < 0).sum())
)

print("\n========== REPORT COMPLETE ==========")
