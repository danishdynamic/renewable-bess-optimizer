import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg2
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
START_TIME_UTC = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
END_TIME_UTC = pd.Timestamp("2026-12-08 23:00:00", tz="UTC")
END_TIME_EXCLUSIVE_UTC = END_TIME_UTC + pd.Timedelta(hours=1)
EXPECTED_HOURLY_INDEX = pd.date_range(
    start=START_TIME_UTC,
    end=END_TIME_UTC,
    freq="h",
)

GENERATION_COLUMNS = {
    "solar": "solar_mw",
    "wind_onshore": "wind_onshore_mw",
    "wind_offshore": "wind_offshore_mw",
}

WEATHER_COLUMNS = {
    "temperature_c": "temperature_c",
    "wind_speed_10m_ms": "wind_speed_10m_ms",
    "cloud_cover_pct": "cloud_cover_pct",
    "shortwave_radiation_wm2": "shortwave_radiation_wm2",
    "precipitation_mm": "precipitation_mm",
}

OUTPUT_COLUMNS = (
    "time",
    "solar_mw",
    "wind_onshore_mw",
    "wind_offshore_mw",
    "total_wind_mw",
    "total_renewable_mw",
    "price_eur_mwh",
    "load_mw",
    "temperature_c",
    "wind_speed_10m_ms",
    "cloud_cover_pct",
    "shortwave_radiation_wm2",
    "precipitation_mm",
)

logger = logging.getLogger(__name__)


def get_database_config() -> dict[str, Any]:
    load_dotenv(PROJECT_ROOT / ".env")

    required = ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise RuntimeError(
            "Missing required database settings in .env: "
            + ", ".join(missing)
        )

    try:
        port = int(os.environ["DB_PORT"])
    except ValueError as exc:
        raise RuntimeError("DB_PORT in .env must be an integer.") from exc

    return {
        "host": os.environ["DB_HOST"],
        "port": port,
        "dbname": os.environ["DB_NAME"],
        "user": os.environ["DB_USER"],
        "password": os.environ["DB_PASSWORD"],
        "connect_timeout": 10,
    }


def _read_frame(
    cursor: psycopg2.extensions.cursor,
    query: str,
    params: tuple[Any, ...],
) -> pd.DataFrame:
    cursor.execute(query, params)
    columns = [column[0] for column in cursor.description]
    return pd.DataFrame.from_records(cursor.fetchall(), columns=columns)


def read_source_data(
    database_config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    start = START_TIME_UTC.to_pydatetime()
    end = END_TIME_EXCLUSIVE_UTC.to_pydatetime()
    connection = psycopg2.connect(**database_config)

    try:
        connection.set_session(readonly=True)
        with connection.cursor() as cursor:
            generation = _read_frame(
                cursor,
                """
                SELECT time, source, generation_mw
                FROM energy_generation
                WHERE region = %s AND time >= %s AND time < %s
                ORDER BY time, source
                """,
                ("DE", start, end),
            )
            market = _read_frame(
                cursor,
                """
                SELECT time, bidding_zone, price_eur_mwh, load_mw
                FROM energy_market
                WHERE bidding_zone IN (%s, %s)
                  AND time >= %s AND time < %s
                ORDER BY time, bidding_zone
                """,
                ("DE", "DE-LU", start, end),
            )
            weather = _read_frame(
                cursor,
                """
                SELECT time, location, temperature_c, wind_speed_10m_ms,
                       cloud_cover_pct, shortwave_radiation_wm2,
                       precipitation_mm
                FROM weather_observations
                WHERE location = %s AND time >= %s AND time < %s
                ORDER BY time
                """,
                ("Berlin", start, end),
            )
    except psycopg2.Error:
        logger.exception("Could not read historical source data.")
        raise
    finally:
        connection.close()

    return generation, market, weather


def _normalize_times(
    frame: pd.DataFrame,
    label: str,
    expected_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    if "time" not in frame.columns:
        raise ValueError(f"{label} data is missing the time column.")

    normalized = frame.copy()
    normalized["time"] = pd.to_datetime(
        normalized["time"],
        utc=True,
        errors="raise",
    )

    if normalized["time"].isna().any():
        raise ValueError(f"{label} data contains null timestamps.")
    if not normalized["time"].isin(expected_index).all():
        raise ValueError(
            f"{label} data contains timestamps outside the expected "
            "hourly UTC range."
        )

    return normalized


def _ensure_unique(
    frame: pd.DataFrame,
    keys: list[str],
    label: str,
) -> None:
    if frame.duplicated(subset=keys).any():
        raise ValueError(
            f"Duplicate {label} records found for key: {', '.join(keys)}."
        )


def build_feature_dataset(
    generation: pd.DataFrame,
    market: pd.DataFrame,
    weather: pd.DataFrame,
    expected_index: pd.DatetimeIndex = EXPECTED_HOURLY_INDEX,
) -> tuple[pd.DataFrame, dict[str, pd.DatetimeIndex]]:
    if expected_index.tz is None or not expected_index.is_unique:
        raise ValueError("The expected hourly index must be unique and UTC-aware.")

    generation = _normalize_times(generation, "Generation", expected_index)
    market = _normalize_times(market, "Market", expected_index)
    weather = _normalize_times(weather, "Weather", expected_index)

    required_columns = {
        "generation": (generation, ("source", "generation_mw")),
        "market": (market, ("bidding_zone", "price_eur_mwh", "load_mw")),
        "weather": (
            weather,
            ("location",) + tuple(WEATHER_COLUMNS.keys()),
        ),
    }
    for label, (frame, columns) in required_columns.items():
        missing = [column for column in columns if column not in frame.columns]
        if missing:
            raise ValueError(
                f"{label.capitalize()} data is missing columns: "
                + ", ".join(missing)
            )

    _ensure_unique(generation, ["time", "source"], "generation")
    _ensure_unique(market, ["time", "bidding_zone"], "market")
    _ensure_unique(weather, ["time", "location"], "weather")

    unexpected_sources = set(generation["source"].dropna()) - set(
        GENERATION_COLUMNS
    )
    if unexpected_sources:
        raise ValueError(
            "Unexpected generation sources: "
            + ", ".join(sorted(unexpected_sources))
        )

    unexpected_zones = set(market["bidding_zone"].dropna()) - {"DE", "DE-LU"}
    if unexpected_zones:
        raise ValueError(
            "Unexpected market bidding zones: "
            + ", ".join(sorted(unexpected_zones))
        )

    unexpected_locations = set(weather["location"].dropna()) - {"Berlin"}
    if unexpected_locations:
        raise ValueError(
            "Unexpected weather locations: "
            + ", ".join(sorted(unexpected_locations))
        )

    features = pd.DataFrame(index=expected_index)
    features.index.name = "time"
    coverage_gaps: dict[str, pd.DatetimeIndex] = {}

    def add_series(
        frame: pd.DataFrame,
        selector: pd.Series,
        value_column: str,
        output_column: str,
        label: str,
    ) -> None:
        selected = frame.loc[selector, ["time", value_column]]
        indexed = selected.set_index("time")[value_column]
        features[output_column] = indexed.reindex(expected_index)
        coverage_gaps[label] = expected_index.difference(indexed.index)

    for source, output_column in GENERATION_COLUMNS.items():
        add_series(
            generation,
            generation["source"] == source,
            "generation_mw",
            output_column,
            source,
        )

    add_series(
        market,
        market["bidding_zone"] == "DE-LU",
        "price_eur_mwh",
        "price_eur_mwh",
        "electricity_price",
    )
    add_series(
        market,
        market["bidding_zone"] == "DE",
        "load_mw",
        "load_mw",
        "electricity_load",
    )

    berlin_weather = weather["location"] == "Berlin"
    for source_column, output_column in WEATHER_COLUMNS.items():
        add_series(
            weather,
            berlin_weather,
            source_column,
            output_column,
            "Berlin weather",
        )

    features["total_wind_mw"] = features[
        ["wind_onshore_mw", "wind_offshore_mw"]
    ].sum(axis=1, min_count=2)
    features["total_renewable_mw"] = features[
        ["solar_mw", "wind_onshore_mw", "wind_offshore_mw"]
    ].sum(axis=1, min_count=3)

    output = features.reset_index().loc[:, OUTPUT_COLUMNS]
    return output, coverage_gaps


def get_missing_value_counts(features: pd.DataFrame) -> dict[str, int]:
    return {
        column: int(count)
        for column, count in features.isna().sum().items()
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    generation, market, weather = read_source_data(get_database_config())
    logger.info(
        "Loaded %s generation, %s market, and %s Berlin weather records.",
        len(generation),
        len(market),
        len(weather),
    )

    features, coverage_gaps = build_feature_dataset(
        generation,
        market,
        weather,
    )

    for source, missing_times in coverage_gaps.items():
        if len(missing_times):
            logger.warning(
                "%s is missing %s expected timestamps; first=%s last=%s UTC.",
                source,
                len(missing_times),
                missing_times[0],
                missing_times[-1],
            )
        else:
            logger.info("%s has complete hourly coverage.", source)

    for column, count in get_missing_value_counts(features).items():
        logger.info("Missing values for %s: %s", column, count)

    output_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "energy_features_hourly.parquet"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(output_path, index=False)
    logger.info(
        "Saved %s UTC hourly feature rows to %s.",
        len(features),
        output_path,
    )


if __name__ == "__main__":
    main()
