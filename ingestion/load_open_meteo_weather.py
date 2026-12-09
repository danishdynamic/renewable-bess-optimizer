import logging
import math
import os
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg2
import requests
from dotenv import load_dotenv
from psycopg2.extras import execute_values


PROJECT_ROOT = Path(__file__).resolve().parents[1]
API_URL = "https://archive-api.open-meteo.com/v1/archive"
START_DATE = date(2025, 1, 1)
END_DATE = date(2026, 12, 8)
LOCATION = "Berlin"
LATITUDE = 52.52
LONGITUDE = 13.405
DATA_SOURCE = "Open-Meteo Historical Weather API"
BATCH_SIZE = 1000
MAX_ATTEMPTS = 3

HOURLY_VARIABLES = (
    "temperature_2m",
    "wind_speed_10m",
    "cloud_cover",
    "shortwave_radiation",
    "precipitation",
)

EXPECTED_UNITS = {
    "temperature_2m": "°C",
    "wind_speed_10m": "m/s",
    "cloud_cover": "%",
    "shortwave_radiation": "W/m²",
    "precipitation": "mm",
}

DB_COLUMNS = (
    "time",
    "location",
    "latitude",
    "longitude",
    "temperature_c",
    "wind_speed_10m_ms",
    "cloud_cover_pct",
    "shortwave_radiation_wm2",
    "precipitation_mm",
    "data_source",
)

EXPECTED_TIMESTAMPS = pd.date_range(
    start=f"{START_DATE.isoformat()} 00:00",
    end=f"{END_DATE.isoformat()} 23:00",
    freq="h",
    tz="UTC",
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


def fetch_weather_response(raw_path: Path) -> dict[str, Any]:
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE.isoformat(),
        "end_date": END_DATE.isoformat(),
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": "UTC",
        "wind_speed_unit": "ms",
    }

    response = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.get(API_URL, params=params, timeout=(10, 90))
        except requests.RequestException as exc:
            if attempt == MAX_ATTEMPTS:
                raise RuntimeError(
                    "Open-Meteo request failed after "
                    f"{MAX_ATTEMPTS} attempts ({type(exc).__name__})."
                ) from exc
            logger.warning(
                "Open-Meteo request failed on attempt %d/%d (%s); retrying.",
                attempt,
                MAX_ATTEMPTS,
                type(exc).__name__,
            )
            time.sleep(2 ** (attempt - 1))
            continue

        if response.status_code == 429 or response.status_code >= 500:
            if attempt == MAX_ATTEMPTS:
                raise RuntimeError(
                    "Open-Meteo returned HTTP "
                    f"{response.status_code} after {MAX_ATTEMPTS} attempts."
                )
            logger.warning(
                "Open-Meteo returned HTTP %d on attempt %d/%d; retrying.",
                response.status_code,
                attempt,
                MAX_ATTEMPTS,
            )
            time.sleep(2 ** (attempt - 1))
            continue

        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            raise RuntimeError(
                f"Open-Meteo returned HTTP {response.status_code}."
            ) from exc
        break

    if response is None:
        raise RuntimeError("Open-Meteo did not return a response.")

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(response.content)
    logger.info("Saved raw API response to %s", raw_path)

    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError("Open-Meteo returned invalid JSON.") from exc

    if not isinstance(payload, dict):
        raise ValueError("Open-Meteo response must be a JSON object.")
    if payload.get("error"):
        raise RuntimeError(
            "Open-Meteo API error: "
            + str(payload.get("reason", "unspecified API error"))
        )

    return payload


def normalize_response(payload: dict[str, Any]) -> pd.DataFrame:
    if payload.get("utc_offset_seconds") != 0:
        raise ValueError("Open-Meteo response is not in UTC.")

    units = payload.get("hourly_units")
    if not isinstance(units, dict):
        raise ValueError("Open-Meteo response is missing hourly_units.")
    for variable, expected_unit in EXPECTED_UNITS.items():
        if units.get(variable) != expected_unit:
            raise ValueError(
                f"Unexpected unit for {variable}: {units.get(variable)!r}; "
                f"expected {expected_unit!r}."
            )

    hourly = payload.get("hourly")
    if not isinstance(hourly, dict):
        raise ValueError("Open-Meteo response is missing hourly data.")

    missing = [
        variable
        for variable in ("time",) + HOURLY_VARIABLES
        if variable not in hourly
    ]
    if missing:
        raise ValueError(
            "Open-Meteo response is missing hourly fields: "
            + ", ".join(missing)
        )

    raw_times = hourly["time"]
    if not isinstance(raw_times, list):
        raise ValueError("Open-Meteo hourly time values must be a list.")
    if len(raw_times) != len(EXPECTED_TIMESTAMPS):
        raise ValueError(
            "Unexpected hourly coverage: received "
            f"{len(raw_times)} hours; expected {len(EXPECTED_TIMESTAMPS)}."
        )

    timestamps = pd.DatetimeIndex(pd.to_datetime(raw_times, utc=True))
    if not timestamps.equals(EXPECTED_TIMESTAMPS):
        raise ValueError(
            "Hourly timestamps are duplicated, out of order, or do not cover "
            f"{START_DATE} through {END_DATE} in UTC."
        )

    columns: dict[str, Any] = {"time": timestamps}
    field_mapping = {
        "temperature_2m": "temperature_c",
        "wind_speed_10m": "wind_speed_10m_ms",
        "cloud_cover": "cloud_cover_pct",
        "shortwave_radiation": "shortwave_radiation_wm2",
        "precipitation": "precipitation_mm",
    }

    for api_field, db_field in field_mapping.items():
        values = hourly[api_field]
        if not isinstance(values, list) or len(values) != len(timestamps):
            raise ValueError(
                f"Hourly values for {api_field} must match the timestamp count."
            )
        try:
            series = pd.to_numeric(pd.Series(values), errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Hourly values for {api_field} must be numeric or null."
            ) from exc

        for value in series.dropna():
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise ValueError(f"Non-finite value found for {api_field}.")
            if api_field != "temperature_2m" and numeric_value < 0:
                raise ValueError(f"Negative value found for {api_field}.")
            if api_field == "cloud_cover" and numeric_value > 100:
                raise ValueError("Cloud cover must be between 0 and 100 percent.")

        columns[db_field] = series

    frame = pd.DataFrame(columns)
    frame.insert(1, "location", LOCATION)
    frame.insert(2, "latitude", LATITUDE)
    frame.insert(3, "longitude", LONGITUDE)
    frame["data_source"] = DATA_SOURCE
    return frame.loc[:, DB_COLUMNS]


def upsert_weather_data(
    frame: pd.DataFrame,
    database_config: dict[str, Any],
) -> None:
    connection = psycopg2.connect(**database_config)
    sql = """
        INSERT INTO weather_observations
            (time, location, latitude, longitude, temperature_c,
             wind_speed_10m_ms, cloud_cover_pct, shortwave_radiation_wm2,
             precipitation_mm, data_source)
        VALUES %s
        ON CONFLICT (time, location)
        DO UPDATE SET
            latitude = EXCLUDED.latitude,
            longitude = EXCLUDED.longitude,
            temperature_c = COALESCE(
                EXCLUDED.temperature_c,
                weather_observations.temperature_c
            ),
            wind_speed_10m_ms = COALESCE(
                EXCLUDED.wind_speed_10m_ms,
                weather_observations.wind_speed_10m_ms
            ),
            cloud_cover_pct = COALESCE(
                EXCLUDED.cloud_cover_pct,
                weather_observations.cloud_cover_pct
            ),
            shortwave_radiation_wm2 = COALESCE(
                EXCLUDED.shortwave_radiation_wm2,
                weather_observations.shortwave_radiation_wm2
            ),
            precipitation_mm = COALESCE(
                EXCLUDED.precipitation_mm,
                weather_observations.precipitation_mm
            ),
            data_source = EXCLUDED.data_source;
    """

    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT EXISTS (
                        SELECT 1
                        FROM timescaledb_information.hypertables
                        WHERE hypertable_schema = 'public'
                          AND hypertable_name = 'weather_observations'
                    )
                    """
                )
                if not cursor.fetchone()[0]:
                    raise RuntimeError(
                        "Expected public.weather_observations to be an "
                        "existing TimescaleDB hypertable; no table was created."
                    )

                rows = [
                    tuple(
                        None if pd.isna(value) else value
                        for value in row
                    )
                    for row in frame.itertuples(index=False, name=None)
                ]
                execute_values(
                    cursor,
                    sql,
                    rows,
                    page_size=BATCH_SIZE,
                )
    except psycopg2.Error:
        logger.exception("Database upsert failed.")
        raise
    finally:
        connection.close()

    logger.info("Upserted %s hourly Berlin weather records.", len(frame))


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    db_config = get_database_config()

    raw_timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "weather"
        / (
            f"open_meteo_berlin_{START_DATE}_{END_DATE}_"
            f"{raw_timestamp}.json"
        )
    )
    processed_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / f"weather_hourly_berlin_{START_DATE}_{END_DATE}.parquet"
    )

    logger.info(
        "Requesting hourly Berlin weather from %s through %s (UTC).",
        START_DATE,
        END_DATE,
    )
    payload = fetch_weather_response(raw_path)
    frame = normalize_response(payload)

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(processed_path, index=False)
    logger.info(
        "Saved %s validated hourly records to %s.",
        len(frame),
        processed_path,
    )

    upsert_weather_data(frame, db_config)
    logger.info("Historical weather ingestion completed successfully.")


if __name__ == "__main__":
    main()
