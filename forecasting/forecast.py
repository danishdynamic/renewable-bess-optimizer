import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "energy_features_hourly.parquet"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "forecasting"
MODELS_DIR = PROJECT_ROOT / "models"

TARGETS = ("solar_mw", "total_wind_mw", "total_renewable_mw")
GENERATION_COLUMNS = (
    "solar_mw",
    "wind_onshore_mw",
    "wind_offshore_mw",
    "total_wind_mw",
    "total_renewable_mw",
)
WEATHER_COLUMNS = (
    "temperature_c",
    "wind_speed_10m_ms",
    "cloud_cover_pct",
    "shortwave_radiation_wm2",
    "precipitation_mm",
)
LOAD_COLUMN = "load_mw"
PRICE_COLUMN = "price_eur_mwh"
GENERATION_LAGS_HOURS = (1, 2, 24, 48, 168)
OBSERVATION_LAGS_HOURS = (0, 1, 24)
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
RANDOM_SEED = 42
FOREST_PARAMETERS: dict[str, Any] = {
    "n_estimators": 200,
    "min_samples_leaf": 2,
    "max_features": 1.0,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

CALENDAR_FEATURES = (
    "target_hour",
    "target_day_of_week",
    "target_month",
    "target_is_weekend",
)


def _observation_feature_name(column: str, lag_hours: int) -> str:
    if lag_hours == 0:
        return f"{column}_at_issue"
    return f"{column}_lag_{lag_hours}h"


MODEL_FEATURES = CALENDAR_FEATURES + tuple(
    f"{column}_lag_{lag}h"
    for column in GENERATION_COLUMNS
    for lag in GENERATION_LAGS_HOURS
) + tuple(
    _observation_feature_name(column, lag)
    for column in (*WEATHER_COLUMNS, LOAD_COLUMN)
    for lag in OBSERVATION_LAGS_HOURS
)

logger = logging.getLogger(__name__)


def validate_source_data(data: pd.DataFrame) -> pd.DataFrame:
    required = (
        "time",
        *GENERATION_COLUMNS,
        *WEATHER_COLUMNS,
        LOAD_COLUMN,
        PRICE_COLUMN,
    )
    missing_columns = [column for column in required if column not in data]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    validated = data.loc[:, required].copy()
    timestamps = pd.to_datetime(validated["time"], errors="raise")
    if not isinstance(timestamps.dtype, pd.DatetimeTZDtype):
        raise ValueError("Dataset timestamps must be timezone-aware UTC.")
    if timestamps.isna().any():
        raise ValueError("Dataset contains null timestamps.")
    validated["time"] = timestamps.dt.tz_convert("UTC")

    if validated["time"].duplicated().any():
        raise ValueError("Dataset contains duplicate timestamps.")

    validated = validated.sort_values("time").reset_index(drop=True)
    if len(validated) < 2:
        raise ValueError("Dataset must contain at least two hourly rows.")
    if not validated["time"].diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Dataset must have continuous hourly UTC timestamps.")

    value_columns = (*GENERATION_COLUMNS, *WEATHER_COLUMNS, LOAD_COLUMN)
    non_numeric = [
        column
        for column in value_columns
        if not pd.api.types.is_numeric_dtype(validated[column])
    ]
    if non_numeric:
        raise ValueError(
            "Model input and target columns must be numeric: "
            + ", ".join(non_numeric)
        )

    null_columns = [
        column
        for column in value_columns
        if validated[column].isna().any()
    ]
    if null_columns:
        raise ValueError(
            "Generation, weather, and load columns must not contain nulls: "
            + ", ".join(null_columns)
        )

    non_finite_columns = [
        column
        for column in value_columns
        if not np.isfinite(validated[column].to_numpy(dtype=float)).all()
    ]
    if non_finite_columns:
        raise ValueError(
            "Generation, weather, and load columns must contain finite values: "
            + ", ".join(non_finite_columns)
        )

    if not pd.api.types.is_numeric_dtype(validated[PRICE_COLUMN]):
        raise ValueError(f"{PRICE_COLUMN} must be numeric.")

    return validated


def build_supervised_data(data: pd.DataFrame) -> pd.DataFrame:
    source = validate_source_data(data)
    supervised = pd.DataFrame({
        "origin_time": source["time"],
        "target_time": source["time"].shift(-1),
    })

    target_time = supervised["target_time"]
    supervised["target_hour"] = target_time.dt.hour
    supervised["target_day_of_week"] = target_time.dt.day_of_week
    supervised["target_month"] = target_time.dt.month
    supervised["target_is_weekend"] = (
        target_time.dt.day_of_week >= 5
    ).astype("float64")

    for column in GENERATION_COLUMNS:
        for lag in GENERATION_LAGS_HOURS:
            feature_name = f"{column}_lag_{lag}h"
            supervised[feature_name] = source[column].shift(lag - 1)

    for column in (*WEATHER_COLUMNS, LOAD_COLUMN):
        for lag in OBSERVATION_LAGS_HOURS:
            feature_name = _observation_feature_name(column, lag)
            supervised[feature_name] = source[column].shift(lag)

    for target in TARGETS:
        supervised[f"actual_{target}"] = source[target].shift(-1)
        supervised[f"{target}_persistence"] = source[target]
        supervised[f"{target}_seasonal_naive_24h"] = source[target].shift(23)

    required_for_model = [
        "origin_time",
        "target_time",
        *MODEL_FEATURES,
        *(f"actual_{target}" for target in TARGETS),
        *(f"{target}_persistence" for target in TARGETS),
        *(f"{target}_seasonal_naive_24h" for target in TARGETS),
    ]
    supervised = supervised.dropna(subset=required_for_model).reset_index(drop=True)

    if supervised.empty:
        raise ValueError(
            "Not enough consecutive observations to create lagged features."
        )
    if not (supervised["target_time"] > supervised["origin_time"]).all():
        raise ValueError("Every target timestamp must follow its origin time.")

    return supervised


def chronological_split(
    data: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    if data.empty:
        raise ValueError("Cannot split an empty supervised dataset.")
    if not data["target_time"].is_monotonic_increasing:
        raise ValueError("Supervised data must be ordered by target timestamp.")
    if data["target_time"].duplicated().any():
        raise ValueError("Supervised data contains duplicate target timestamps.")

    train_end = int(len(data) * TRAIN_FRACTION)
    validation_end = train_end + int(len(data) * VALIDATION_FRACTION)
    if train_end == 0 or validation_end == train_end or validation_end >= len(data):
        raise ValueError(
            "Dataset is too small for non-empty train, validation, and test splits."
        )

    return {
        "train": data.iloc[:train_end].reset_index(drop=True),
        "validation": data.iloc[train_end:validation_end].reset_index(drop=True),
        "test": data.iloc[validation_end:].reset_index(drop=True),
    }


def _metric_record(
    target: str,
    model_name: str,
    split_name: str,
    actual: pd.Series,
    predicted: np.ndarray | pd.Series,
) -> dict[str, Any]:
    return {
        "target": target,
        "model": model_name,
        "split": split_name,
        "n": len(actual),
        "mae_mw": float(mean_absolute_error(actual, predicted)),
        "rmse_mw": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def _plot_test_predictions(
    predictions: pd.DataFrame,
    target: str,
    output_dir: Path,
) -> None:
    test = predictions.loc[
        (predictions["target"] == target) & (predictions["split"] == "test")
    ]
    actual = test.loc[test["model"] == "persistence", ["target_time", "actual_mw"]]

    fig, axis = plt.subplots(figsize=(14, 5))
    axis.plot(
        actual["target_time"],
        actual["actual_mw"],
        label="Actual",
        color="black",
        linewidth=1.1,
    )
    for model_name, label in (
        ("persistence", "Persistence"),
        ("seasonal_naive_24h", "24-hour seasonal naive"),
        ("random_forest", "Random Forest"),
    ):
        model_predictions = test.loc[
            test["model"] == model_name
        ].sort_values("target_time")
        axis.plot(
            model_predictions["target_time"],
            model_predictions["prediction_mw"],
            label=label,
            linewidth=0.9,
            alpha=0.85,
        )

    axis.set_title(f"One-hour-ahead {target} forecasts — test period")
    axis.set_xlabel("Target time (UTC)")
    axis.set_ylabel("Generation (MW)")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_dir / f"{target}_test_forecasts.png", dpi=150)
    plt.close(fig)


def _write_report(
    metrics: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    source: pd.DataFrame,
    output_path: Path,
) -> None:
    split_summary = []
    for name, split in splits.items():
        split_summary.append(
            f"- {name.title()}: {len(split)} targets, "
            f"{split['target_time'].min()} through {split['target_time'].max()}"
        )

    metric_columns = (
        "target",
        "model",
        "split",
        "n",
        "mae_mw",
        "rmse_mw",
        "r2",
    )
    metrics_table = "\n".join([
        "| " + " | ".join(metric_columns) + " |",
        "| " + " | ".join("---" for _ in metric_columns) + " |",
        *[
            "| "
            + " | ".join(
                f"{value:.4f}" if isinstance(value, float) else str(value)
                for value in row
            )
            + " |"
            for row in metrics.loc[:, metric_columns].itertuples(
                index=False,
                name=None,
            )
        ],
    ])
    report = "\n".join([
        "# Renewable Generation Forecasting — Day 5",
        "",
        "## Protocol",
        "",
        "- Forecast horizon: one hour ahead, issued after the origin-hour "
        "observation is available.",
        "- Targets: solar_mw, total_wind_mw, and total_renewable_mw.",
        "- Splits are chronological: 70% train, 15% validation, 15% test.",
        "- Random Forests are fitted on train only; validation and test are "
        "not shuffled or used for fitting.",
        "- Target-time calendar fields are known in advance. Weather, load, "
        "and generation features use only the origin time or earlier.",
        "- Validation and test predictions are rolling one-step forecasts: "
        "observations from earlier hours may be used once they are available "
        "at a later forecast origin.",
        "- price_eur_mwh is excluded from all model inputs. Its missing values "
        "are not imputed; negative prices remain in the source dataset.",
        "- All time fields are UTC. No source Parquet or database table is "
        "modified.",
        "",
        "## Source data",
        "",
        f"- Observations: {len(source)}",
        f"- Range: {source['time'].min()} through {source['time'].max()}",
        f"- Missing electricity prices retained: "
        f"{int(source[PRICE_COLUMN].isna().sum())}",
        f"- Negative electricity prices retained: "
        f"{int((source[PRICE_COLUMN] < 0).sum())}",
        "",
        "## Chronological splits",
        "",
        *split_summary,
        "",
        "## Model configuration",
        "",
        f"- Random Forest: `{FOREST_PARAMETERS}`",
        f"- Random seed: {RANDOM_SEED}",
        "- Baselines: persistence at target lag 1 and seasonal naive at "
        "target lag 24.",
        "",
        "## Validation and test metrics",
        "",
        metrics_table,
        "",
        "## Forecast plots",
        "",
        *[
            f"![{target} test forecasts]({target}_test_forecasts.png)"
            for target in TARGETS
        ],
        "",
        "## Interpretation notes",
        "",
        "Validation metrics support model comparison; test metrics are the "
        "held-out final evaluation. R² can be negative when a model performs "
        "worse than predicting the test-set mean. No battery optimization or "
        "market-price forecasting is included.",
        "",
    ])
    output_path.write_text(report, encoding="utf-8")


def run_forecasting(
    data: pd.DataFrame | None = None,
    output_dir: Path = OUTPUT_DIR,
    models_dir: Path = MODELS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if data is None:
        source_data = pd.read_parquet(INPUT_PATH)
    else:
        source_data = data
    source = validate_source_data(source_data)
    supervised = build_supervised_data(source)
    splits = chronological_split(supervised)

    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    prediction_frames: list[pd.DataFrame] = []
    metric_records: list[dict[str, Any]] = []

    for target in TARGETS:
        estimator = RandomForestRegressor(**FOREST_PARAMETERS)
        estimator.fit(
            splits["train"].loc[:, MODEL_FEATURES],
            splits["train"][f"actual_{target}"],
        )
        joblib.dump(
            {
                "estimator": estimator,
                "feature_columns": MODEL_FEATURES,
                "target": target,
                "forecast_horizon_hours": 1,
                "random_seed": RANDOM_SEED,
                "forest_parameters": FOREST_PARAMETERS,
            },
            models_dir / f"random_forest_{target}.joblib",
        )

        for split_name in ("validation", "test"):
            partition = splits[split_name]
            actual = partition[f"actual_{target}"].reset_index(drop=True)
            model_outputs = {
                "persistence": partition[f"{target}_persistence"].to_numpy(),
                "seasonal_naive_24h": partition[
                    f"{target}_seasonal_naive_24h"
                ].to_numpy(),
                "random_forest": estimator.predict(
                    partition.loc[:, MODEL_FEATURES]
                ),
            }

            for model_name, predicted in model_outputs.items():
                metric_records.append(
                    _metric_record(
                        target,
                        model_name,
                        split_name,
                        actual,
                        predicted,
                    )
                )
                prediction_frames.append(pd.DataFrame({
                    "origin_time": partition["origin_time"].reset_index(drop=True),
                    "target_time": partition["target_time"].reset_index(drop=True),
                    "target": target,
                    "split": split_name,
                    "model": model_name,
                    "actual_mw": actual.to_numpy(),
                    "prediction_mw": np.asarray(predicted),
                }))

    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics = pd.DataFrame.from_records(metric_records)
    predictions.to_parquet(output_dir / "predictions.parquet", index=False)
    metrics.to_csv(output_dir / "metrics.csv", index=False)

    for target in TARGETS:
        _plot_test_predictions(predictions, target, output_dir)
    _write_report(
        metrics,
        splits,
        source,
        output_dir / "forecasting_report.md",
    )

    logger.info(
        "Forecasting completed: %d supervised rows, %d validation/test "
        "predictions, outputs in %s",
        len(supervised),
        len(predictions),
        output_dir,
    )
    return predictions, metrics


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    run_forecasting()


if __name__ == "__main__":
    main()
