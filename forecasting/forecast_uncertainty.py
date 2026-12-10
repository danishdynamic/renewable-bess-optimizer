import logging
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from forecasting.forecast import (
    FOREST_PARAMETERS,
    INPUT_PATH,
    MODEL_FEATURES,
    RANDOM_SEED,
    TARGETS,
    build_supervised_data,
    chronological_split,
    validate_source_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "forecasting_uncertainty"
MODELS_DIR = PROJECT_ROOT / "models" / "uncertainty" / "hourly"
QUANTILES = (0.10, 0.50, 0.90)
QUANTILE_NAMES = {0.10: "p10", 0.50: "p50", 0.90: "p90"}
HGB_PARAMETERS: dict[str, Any] = {
    "loss": "quantile",
    "learning_rate": 0.05,
    "max_iter": 200,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 20,
    "l2_regularization": 0.0,
    "early_stopping": False,
    "random_state": RANDOM_SEED,
}

logger = logging.getLogger(__name__)


def pinball_loss(actual: np.ndarray | pd.Series, predicted: np.ndarray | pd.Series, quantile: float) -> float:
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    residual = actual_array - predicted_array
    return float(np.mean(np.maximum(quantile * residual, (quantile - 1.0) * residual)))


def interval_metrics(
    actual: np.ndarray | pd.Series,
    lower: np.ndarray | pd.Series,
    upper: np.ndarray | pd.Series,
) -> dict[str, float | int]:
    actual_array = np.asarray(actual, dtype=float)
    lower_array = np.asarray(lower, dtype=float)
    upper_array = np.asarray(upper, dtype=float)
    if not (len(actual_array) == len(lower_array) == len(upper_array)):
        raise ValueError("Actual and interval arrays must have equal lengths.")
    widths = upper_array - lower_array
    covered = (actual_array >= lower_array) & (actual_array <= upper_array)
    coverage = float(np.mean(covered))
    return {
        "n": len(actual_array),
        "coverage": coverage,
        "coverage_gap": coverage - 0.80,
        "mean_width_mw": float(np.mean(widths)),
        "median_width_mw": float(np.median(widths)),
    }


def correct_quantile_crossing(p10: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> tuple[np.ndarray, ...]:
    stacked = np.column_stack((p10, p50, p90))
    sorted_quantiles = np.sort(stacked, axis=1)
    return tuple(sorted_quantiles[:, position] for position in range(3))


def clip_generation_quantiles(p10: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> tuple[np.ndarray, ...]:
    return tuple(np.maximum(0.0, quantile) for quantile in (p10, p50, p90))


def quantile_crossing_rate(p10: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> float:
    crossed = (p10 > p50) | (p50 > p90) | (p10 > p90)
    return float(np.mean(crossed))


def _existing_point_forecast(target: str) -> np.ndarray | None:
    artifact_path = PROJECT_ROOT / "models" / f"random_forest_{target}.joblib"
    if not artifact_path.is_file():
        return None
    artifact = joblib.load(artifact_path)
    return np.asarray(artifact["estimator"])


def _plot_uncertainty(
    predictions: pd.DataFrame,
    target: str,
    output_dir: Path,
) -> None:
    test = predictions.loc[
        (predictions["target"] == target) & (predictions["split"] == "test")
    ].sort_values("target_time")
    point = test.loc[test["model"] == "hist_gradient_boosting_p50"]
    rf = test.loc[test["model"] == "day5_random_forest"]

    fig, axis = plt.subplots(figsize=(14, 5))
    axis.plot(
        point["target_time"],
        point["actual_mw"],
        label="Actual",
        color="black",
        linewidth=1.1,
    )
    axis.plot(
        point["target_time"],
        point["p50_final_mw"],
        label="HGB P50",
        color="tab:blue",
        linewidth=0.9,
    )
    if not rf.empty:
        axis.plot(
            rf["target_time"],
            rf["point_prediction_mw"],
            label="Day 5 Random Forest",
            color="tab:green",
            linewidth=0.8,
            alpha=0.85,
        )
    axis.fill_between(
        point["target_time"],
        point["p10_final_mw"],
        point["p90_final_mw"],
        color="tab:blue",
        alpha=0.25,
        label="Final P10-P90 band",
    )
    axis.set_title(f"One-hour-ahead {target} uncertainty — held-out test period")
    axis.set_xlabel("Target time (UTC)")
    axis.set_ylabel("Generation (MW)")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_dir / f"{target}_test_uncertainty.png", dpi=150)
    plt.close(fig)


def _metric_records(
    target: str,
    split_name: str,
    actual: np.ndarray,
    raw_p10: np.ndarray,
    raw_p50: np.ndarray,
    raw_p90: np.ndarray,
    corrected_p10: np.ndarray,
    corrected_p50: np.ndarray,
    corrected_p90: np.ndarray,
    final_p10: np.ndarray,
    final_p50: np.ndarray,
    final_p90: np.ndarray,
    random_forest_prediction: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    stages = (
        ("raw", raw_p10, raw_p50, raw_p90),
        ("crossing_sorted", corrected_p10, corrected_p50, corrected_p90),
        ("final_nonnegative", final_p10, final_p50, final_p90),
    )
    for stage_name, p10, p50, p90 in stages:
        for quantile, quantile_name, predicted in (
            (0.10, "p10", p10),
            (0.50, "p50", p50),
            (0.90, "p90", p90),
        ):
            record: dict[str, Any] = {
                "target": target,
                "split": split_name,
                "stage": stage_name,
                "quantile": quantile_name,
                "n": len(actual),
                "pinball_loss": pinball_loss(actual, predicted, quantile),
            }
            if quantile_name == "p50":
                record["mae_mw"] = float(mean_absolute_error(actual, predicted))
                record["rmse_mw"] = float(np.sqrt(mean_squared_error(actual, predicted)))
            records.append(record)
        interval = interval_metrics(actual, p10, p90)
        records.append({
            "target": target,
            "split": split_name,
            "stage": stage_name,
            "quantile": "p10_p90_interval",
            "n": interval["n"],
            "coverage": interval["coverage"],
            "coverage_gap": interval["coverage_gap"],
            "mean_width_mw": interval["mean_width_mw"],
            "median_width_mw": interval["median_width_mw"],
        })

    crossing_count = int(
        np.sum(
            (raw_p10 > raw_p50)
            | (raw_p50 > raw_p90)
            | (raw_p10 > raw_p90)
        )
    )
    clip_count = int(
        np.sum((corrected_p10 < 0.0) | (corrected_p50 < 0.0) | (corrected_p90 < 0.0))
    )
    summary = {
        "target": target,
        "split": split_name,
        "n": len(actual),
        "crossing_count": crossing_count,
        "crossing_rate": quantile_crossing_rate(raw_p10, raw_p50, raw_p90),
        "clipped_value_count": clip_count,
        "clipped_p10_count": int(np.sum(corrected_p10 < 0.0)),
        "clipped_p50_count": int(np.sum(corrected_p50 < 0.0)),
        "clipped_p90_count": int(np.sum(corrected_p90 < 0.0)),
        "max_clipping_adjustment_mw": float(
            np.max(np.maximum(0.0, -np.column_stack((corrected_p10, corrected_p50, corrected_p90))))
        ),
        "day5_rf_mae_mw": float(mean_absolute_error(actual, random_forest_prediction)),
        "day5_rf_rmse_mw": float(np.sqrt(mean_squared_error(actual, random_forest_prediction))),
        "p50_mae_mw": float(mean_absolute_error(actual, final_p50)),
        "p50_rmse_mw": float(np.sqrt(mean_squared_error(actual, final_p50))),
    }
    return records, summary


def _write_report(
    metrics: pd.DataFrame,
    summaries: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    output_path: Path,
) -> None:
    lines = [
        "# Renewable Generation Quantile Forecasting - Day 6",
        "",
        "## Scope",
        "",
        "- Hourly, one-hour-ahead quantile forecasts for solar_mw, total_wind_mw, and total_renewable_mw.",
        "- These models are separate from future 15-minute production forecasting models.",
        "- Existing Day 5 artifacts and reports are not modified.",
        "",
        "## Model and validation",
        "",
        f"- Estimator: HistGradientBoostingRegressor; version and quantile support verified with scikit-learn.",
        f"- Parameters: `{HGB_PARAMETERS}`.",
        "- Quantiles: P10=0.10, P50=0.50, P90=0.90.",
        "- Train partition only: all nine target/quantile estimators are fitted on training rows.",
        "- Validation partition: model evaluation and no fitting.",
        "- Held-out test partition: final evaluation only.",
        "- The 15-minute production forecasting design is intentionally out of scope.",
        "",
        "## Chronological splits",
        "",
    ]
    for name, partition in splits.items():
        lines.append(
            f"- {name.title()}: {len(partition)} targets, "
            f"{partition['target_time'].min()} through {partition['target_time'].max()}."
        )

    lines.extend(["", "## Quantile and interval metrics", ""])
    columns = [
        "target",
        "split",
        "stage",
        "quantile",
        "n",
        "pinball_loss",
        "mae_mw",
        "rmse_mw",
        "coverage",
        "coverage_gap",
        "mean_width_mw",
        "median_width_mw",
    ]
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join("---" for _ in columns) + " |")
    for row in metrics.loc[:, columns].itertuples(index=False, name=None):
        values = [
            f"{value:.6f}" if isinstance(value, float) else str(value)
            for value in row
        ]
        lines.append("| " + " | ".join(values) + " |")

    lines.extend(["", "## Crossing and clipping summary", ""])
    summary_columns = list(summaries.columns)
    lines.append("| " + " | ".join(summary_columns) + " |")
    lines.append("| " + " | ".join("---" for _ in summary_columns) + " |")
    for row in summaries.loc[:, summary_columns].itertuples(index=False, name=None):
        values = [
            f"{value:.6f}" if isinstance(value, float) else str(value)
            for value in row
        ]
        lines.append("| " + " | ".join(values) + " |")

    lines.extend([
        "",
        "## Processing assumptions",
        "",
        "- Raw predictions are reported before crossing correction.",
        "- Quantile crossing is corrected by sorting P10, P50, and P90 at each timestamp.",
        "- Crossing-corrected predictions are then clipped to nonnegative MW values.",
        "- Final metrics correspond to sorted, nonnegative forecasts.",
        "- Pinball loss uses q=0.10, q=0.50, and q=0.90.",
        "- P10-P90 interval coverage is an empirical fraction over the same timestamps as width.",
        "",
        "## Limitations",
        "",
        "- Independent quantile estimators can cross and may be miscalibrated despite pinball-loss training.",
        "- Sorting and clipping are post-processing corrections and do not alter training.",
        "- The test period is a held-out chronological block and may not represent all seasons.",
        "- The 80% nominal interval can differ materially from empirical coverage.",
        "- Weather and load features come from the completed hourly feature dataset; this is not a live weather-forecast availability study.",
        "- No battery optimization, 15-minute forecasting, ONNX export, or live inference is included.",
        "",
    ])
    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_uncertainty_forecasting(
    data: pd.DataFrame | None = None,
    output_dir: Path = OUTPUT_DIR,
    models_dir: Path = MODELS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    source_data = pd.read_parquet(INPUT_PATH) if data is None else data
    source = validate_source_data(source_data)
    supervised = build_supervised_data(source)
    splits = chronological_split(supervised)

    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    prediction_frames: list[pd.DataFrame] = []
    metric_records: list[dict[str, Any]] = []
    summary_records: list[dict[str, Any]] = []

    for target in TARGETS:
        estimators: dict[float, HistGradientBoostingRegressor] = {}
        for quantile in QUANTILES:
            estimator = HistGradientBoostingRegressor(
                **HGB_PARAMETERS,
                quantile=quantile,
            )
            estimator.fit(
                splits["train"].loc[:, MODEL_FEATURES],
                splits["train"][f"actual_{target}"],
            )
            estimators[quantile] = estimator

        artifact_path = models_dir / f"hgb_quantile_hourly_{target}.joblib"
        joblib.dump(
            {
                "estimators": estimators,
                "feature_columns": MODEL_FEATURES,
                "target": target,
                "forecast_horizon_hours": 1,
                "forecast_resolution_minutes": 60,
                "model_family": "HistGradientBoostingRegressor",
                "production_15_minute_model": False,
                "quantiles": QUANTILES,
                "random_seed": RANDOM_SEED,
                "hgb_parameters": HGB_PARAMETERS,
            },
            artifact_path,
        )

        for split_name in ("validation", "test"):
            partition = splits[split_name]
            actual = partition[f"actual_{target}"].to_numpy(dtype=float)

            raw = {
                quantile: estimators[quantile].predict(partition.loc[:, MODEL_FEATURES])
                for quantile in QUANTILES
            }
            raw_p10 = np.asarray(raw[0.10], dtype=float)
            raw_p50 = np.asarray(raw[0.50], dtype=float)
            raw_p90 = np.asarray(raw[0.90], dtype=float)
            corrected_p10, corrected_p50, corrected_p90 = correct_quantile_crossing(
                raw_p10,
                raw_p50,
                raw_p90,
            )
            final_p10, final_p50, final_p90 = clip_generation_quantiles(
                corrected_p10,
                corrected_p50,
                corrected_p90,
            )

            day5_path = PROJECT_ROOT / "models" / f"random_forest_{target}.joblib"
            random_forest_prediction = joblib.load(day5_path)["estimator"].predict(
                partition.loc[:, MODEL_FEATURES]
            )

            records, summary = _metric_records(
                target,
                split_name,
                actual,
                raw_p10,
                raw_p50,
                raw_p90,
                corrected_p10,
                corrected_p50,
                corrected_p90,
                final_p10,
                final_p50,
                final_p90,
                np.asarray(random_forest_prediction),
            )
            metric_records.extend(records)
            summary_records.append(summary)

            quantile_frame = pd.DataFrame({
                "origin_time": partition["origin_time"].to_numpy(),
                "target_time": partition["target_time"].to_numpy(),
                "target": target,
                "split": split_name,
                "model": "hist_gradient_boosting_quantiles",
                "actual_mw": actual,
                "p10_raw_mw": raw_p10,
                "p50_raw_mw": raw_p50,
                "p90_raw_mw": raw_p90,
                "p10_crossing_sorted_mw": corrected_p10,
                "p50_crossing_sorted_mw": corrected_p50,
                "p90_crossing_sorted_mw": corrected_p90,
                "p10_final_mw": final_p10,
                "p50_final_mw": final_p50,
                "p90_final_mw": final_p90,
                "point_prediction_mw": np.asarray(random_forest_prediction),
            })
            quantile_frame["model"] = np.select(
                [quantile_frame["split"] == "validation", quantile_frame["split"] == "test"],
                ["hist_gradient_boosting_p50", "hist_gradient_boosting_p50"],
                default="hist_gradient_boosting_p50",
            )
            prediction_frames.append(quantile_frame)

            rf_frame = quantile_frame.loc[:, [
                "origin_time",
                "target_time",
                "target",
                "split",
                "actual_mw",
            ]].copy()
            rf_frame["model"] = "day5_random_forest"
            rf_frame["point_prediction_mw"] = np.asarray(random_forest_prediction)
            prediction_frames.append(rf_frame)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics = pd.DataFrame.from_records(metric_records)
    summaries = pd.DataFrame.from_records(summary_records)
    predictions.to_parquet(output_dir / "quantile_predictions.parquet", index=False)
    metrics.to_csv(output_dir / "quantile_metrics.csv", index=False)
    summaries.to_csv(output_dir / "quantile_post_processing_summary.csv", index=False)

    for target in TARGETS:
        _plot_uncertainty(predictions, target, output_dir)
    _write_report(metrics, summaries, splits, output_dir / "forecasting_uncertainty_report.md")

    logger.info(
        "Day 6 hourly uncertainty forecasts completed: %d prediction rows, "
        "%d quantile metric records",
        len(predictions),
        len(metrics),
    )
    return predictions, metrics, summaries


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    run_uncertainty_forecasting()


if __name__ == "__main__":
    main()
