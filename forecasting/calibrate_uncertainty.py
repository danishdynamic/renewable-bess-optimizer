import json
import logging
import math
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

from forecasting.forecast import (
    INPUT_PATH,
    MODEL_FEATURES,
    TARGETS,
    build_supervised_data,
    chronological_split,
    validate_source_data,
)
from forecasting.forecast_uncertainty import (
    clip_generation_quantiles,
    correct_quantile_crossing,
    interval_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "forecasting_calibration"
DAY6_MODELS_DIR = PROJECT_ROOT / "models" / "uncertainty" / "hourly"
COVERAGE = 0.80
FORECAST_RESOLUTION_MINUTES = 60
FORECAST_HORIZON_MINUTES = 60

logger = logging.getLogger(__name__)


def finite_sample_conformal_quantile(
    scores: np.ndarray,
    coverage: float = COVERAGE,
) -> tuple[float, int]:
    """Return the finite-sample split-conformal expansion and its order statistic."""
    scores_array = np.asarray(scores, dtype=float)
    if scores_array.ndim != 1 or scores_array.size == 0:
        raise ValueError("Conformal scores must be a non-empty one-dimensional array.")
    if not np.isfinite(scores_array).all():
        raise ValueError("Conformal scores must be finite.")
    if not 0.0 < coverage < 1.0:
        raise ValueError("Coverage must be strictly between zero and one.")

    n = len(scores_array)
    k = math.ceil((n + 1) * coverage)
    if k > n:
        raise ValueError("Finite-sample quantile rank exceeds validation sample count.")
    sorted_scores = np.sort(scores_array)
    return float(sorted_scores[k - 1]), k


def conformalize_interval(
    p10: np.ndarray,
    p90: np.ndarray,
    expansion: float,
) -> tuple[np.ndarray, np.ndarray]:
    lower = np.maximum(0.0, np.asarray(p10, dtype=float) - expansion)
    upper = np.maximum(0.0, np.asarray(p90, dtype=float) + expansion)
    upper = np.maximum(lower, upper)
    return lower, upper


def stage_metrics(
    actual: np.ndarray,
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
) -> dict[str, float | int]:
    interval = interval_metrics(actual, p10, p90)
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    return {
        "n": len(actual),
        "p50_mae_mw": float(mean_absolute_error(actual, p50)),
        "p50_rmse_mw": float(np.sqrt(mean_squared_error(actual, p50))),
        "coverage": interval["coverage"],
        "coverage_gap": interval["coverage_gap"],
        "mean_width_mw": interval["mean_width_mw"],
        "median_width_mw": interval["median_width_mw"],
    }


def _plot_calibrated(
    predictions: pd.DataFrame,
    target: str,
    output_dir: Path,
) -> None:
    test = predictions.loc[
        (predictions["target"] == target) & (predictions["split"] == "test")
    ].sort_values("target_time")
    if test.empty:
        return
    fig, axis = plt.subplots(figsize=(14, 5))
    axis.plot(test["target_time"], test["actual_mw"], label="Actual", color="black", linewidth=1.1)
    axis.plot(test["target_time"], test["p50_final_mw"], label="HGB P50", color="tab:blue", linewidth=0.9)
    axis.fill_between(
        test["target_time"],
        test["p10_calibrated_mw"],
        test["p90_calibrated_mw"],
        color="tab:red",
        alpha=0.25,
        label="Calibrated P10-P90",
    )
    axis.set_title(f"Calibrated one-hour-ahead {target} — held-out test period")
    axis.set_xlabel("Target time (UTC)")
    axis.set_ylabel("Generation (MW)")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_dir / f"{target}_test_calibrated_uncertainty.png", dpi=150)
    plt.close(fig)


def run_calibration(
    data: pd.DataFrame | None = None,
    output_dir: Path = OUTPUT_DIR,
    models_dir: Path = DAY6_MODELS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    source_data = pd.read_parquet(INPUT_PATH) if data is None else data
    source = validate_source_data(source_data)
    supervised = build_supervised_data(source)
    splits = chronological_split(supervised)
    validation = splits["validation"]
    test = splits["test"]
    output_dir.mkdir(parents=True, exist_ok=True)

    prediction_frames: list[pd.DataFrame] = []
    metric_records: list[dict[str, Any]] = []
    calibration_parameters: dict[str, Any] = {
        "coverage": COVERAGE,
        "forecast_resolution_minutes": FORECAST_RESOLUTION_MINUTES,
        "forecast_horizon_minutes": FORECAST_HORIZON_MINUTES,
        "model_type": "symmetric split-conformal expansion",
        "validation_only": True,
        "targets": {},
    }

    for target in TARGETS:
        artifact = joblib.load(models_dir / f"hgb_quantile_hourly_{target}.joblib")
        estimators = artifact["estimators"]
        raw_validation = {
            quantile: estimator.predict(validation.loc[:, MODEL_FEATURES])
            for quantile, estimator in estimators.items()
        }
        v10, v50, v90 = (
            np.asarray(raw_validation[0.10], dtype=float),
            np.asarray(raw_validation[0.50], dtype=float),
            np.asarray(raw_validation[0.90], dtype=float),
        )
        raw_v10, raw_v50, raw_v90 = v10.copy(), v50.copy(), v90.copy()
        v10, v50, v90 = correct_quantile_crossing(v10, v50, v90)
        v10, v50, v90 = clip_generation_quantiles(v10, v50, v90)
        validation_crossing_count = int(
            np.sum(
                (raw_v10 > raw_v50)
                | (raw_v50 > raw_v90)
                | (raw_v10 > raw_v90)
            )
        )
        sorted_v10, sorted_v50, sorted_v90 = (
            np.asarray(raw_v10),
            np.asarray(raw_v50),
            np.asarray(raw_v90),
        )
        sorted_v10, sorted_v50, sorted_v90 = correct_quantile_crossing(
            sorted_v10,
            sorted_v50,
            sorted_v90,
        )
        physically_v10, physically_v50, physically_v90 = clip_generation_quantiles(
            sorted_v10,
            sorted_v50,
            sorted_v90,
        )
        validation_clip_count = int(
            np.sum(
                (physically_v10 != sorted_v10)
                | (physically_v50 != sorted_v50)
                | (physically_v90 != sorted_v90)
            )
        )

        validation_actual = validation[f"actual_{target}"].to_numpy(dtype=float)
        scores = np.maximum(v10 - validation_actual, validation_actual - v90)
        scores = np.maximum(scores, 0.0)
        expansion, rank = finite_sample_conformal_quantile(scores, COVERAGE)
        calibration_parameters["targets"][target] = {
            "validation_n": len(validation_actual),
            "finite_sample_rank": rank,
            "expansion_mw": expansion,
            "score_formula": "max(p10 - actual, actual - p90, 0)",
            "validation_crossing_count": validation_crossing_count,
            "validation_crossing_rate": validation_crossing_count / len(validation_actual),
            "validation_clipping_count": validation_clip_count,
        }

        for split_name, partition in (("validation", validation), ("test", test)):
            raw = {
                quantile: estimator.predict(partition.loc[:, MODEL_FEATURES])
                for quantile, estimator in estimators.items()
            }
            p10, p50, p90 = (
                np.asarray(raw[0.10], dtype=float),
                np.asarray(raw[0.50], dtype=float),
                np.asarray(raw[0.90], dtype=float),
            )
            raw_p10, raw_p50, raw_p90 = p10.copy(), p50.copy(), p90.copy()
            sorted_p10, sorted_p50, sorted_p90 = correct_quantile_crossing(p10, p50, p90)
            final_p10, final_p50, final_p90 = clip_generation_quantiles(
                sorted_p10,
                sorted_p50,
                sorted_p90,
            )
            calibrated_p10, calibrated_p90 = conformalize_interval(
                final_p10,
                final_p90,
                expansion,
            )
            actual = partition[f"actual_{target}"].to_numpy(dtype=float)

            stage_values = (
                ("raw", raw_p10, raw_p50, raw_p90),
                ("sorted", sorted_p10, sorted_p50, sorted_p90),
                ("physically_postprocessed", final_p10, final_p50, final_p90),
                ("conformal_calibrated", calibrated_p10, final_p50, calibrated_p90),
            )
            for stage_name, stage_p10, stage_p50, stage_p90 in stage_values:
                record = {
                    "target": target,
                    "split": split_name,
                    "stage": stage_name,
                    **stage_metrics(actual, stage_p10, stage_p50, stage_p90),
                }
                metric_records.append(record)

            prediction_frames.append(pd.DataFrame({
                "origin_time": partition["origin_time"].to_numpy(),
                "target_time": partition["target_time"].to_numpy(),
                "target": target,
                "split": split_name,
                "model": "hgb_quantile_hourly_conformal",
                "model_version": "day7-conformal-v1",
                "forecast_resolution_minutes": FORECAST_RESOLUTION_MINUTES,
                "forecast_horizon_minutes": FORECAST_HORIZON_MINUTES,
                "actual_mw": actual,
                "p10_raw_mw": raw_p10,
                "p50_raw_mw": raw_p50,
                "p90_raw_mw": raw_p90,
                "p10_sorted_mw": sorted_p10,
                "p50_sorted_mw": sorted_p50,
                "p90_sorted_mw": sorted_p90,
                "p10_final_mw": final_p10,
                "p50_final_mw": final_p50,
                "p90_final_mw": final_p90,
                "p10_calibrated_mw": calibrated_p10,
                "p50_calibrated_mw": final_p50,
                "p90_calibrated_mw": calibrated_p90,
            }))

    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics = pd.DataFrame.from_records(metric_records)
    predictions.to_parquet(output_dir / "calibrated_quantile_predictions.parquet", index=False)
    metrics.to_csv(output_dir / "calibrated_quantile_metrics.csv", index=False)
    (output_dir / "conformal_parameters.json").write_text(
        json.dumps(calibration_parameters, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Renewable Generation Conformal Calibration - Day 7",
        "",
        "## Selection procedure",
        "",
        "- One symmetric split-conformal method was selected before test evaluation.",
        "- It uses sorted, physically post-processed P10/P90 validation intervals.",
        "- It was not repeatedly changed based on validation or test coverage.",
        "- Calibration parameters are estimated from validation actuals only.",
        "- The held-out test actuals are used only after parameters are fixed.",
        "",
        "## Finite-sample conformal definition",
        "",
        "- For n validation rows, nonconformity score:",
        "- `s_i = max(P10_i - y_i, y_i - P90_i, 0)`.",
        "- Finite-sample rank: `k = ceil((n + 1) * 0.80)`.",
        "- Expansion: `q = the k-th smallest validation score`.",
        "- Calibrated interval:",
        "- `P10_cal = max(0, P10_sorted_physical - q)`.",
        "- `P90_cal = max(P10_cal, P90_sorted_physical + q)`.",
        "",
        "## Assumptions and limitations",
        "",
        "- Ordinary conformal coverage guarantees assume exchangeability.",
        "- Hourly energy observations are temporally dependent and may be non-stationary.",
        "- Therefore, these intervals are not guaranteed to achieve exact 80% coverage.",
        "- Nonnegative clipping is applied after sorting and again to the calibrated lower bound.",
        "- This implementation does not use test actuals to tune or modify q.",
        "- All artifacts remain hourly: 60-minute resolution and 60-minute horizon.",
        "",
        "## Stage metrics",
        "",
        "| target | split | stage | n | P50 MAE (MW) | P50 RMSE (MW) | coverage | coverage gap | mean width (MW) | median width (MW) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in metrics.itertuples(index=False):
        lines.append(
            f"| {row.target} | {row.split} | {row.stage} | {row.n} | "
            f"{getattr(row, 'p50_mae_mw', float('nan')):.6f} | "
            f"{getattr(row, 'p50_rmse_mw', float('nan')):.6f} | "
            f"{row.coverage:.6f} | {row.coverage_gap:.6f} | "
            f"{row.mean_width_mw:.6f} | {row.median_width_mw:.6f} |"
        )
    lines.extend(["", "## Parameters", "", "```json", json.dumps(calibration_parameters, indent=2), "```", ""])
    (output_dir / "forecasting_calibration_report.md").write_text("\n".join(lines), encoding="utf-8")

    for target in TARGETS:
        _plot_calibrated(predictions, target, output_dir)

    logger.info("Conformal calibration completed for %d targets", len(TARGETS))
    return predictions, metrics, calibration_parameters


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_calibration()


if __name__ == "__main__":
    main()
