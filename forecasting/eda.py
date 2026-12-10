import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "energy_features_hourly.parquet"
REPORT_PATH = PROJECT_ROOT / "reports" / "eda_report.md"
FIGURES_PATH = PROJECT_ROOT / "reports" / "figures"
START_TIME_UTC = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
END_TIME_UTC = pd.Timestamp("2026-12-08 23:00:00", tz="UTC")
EXPECTED_HOURLY_INDEX = pd.date_range(
    start=START_TIME_UTC,
    end=END_TIME_UTC,
    freq="h",
)

GENERATION_COLUMNS = (
    "solar_mw",
    "wind_onshore_mw",
    "wind_offshore_mw",
    "total_wind_mw",
    "total_renewable_mw",
)

FEATURE_COLUMNS = (
    "solar_mw",
    "wind_onshore_mw",
    "wind_offshore_mw",
    "total_wind_mw",
    "total_renewable_mw",
    "load_mw",
    "price_eur_mwh",
    "temperature_c",
    "wind_speed_10m_ms",
    "cloud_cover_pct",
    "shortwave_radiation_wm2",
    "precipitation_mm",
)

SEASON_ORDER = ("Winter", "Spring", "Summer", "Autumn")
MONTH_NAMES = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)

WEATHER_RELATIONSHIPS = (
    ("solar_mw", "shortwave_radiation_wm2"),
    ("solar_mw", "cloud_cover_pct"),
    ("wind_onshore_mw", "wind_speed_10m_ms"),
    ("wind_offshore_mw", "wind_speed_10m_ms"),
    ("total_renewable_mw", "temperature_c"),
    ("total_renewable_mw", "precipitation_mm"),
)

logger = logging.getLogger(__name__)


def validate_dataset(data: pd.DataFrame) -> pd.DataFrame:
    required = ("time",) + FEATURE_COLUMNS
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

    duplicates = int(validated["time"].duplicated().sum())
    if duplicates:
        raise ValueError(
            f"Dataset contains {duplicates} duplicate timestamp rows."
        )

    non_numeric = [
        column
        for column in FEATURE_COLUMNS
        if not pd.api.types.is_numeric_dtype(validated[column])
    ]
    if non_numeric:
        raise ValueError(
            "Feature columns must be numeric: " + ", ".join(non_numeric)
        )

    return validated.sort_values("time").reset_index(drop=True)


def _outlier_summary(data: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for column in FEATURE_COLUMNS:
        values = data[column].dropna()
        if values.empty:
            records.append({
                "column": column,
                "q1": float("nan"),
                "q3": float("nan"),
                "lower_bound": float("nan"),
                "upper_bound": float("nan"),
                "outlier_count": 0,
                "outlier_pct": 0.0,
            })
            continue

        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_count = int(
            ((values < lower_bound) | (values > upper_bound)).sum()
        )
        records.append({
            "column": column,
            "q1": q1,
            "q3": q3,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": outlier_count,
            "outlier_pct": 100 * outlier_count / len(values),
        })

    return pd.DataFrame.from_records(records).set_index("column")


def _weather_correlations(data: pd.DataFrame) -> pd.DataFrame:
    records = []
    for generation, weather in WEATHER_RELATIONSHIPS:
        paired = data[[generation, weather]].dropna()
        records.append({
            "generation": generation,
            "weather": weather,
            "n": len(paired),
            "pearson_r": paired[generation].corr(paired[weather]),
        })
    return pd.DataFrame.from_records(records)


def analyze_dataset(
    data: pd.DataFrame,
    expected_index: pd.DatetimeIndex = EXPECTED_HOURLY_INDEX,
) -> dict[str, Any]:
    time_index = pd.DatetimeIndex(data["time"])
    missing_times = expected_index.difference(time_index)
    unexpected_times = time_index.difference(expected_index)

    indexed = data.set_index("time")
    generation = indexed.loc[:, GENERATION_COLUMNS]
    hourly = data.groupby(data["time"].dt.hour, sort=True)[
        list(GENERATION_COLUMNS)
    ].mean()
    hourly.index.name = "hour_utc"

    daily = generation.resample("D").mean()
    monthly = generation.resample("MS").mean()

    month_profile = data.assign(month=data["time"].dt.month).groupby(
        "month",
        sort=True,
    )[list(GENERATION_COLUMNS)].mean().reindex(range(1, 13))
    month_profile.index.name = "month"

    season_by_month = {
        12: "Winter",
        1: "Winter",
        2: "Winter",
        3: "Spring",
        4: "Spring",
        5: "Spring",
        6: "Summer",
        7: "Summer",
        8: "Summer",
        9: "Autumn",
        10: "Autumn",
        11: "Autumn",
    }
    seasonal_data = data.assign(
        season=data["time"].dt.month.map(season_by_month)
    )
    seasonal = seasonal_data.groupby(
        "season",
        sort=False,
        observed=True,
    )[list(GENERATION_COLUMNS)].mean().reindex(SEASON_ORDER)
    seasonal.index.name = "season"

    weekday = data.assign(weekday=data["time"].dt.day_of_week).groupby(
        "weekday",
        sort=True,
    )[list(GENERATION_COLUMNS)].mean().reindex(range(7))
    weekday.index = (
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday",
    )
    weekday.index.name = "weekday"

    numeric = data.loc[:, FEATURE_COLUMNS]
    return {
        "dtypes": data.dtypes.astype(str).to_dict(),
        "missing_values": {
            column: int(count)
            for column, count in data.isna().sum().items()
        },
        "expected_hours": len(expected_index),
        "observed_hours": data["time"].nunique(),
        "missing_times": missing_times,
        "unexpected_times": unexpected_times,
        "descriptive": numeric.describe(
            percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
        ).T,
        "hourly_generation": hourly,
        "daily_generation": daily,
        "monthly_generation": monthly,
        "month_profile": month_profile,
        "seasonal_generation": seasonal,
        "weekday_generation": weekday,
        "correlation": numeric.corr(),
        "weather_correlations": _weather_correlations(data),
        "outliers": _outlier_summary(data),
        "negative_price_count": int((data["price_eur_mwh"] < 0).sum()),
    }


def _save_figure(figure: plt.Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def create_figures(
    data: pd.DataFrame,
    analysis: dict[str, Any],
    figures_dir: Path,
) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    sns.set_theme(style="whitegrid", context="notebook")

    hourly = analysis["hourly_generation"]
    figure, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    sns.lineplot(
        x=hourly.index,
        y=hourly["solar_mw"],
        marker="o",
        ax=axes[0],
        color="#e69f00",
    )
    axes[0].set(title="Mean solar generation by UTC hour", ylabel="MW")
    for column, label, color in (
        ("wind_onshore_mw", "Onshore wind", "#0072b2"),
        ("wind_offshore_mw", "Offshore wind", "#009e73"),
    ):
        sns.lineplot(
            x=hourly.index,
            y=hourly[column],
            marker="o",
            ax=axes[1],
            label=label,
            color=color,
        )
    axes[1].set(
        title="Mean wind generation by UTC hour",
        xlabel="Hour of day (UTC)",
        ylabel="MW",
        xticks=range(0, 24, 2),
    )
    path = figures_dir / "generation_hourly_profiles.png"
    _save_figure(figure, path)
    created.append(path)

    daily = analysis["daily_generation"]
    monthly_profile = analysis["month_profile"]
    seasonal = analysis["seasonal_generation"]
    figure, axes = plt.subplots(3, 1, figsize=(12, 12))
    for column, label in (
        ("solar_mw", "Solar"),
        ("total_wind_mw", "Total wind"),
        ("total_renewable_mw", "Total renewable"),
    ):
        axes[0].plot(
            daily.index,
            daily[column],
            label=label,
            linewidth=0.9,
            alpha=0.8,
        )
    axes[0].set(
        title="Daily mean generation",
        ylabel="Mean power (MW)",
        xlabel="Date (UTC)",
    )
    axes[0].legend()

    axes[1].plot(
        monthly_profile.index,
        monthly_profile["solar_mw"],
        marker="o",
        label="Solar",
        color="#e69f00",
    )
    axes[1].plot(
        monthly_profile.index,
        monthly_profile["total_wind_mw"],
        marker="o",
        label="Total wind",
        color="#0072b2",
    )
    axes[1].set_xticks(monthly_profile.index, MONTH_NAMES)
    axes[1].set(
        title="Mean generation by month of year",
        ylabel="MW",
        xlabel="Month",
    )
    axes[1].legend()

    axes[2].bar(
        seasonal.index,
        seasonal["total_renewable_mw"],
        color="#009e73",
    )
    axes[2].set(
        title="Mean total renewable generation by meteorological season",
        ylabel="MW",
        xlabel="Season",
    )
    path = figures_dir / "generation_daily_monthly_seasonal.png"
    _save_figure(figure, path)
    created.append(path)

    prices = data["price_eur_mwh"].dropna()
    figure, axis = plt.subplots(figsize=(11, 6))
    if prices.empty:
        axis.text(0.5, 0.5, "No non-missing prices", ha="center", va="center")
    else:
        sns.histplot(prices, bins=60, ax=axis, color="#6a5acd")
        axis.axvline(0, color="black", linestyle="--", label="Zero price")
        axis.legend()
    axis.set(
        title="Electricity price distribution (negative prices retained)",
        xlabel="Price (EUR/MWh)",
        ylabel="Hourly observations",
    )
    path = figures_dir / "electricity_price_distribution.png"
    _save_figure(figure, path)
    created.append(path)

    scatter_pairs = (
        ("shortwave_radiation_wm2", "solar_mw", "Shortwave radiation (W/m²)", "Solar (MW)"),
        ("cloud_cover_pct", "solar_mw", "Cloud cover (%)", "Solar (MW)"),
        ("wind_speed_10m_ms", "total_wind_mw", "Wind speed (m/s)", "Total wind (MW)"),
        ("temperature_c", "total_renewable_mw", "Temperature (°C)", "Total renewable (MW)"),
    )
    sample = data.sample(
        n=min(5000, len(data)),
        random_state=42,
    ) if len(data) else data
    figure, axes = plt.subplots(2, 2, figsize=(12, 10))
    for axis, (x, y, x_label, y_label) in zip(axes.flat, scatter_pairs):
        pair = sample[[x, y]].dropna()
        if pair.empty:
            axis.text(0.5, 0.5, "No paired observations", ha="center", va="center")
        else:
            sns.scatterplot(
                data=pair,
                x=x,
                y=y,
                s=14,
                alpha=0.35,
                linewidth=0,
                ax=axis,
            )
        axis.set(xlabel=x_label, ylabel=y_label)
    figure.suptitle("Weather and renewable generation relationships")
    path = figures_dir / "weather_generation_relationships.png"
    _save_figure(figure, path)
    created.append(path)

    figure, axis = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        analysis["correlation"],
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        square=True,
        ax=axis,
    )
    axis.set_title("Pearson correlation across numeric features")
    path = figures_dir / "feature_correlation_heatmap.png"
    _save_figure(figure, path)
    created.append(path)

    return created


def _format_value(value: Any) -> str:
    if pd.isna(value):
        return "NA"
    if isinstance(value, (int, float)):
        return f"{value:.3f}"
    return str(value)


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    formatted = [[_format_value(value) for value in row] for row in rows]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(row) + " |"
        for row in formatted
    )
    return "\n".join(lines)


def _dataframe_table(
    frame: pd.DataFrame,
    index_label: str,
    columns: list[str] | None = None,
) -> str:
    selected = frame if columns is None else frame.loc[:, columns]
    headers = [index_label] + [str(column) for column in selected.columns]
    rows = [
        [str(index)] + [row[column] for column in selected.columns]
        for index, row in selected.iterrows()
    ]
    return _markdown_table(headers, rows)


def build_report(data: pd.DataFrame, analysis: dict[str, Any]) -> str:
    start = data["time"].min()
    end = data["time"].max()
    weather_correlation_rows = [
        [
            row["generation"],
            row["weather"],
            row["n"],
            row["pearson_r"],
        ]
        for _, row in analysis["weather_correlations"].iterrows()
    ]
    lines = [
        "# Renewable Energy Forecasting EDA",
        "",
        "## Dataset overview",
        "",
        f"- Observations: {len(data):,}",
        f"- UTC range: {start} through {end}",
        f"- Expected hourly timestamps: {analysis['expected_hours']:,}",
        f"- Observed distinct timestamps: {analysis['observed_hours']:,}",
        f"- Missing expected timestamps: {len(analysis['missing_times']):,}",
        f"- Timestamps outside expected range: {len(analysis['unexpected_times']):,}",
        "",
        "The source Parquet was analyzed without modification. All time-based "
        "groupings use UTC.",
        "",
        "## Data types",
        "",
        _markdown_table(
            ["Column", "Data type"],
            [[column, dtype] for column, dtype in analysis["dtypes"].items()],
        ),
        "",
        "## Descriptive statistics",
        "",
        _dataframe_table(
            analysis["descriptive"],
            "Feature",
            ["count", "mean", "std", "min", "1%", "25%", "50%", "75%", "99%", "max"],
        ),
        "",
        "## Missing values",
        "",
        _markdown_table(
            ["Column", "Missing values"],
            [
                [column, count]
                for column, count in analysis["missing_values"].items()
            ],
        ),
        "",
        "## Duplicate timestamps and gaps",
        "",
        f"- Duplicate timestamps: {data['time'].duplicated().sum()} (input "
        "validation stops if duplicates are found).",
        f"- Missing expected UTC hours: {len(analysis['missing_times']):,}.",
        f"- Unexpected/out-of-range timestamps: "
        f"{len(analysis['unexpected_times']):,}.",
        "",
    ]

    if len(analysis["missing_times"]):
        lines.append(
            "- Missing range endpoints: "
            f"{analysis['missing_times'][0]} through "
            f"{analysis['missing_times'][-1]}."
        )

    lines.extend([
        "## Generation patterns",
        "",
        "Generation values are power in MW. Daily values below are daily mean "
        "power; they are not summed energy.",
        "",
        "### Mean generation by UTC hour",
        "",
        _dataframe_table(analysis["hourly_generation"], "UTC hour"),
        "",
        "### Daily, monthly, and seasonal patterns",
        "",
    ])

    daily_total = analysis["daily_generation"]["total_renewable_mw"].dropna()
    if not daily_total.empty:
        max_day = daily_total.idxmax()
        min_day = daily_total.idxmin()
        lines.extend([
            f"- Daily mean total renewable generation averaged "
            f"{daily_total.mean():.3f} MW.",
            f"- Highest daily mean: {daily_total.loc[max_day]:.3f} MW on "
            f"{max_day}.",
            f"- Lowest daily mean: {daily_total.loc[min_day]:.3f} MW on "
            f"{min_day}.",
            "",
        ])

    monthly = analysis["monthly_generation"].copy()
    monthly.index = monthly.index.strftime("%Y-%m")
    lines.extend([
        "Monthly mean generation by year-month:",
        "",
        _dataframe_table(monthly, "UTC month"),
        "",
        "Mean generation by meteorological season:",
        "",
        _dataframe_table(analysis["seasonal_generation"], "Season"),
        "",
        "Mean generation by weekday:",
        "",
        _dataframe_table(analysis["weekday_generation"], "Weekday"),
        "",
        "Figures: `figures/generation_hourly_profiles.png` and "
        "`figures/generation_daily_monthly_seasonal.png`.",
        "",
        "## Electricity price distribution",
        "",
        f"- Negative price observations: {analysis['negative_price_count']:,}.",
    ])

    price = data["price_eur_mwh"].dropna()
    if not price.empty:
        lines.extend([
            f"- Minimum / median / maximum: {price.min():.3f} / "
            f"{price.median():.3f} / {price.max():.3f} EUR/MWh.",
            f"- 5th / 95th percentiles: {price.quantile(0.05):.3f} / "
            f"{price.quantile(0.95):.3f} EUR/MWh.",
        ])
    lines.extend([
        "",
        "Negative prices are retained as valid observations; no clipping or "
        "imputation was applied.",
        "",
        "![Electricity price distribution](figures/electricity_price_distribution.png)",
        "",
        "## Weather and renewable generation",
        "",
        "Pairwise Pearson correlations use complete pairs only; they describe "
        "association, not causation.",
        "",
        _markdown_table(
            ["Generation", "Weather feature", "Paired observations", "Pearson r"],
            weather_correlation_rows,
        ),
        "",
        "![Weather relationships](figures/weather_generation_relationships.png)",
        "",
        "![Feature correlation heatmap](figures/feature_correlation_heatmap.png)",
        "",
        "## Outlier review",
        "",
        "Potential outliers are flagged with the 1.5×IQR rule. These are "
        "review indicators only; no observations were removed or changed. "
        "Negative electricity prices are valid and were not treated as invalid.",
        "",
        _dataframe_table(
            analysis["outliers"],
            "Feature",
            [
                "q1",
                "q3",
                "lower_bound",
                "upper_bound",
                "outlier_count",
                "outlier_pct",
            ],
        ),
        "",
        "## Forecasting considerations",
        "",
        "- Encode hour-of-day, day-of-week, and annual seasonality using "
        "calendar-aware or cyclical features; compare against the hourly and "
        "seasonal profiles above.",
        "- Keep negative prices in the target and use evaluation metrics that "
        "remain meaningful for negative values.",
        "- Preserve the price missingness mask; do not interpolate historical "
        "prices without a separately justified data policy.",
        "- Use weather forecasts available at each prediction time, or "
        "appropriately lagged observations. Same-hour observed weather must "
        "not be used as if it were known ahead of the forecast.",
        "- Correlations and IQR flags are exploratory evidence, not causal "
        "claims or a reason to discard data automatically.",
        "",
        "No machine-learning model was trained.",
        "",
    ])
    return "\n".join(lines)


def run_eda(
    data: pd.DataFrame,
    report_path: Path,
    figures_dir: Path,
    expected_index: pd.DatetimeIndex = EXPECTED_HOURLY_INDEX,
) -> dict[str, Any]:
    validated = validate_dataset(data)
    analysis = analyze_dataset(validated, expected_index)
    create_figures(validated, analysis, figures_dir)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(build_report(validated, analysis), encoding="utf-8")
    return analysis


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    data = pd.read_parquet(INPUT_PATH)
    analysis = run_eda(data, REPORT_PATH, FIGURES_PATH)
    logger.info(
        "EDA completed for %s rows; report saved to %s and figures to %s.",
        len(data),
        REPORT_PATH,
        FIGURES_PATH,
    )
    logger.info(
        "Missing expected timestamps=%s; missing price values=%s.",
        len(analysis["missing_times"]),
        analysis["missing_values"]["price_eur_mwh"],
    )


if __name__ == "__main__":
    main()
