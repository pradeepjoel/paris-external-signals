"""
Exploratory analysis for `paris_daily_external_features.parquet`.

Loads the final forecasting feature table, prints summaries, runs light validations,
aggregates weather/calendar insights, and saves a few matplotlib charts under `outputs/plots/`.

Run from the project root (folder that contains `notebooks/` and `outputs/`):

    python notebooks/explore_features.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Headless-friendly backend (saves PNGs without needing a GUI)
plt.switch_backend("Agg")

# notebooks/explore_features.py → project root is one level up
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "outputs" / "final" / "paris_daily_external_features.parquet"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"


def print_section(title: str) -> None:
    """Print a clear banner so terminal output is easy to scan."""
    line = "=" * 72
    print(f"\n{line}\n{title}\n{line}\n")


def load_dataset(path: Path) -> pd.DataFrame:
    """Read the final parquet into a DataFrame and ensure `dt` is datetime."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_parquet(path)
    df["dt"] = pd.to_datetime(df["dt"])
    return df


def print_basic_info(df: pd.DataFrame) -> None:
    """Shape, columns, dtypes, head, and a reproducible random sample."""
    print_section("1) BASIC DATASET INFO")

    print("Shape (rows, columns):")
    print(df.shape)

    print("\nColumns:")
    print(list(df.columns))

    print("\nDtypes:")
    print(df.dtypes)

    print("\nFirst 10 rows:")
    print(df.head(10).to_string())

    print("\nRandom sample (up to 10 rows, seed=42):")
    n_sample = min(10, len(df))
    print(df.sample(n=n_sample, random_state=42).sort_values("dt").to_string())


def validate_dataset(df: pd.DataFrame) -> None:
    """Lightweight QA checks suitable for a quick EDA pass."""
    print_section("2) VALIDATION CHECKS")

    dup = int(df.duplicated(subset=["dt", "zone_id"]).sum())
    print(f"Duplicates on (dt, zone_id): {dup}")

    print("\nMissing values per column:")
    for col in df.columns:
        print(f"  {col}: {int(df[col].isna().sum())}")
    print("  (Note: `holiday_name` is null on non-holiday rows by design.)")

    if not df.empty:
        print("\nDate range (min / max `dt`):")
        print(f"  min: {df['dt'].min()}")
        print(f"  max: {df['dt'].max()}")

    n_zones = int(df["zone_id"].nunique(dropna=True))
    print(f"\nDistinct zones (zone_id): {n_zones}")
    print("Zone IDs:", sorted(df["zone_id"].dropna().unique().tolist()))


def daily_mean_across_zones(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse zone-level rows to one row per calendar day using the mean across zones.

    Used for 'rainiest/hottest/coldest *days*' rankings so each calendar day is ranked once.
    """
    g = df.copy()
    g["dt_day"] = g["dt"].dt.normalize()
    return (
        g.groupby("dt_day", as_index=False)[["rain_sum", "temperature_2m_mean", "wind_speed_10m_max"]]
        .mean()
        .rename(columns={"dt_day": "dt"})
    )


def analyze_weather_features(df: pd.DataFrame) -> None:
    """Rank extreme days (aggregated across zones) and show zone-level averages."""
    print_section("3) WEATHER FEATURES")

    daily = daily_mean_across_zones(df)

    print("Top 20 rainiest calendar days (mean rain_sum across zones, mm/day):")
    top_rain = daily.nlargest(20, "rain_sum")[["dt", "rain_sum"]]
    print(top_rain.to_string(index=False))

    print("\nTop 20 hottest calendar days (mean temperature_2m_mean across zones, °C):")
    top_hot = daily.nlargest(20, "temperature_2m_mean")[["dt", "temperature_2m_mean"]]
    print(top_hot.to_string(index=False))

    print("\nTop 20 coldest calendar days (mean temperature_2m_mean across zones, °C):")
    top_cold = daily.nsmallest(20, "temperature_2m_mean")[["dt", "temperature_2m_mean"]]
    print(top_cold.to_string(index=False))

    print("\nAverage temperature by zone (°C):")
    by_zone_temp = df.groupby(["zone_id", "zone_name"], as_index=False)["temperature_2m_mean"].mean()
    print(by_zone_temp.to_string(index=False))

    print("\nAverage rain by zone (mm/day):")
    by_zone_rain = df.groupby(["zone_id", "zone_name"], as_index=False)["rain_sum"].mean()
    print(by_zone_rain.to_string(index=False))


def analyze_calendar_features(df: pd.DataFrame) -> None:
    """Holiday listings, yearly counts, weekend vs weekday, and weekend weekday weather means."""
    print_section("4) CALENDAR FEATURES")

    hol_rows = df.loc[df["is_public_holiday"]].copy()
    # One row per public-holiday calendar day (names can repeat across zones)
    holidays_unique = hol_rows.drop_duplicates(subset=["dt"])[["dt", "holiday_name"]].sort_values("dt")
    print("All public holidays in the dataset (unique calendar days):")
    print(holidays_unique.to_string(index=False))

    print("\nPublic holiday count by year (unique calendar days):")
    h = holidays_unique.copy()
    h["year"] = h["dt"].dt.year
    by_year = h.groupby("year").size().rename("holiday_days").reset_index()
    print(by_year.to_string(index=False))

    # Row counts split by weekend flag (this is zone-day granularity)
    weekend_rows = int(df["is_weekend"].sum())
    weekday_rows = int((~df["is_weekend"]).sum())
    print("\nRow counts (each row is one zone-day):")
    print(f"  Weekend rows: {weekend_rows}")
    print(f"  Weekday rows: {weekday_rows}")

    # Unique calendar days split by weekend (derived from any row for that date)
    day_flags = df.drop_duplicates(subset=["dt"])[["dt", "is_weekend"]].copy()
    u_weekend_days = int(day_flags["is_weekend"].sum())
    u_weekday_days = int((~day_flags["is_weekend"]).sum())
    print("\nUnique calendar day counts:")
    print(f"  Weekend days: {u_weekend_days}")
    print(f"  Weekday days: {u_weekday_days}")

    print("\nAverage weather: weekends vs weekdays (across all zone-days):")
    wx = df.groupby("is_weekend", as_index=False)[["temperature_2m_mean", "rain_sum", "wind_speed_10m_max"]].mean()
    wx["label"] = wx["is_weekend"].map({True: "weekend", False: "weekday"})
    print(wx[["label", "temperature_2m_mean", "rain_sum", "wind_speed_10m_max"]].to_string(index=False))


def analyze_grouped_features(df: pd.DataFrame) -> None:
    """Holiday vs non-holiday weather contrasts and simple zone summaries."""
    print_section("5) GROUPED ANALYSES")

    g = df.groupby("is_public_holiday", as_index=False)[["rain_sum", "temperature_2m_mean"]].mean()
    g["label"] = g["is_public_holiday"].map({True: "holiday", False: "non-holiday"})
    print("Average rain (mm/day) and temperature (°C) on holidays vs non-holidays:")
    print(g[["label", "rain_sum", "temperature_2m_mean"]].to_string(index=False))

    print("\nAverage wind speed by zone (m/s):")
    wind = df.groupby(["zone_id", "zone_name"], as_index=False)["wind_speed_10m_max"].mean()
    print(wind.to_string(index=False))

    print("\nNumber of rows per zone:")
    counts = df.groupby(["zone_id", "zone_name"], as_index=False).size().rename(columns={"size": "rows"})
    print(counts.to_string(index=False))


def save_line_plot(x, y, title: str, ylabel: str, path: Path) -> None:
    """Create a simple line chart and save it to disk."""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(x, y, linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_bar_plot(labels, values, title: str, ylabel: str, path: Path) -> None:
    """Create a simple bar chart and save it to disk."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(labels, values, color="#4C72B0")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def create_and_save_plots(df: pd.DataFrame) -> None:
    """
    Matplotlib charts requested for EDA.

    Files are written under `outputs/plots/` so they are easy to find and version separately
    from notebooks.
    """
    print_section("6) SAVING PLOTS")

    daily = daily_mean_across_zones(df)

    p1 = PLOTS_DIR / "temperature_over_time.png"
    save_line_plot(
        daily["dt"],
        daily["temperature_2m_mean"],
        title="Mean daily temperature (mean across Paris zones)",
        ylabel="°C",
        path=p1,
    )
    print(f"Saved: {p1}")

    p2 = PLOTS_DIR / "rain_over_time.png"
    save_line_plot(
        daily["dt"],
        daily["rain_sum"],
        title="Mean daily rain (mean across Paris zones)",
        ylabel="mm",
        path=p2,
    )
    print(f"Saved: {p2}")

    # Holiday counts by year (unique calendar days)
    hol = df.loc[df["is_public_holiday"]].drop_duplicates(subset=["dt"])[["dt"]].copy()
    hol["year"] = hol["dt"].dt.year
    hy = hol.groupby("year").size()
    p3 = PLOTS_DIR / "holiday_count_by_year.png"
    save_bar_plot(
        [str(y) for y in hy.index.tolist()],
        hy.values.tolist(),
        title="Public holiday days per year (unique dates)",
        ylabel="days",
        path=p3,
    )
    print(f"Saved: {p3}")

    by_zone = df.groupby("zone_name", as_index=False)["temperature_2m_mean"].mean().sort_values("zone_name")
    p4 = PLOTS_DIR / "avg_temperature_by_zone.png"
    save_bar_plot(
        by_zone["zone_name"].tolist(),
        by_zone["temperature_2m_mean"].tolist(),
        title="Average temperature by zone",
        ylabel="°C (mean over all days)",
        path=p4,
    )
    print(f"Saved: {p4}")


def main() -> None:
    df = load_dataset(DATA_PATH)

    print_section("0) START")
    print(f"Loaded: {DATA_PATH}")

    print_basic_info(df)
    validate_dataset(df)
    analyze_weather_features(df)
    analyze_calendar_features(df)
    analyze_grouped_features(df)
    create_and_save_plots(df)

    print_section("7) DONE")
    print("Exploration finished.\n")


if __name__ == "__main__":
    main()
