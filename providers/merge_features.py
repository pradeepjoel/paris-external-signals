"""
Join silver weather (multi-zone) with daily calendar / signal tables on `dt`:

    weather
      LEFT JOIN holidays
      LEFT JOIN school_holidays
      LEFT JOIN openagenda_daily
      LEFT JOIN sports_events_daily
      LEFT JOIN transport_daily

Weather rows are the driver: **one row per Paris zone × calendar day**. Each daily lookup
table contributes the same values to all zones for that `dt`.

Run from the project root (folder that contains `outputs/` and `providers/`):

    python providers/merge_features.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# This file lives at providers/merge_features.py → project root is one level up
PROJECT_ROOT = Path(__file__).resolve().parents[1]

WEATHER_PATH = PROJECT_ROOT / "outputs" / "silver" / "weather_daily.parquet"
HOLIDAYS_PATH = PROJECT_ROOT / "outputs" / "silver" / "holidays_daily.parquet"
SCHOOL_HOLIDAYS_PATH = PROJECT_ROOT / "outputs" / "silver" / "school_holidays_daily.parquet"
OPENAGENDA_PATH = PROJECT_ROOT / "outputs" / "silver" / "openagenda_daily.parquet"
SPORTS_PATH = PROJECT_ROOT / "outputs" / "silver" / "sports_events_daily.parquet"
TRANSPORT_PATH = PROJECT_ROOT / "outputs" / "silver" / "transport_daily.parquet"

FINAL_PARQUET = PROJECT_ROOT / "outputs" / "final" / "paris_daily_external_features.parquet"
FINAL_SAMPLE_CSV = PROJECT_ROOT / "outputs" / "final" / "paris_daily_external_features_sample.csv"

# Columns from the school-holidays silver table (one row per `dt`, Zone C)
SCHOOL_HOLIDAY_COLUMNS = [
    "is_school_holiday",
    "school_holiday_name",
    "school_zone",
]

# Columns from the OpenAgenda silver table
OPENAGENDA_COUNT_COLUMNS = [
    "openagenda_event_count",
    "openagenda_unique_location_count",
    "openagenda_concert_count",
    "openagenda_conference_count",
]

# Columns from the sports seed silver table
SPORTS_COLUMNS = [
    "sports_event_count",
    "football_event_count",
    "rugby_event_count",
    "tennis_event_count",
    "cycling_event_count",
    "tv_sport_event_count",
    "sports_high_impact_flag",
]

# Columns from the transport silver table
TRANSPORT_COLUMNS = [
    "transport_disruption_flag",
    "transport_signal_count",
    "transport_source_status",
]

NUMERIC_FILL_ZERO = [
    *OPENAGENDA_COUNT_COLUMNS,
    "sports_event_count",
    "football_event_count",
    "rugby_event_count",
    "tennis_event_count",
    "cycling_event_count",
    "tv_sport_event_count",
    "transport_signal_count",
]

BOOL_FILL_FALSE = [
    "sports_high_impact_flag",
    "transport_disruption_flag",
]

# Output schema (order matters for downstream consumers)
FINAL_COLUMNS = [
    "dt",
    "zone_id",
    "zone_name",
    "latitude",
    "longitude",
    "temperature_2m_mean",
    "rain_sum",
    "wind_speed_10m_max",
    "is_public_holiday",
    "holiday_name",
    "is_weekend",
    *SCHOOL_HOLIDAY_COLUMNS,
    *OPENAGENDA_COUNT_COLUMNS,
    *SPORTS_COLUMNS,
    *TRANSPORT_COLUMNS,
]


def read_silver_weather(path: Path) -> pd.DataFrame:
    """Load normalized daily weather for all zones."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing weather silver file: {path}")
    return pd.read_parquet(path)


def read_silver_holidays(path: Path) -> pd.DataFrame:
    """Load the daily France public-holiday calendar."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing holidays silver file: {path}")
    return pd.read_parquet(path)


def read_silver_school_holidays(path: Path) -> pd.DataFrame:
    """Load daily France school-holiday flags for academic Zone C."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing school holidays silver file: {path}")
    return pd.read_parquet(path)


def read_silver_openagenda(path: Path) -> pd.DataFrame:
    """Load daily OpenAgenda aggregates (Paris-wide, one row per calendar day)."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing OpenAgenda silver file: {path}")
    return pd.read_parquet(path)


def read_silver_sports(path: Path) -> pd.DataFrame:
    """Load daily sports seed aggregates."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing sports events silver file: {path}")
    return pd.read_parquet(path)


def read_silver_transport(path: Path) -> pd.DataFrame:
    """Load daily transport placeholder (or future real signals)."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing transport silver file: {path}")
    return pd.read_parquet(path)


def normalize_calendar_day(series: pd.Series) -> pd.Series:
    """
    Strip time-of-day noise so weather and all daily calendars align on the same `dt`.

    Pipelines usually store midnight; normalizing avoids subtle dtype mismatches after parquet IO.
    """
    return pd.to_datetime(series).dt.normalize()


def merge_all_features(
    weather: pd.DataFrame,
    holidays: pd.DataFrame,
    school_holidays: pd.DataFrame,
    openagenda: pd.DataFrame,
    sports: pd.DataFrame,
    transport: pd.DataFrame,
) -> pd.DataFrame:
    """
    Sequentially left-join daily tables onto weather on `dt`.

    Missing lookup rows use explicit defaults so models never see NaN in numeric flags/counts.
    """
    w = weather.copy()
    h = holidays.copy()
    s = school_holidays.copy()
    o = openagenda.copy()
    sp = sports.copy()
    tr = transport.copy()

    w["dt"] = normalize_calendar_day(w["dt"])
    h["dt"] = normalize_calendar_day(h["dt"])
    s["dt"] = normalize_calendar_day(s["dt"])
    o["dt"] = normalize_calendar_day(o["dt"])
    sp["dt"] = normalize_calendar_day(sp["dt"])
    tr["dt"] = normalize_calendar_day(tr["dt"])

    holiday_cols = ["dt", "is_public_holiday", "holiday_name", "is_weekend"]
    h_sub = h[holiday_cols].drop_duplicates(subset=["dt"])

    school_join_cols = ["dt", *SCHOOL_HOLIDAY_COLUMNS]
    _require_columns(s, school_join_cols, "school holidays")
    s_sub = s[school_join_cols].drop_duplicates(subset=["dt"])

    o_cols = ["dt", *OPENAGENDA_COUNT_COLUMNS]
    _require_columns(o, o_cols, "OpenAgenda")
    o_sub = o[o_cols].drop_duplicates(subset=["dt"])

    sp_cols = ["dt", *SPORTS_COLUMNS]
    _require_columns(sp, sp_cols, "sports events")
    sp_sub = sp[sp_cols].drop_duplicates(subset=["dt"])

    tr_cols = ["dt", *TRANSPORT_COLUMNS]
    _require_columns(tr, tr_cols, "transport")
    tr_sub = tr[tr_cols].drop_duplicates(subset=["dt"])

    merged = w.merge(h_sub, on="dt", how="left", validate="many_to_one")
    merged = merged.merge(s_sub, on="dt", how="left", validate="many_to_one")
    merged = merged.merge(o_sub, on="dt", how="left", validate="many_to_one")
    merged = merged.merge(sp_sub, on="dt", how="left", validate="many_to_one")
    merged = merged.merge(tr_sub, on="dt", how="left", validate="many_to_one")

    for col in NUMERIC_FILL_ZERO:
        merged[col] = merged[col].fillna(0)
    merged[OPENAGENDA_COUNT_COLUMNS] = merged[OPENAGENDA_COUNT_COLUMNS].astype("int64")
    for col in [
        "sports_event_count",
        "football_event_count",
        "rugby_event_count",
        "tennis_event_count",
        "cycling_event_count",
        "tv_sport_event_count",
    ]:
        merged[col] = merged[col].astype("int64")
    merged["transport_signal_count"] = merged["transport_signal_count"].astype("int64")

    for col in BOOL_FILL_FALSE:
        merged[col] = merged[col].fillna(False).astype(bool)

    merged["transport_source_status"] = merged["transport_source_status"].fillna("no_record")

    merged["is_school_holiday"] = merged["is_school_holiday"].fillna(False).astype(bool)
    merged["school_zone"] = merged["school_zone"].fillna("C")

    return merged[FINAL_COLUMNS]


def _require_columns(df: pd.DataFrame, cols: list[str], label: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{label} parquet missing columns: {missing}")


def validate_merged_features(df: pd.DataFrame) -> None:
    """
    Log merge quality: keys, nulls, zone coverage, holidays, OpenAgenda, sports, transport.

    Totals that must not be multiplied by zone count use **distinct `dt`** (`by_day`).
    """
    print("\n" + "=" * 70)
    print("VALIDATION: paris_daily_external_features")
    print("=" * 70)

    n = len(df)
    print(f"\n1) Row count (all zone-day rows): {n}")
    if df.empty:
        print("   (dataframe is empty — skipping further checks)")
        print("=" * 70 + "\n")
        return

    dup = int(df.duplicated(subset=["dt", "zone_id"]).sum())
    print("\n2) Duplicates on (dt, zone_id):")
    print(f"   duplicate rows: {dup}")
    if dup:
        bad = df.loc[df.duplicated(subset=["dt", "zone_id"], keep=False)]
        print(bad.sort_values(["dt", "zone_id"]).head(20).to_string(index=False))

    print("\n3) Missing values per column:")
    for col in df.columns:
        print(f"   {col}: {int(df[col].isna().sum())}")
    print(
        "   Note: `holiday_name` / `school_holiday_name` are usually null except on their "
        "respective special days."
    )

    print("\n4) Min / max dt:")
    print(f"   min_dt = {df['dt'].min()}")
    print(f"   max_dt = {df['dt'].max()}")

    n_zones = int(df["zone_id"].nunique(dropna=True))
    print("\n5) Distinct zones (zone_id):")
    print(f"   {n_zones}")

    pub_rows = int(df["is_public_holiday"].fillna(False).astype(bool).sum())
    print("\n6) Public holiday zone-rows (is_public_holiday is True):")
    print(f"   {pub_rows}")

    school_rows = int(df["is_school_holiday"].fillna(False).astype(bool).sum())
    print("\n7) School holiday zone-rows (is_school_holiday is True):")
    print(f"   {school_rows}")

    by_day = df.drop_duplicates(subset=["dt"], keep="first")

    oa_total = int(by_day["openagenda_event_count"].sum())
    print("\n8) OpenAgenda event totals (distinct dt):")
    print(f"   Sum of openagenda_event_count: {oa_total}")

    sports_total = int(by_day["sports_event_count"].sum())
    print("\n9) Sports event totals (distinct dt):")
    print(f"   Sum of sports_event_count: {sports_total}")

    disrupt_days = int(by_day["transport_disruption_flag"].fillna(False).astype(bool).sum())
    print("\n10) Transport disruption days (distinct dt with flag True):")
    print(f"   {disrupt_days}")

    print("\n" + "=" * 70)
    print("END VALIDATION")
    print("=" * 70 + "\n")


def main() -> None:
    """Read silver tables, merge left on weather, validate, and write final outputs."""
    print("Reading silver inputs …")
    weather = read_silver_weather(WEATHER_PATH)
    holidays = read_silver_holidays(HOLIDAYS_PATH)
    school = read_silver_school_holidays(SCHOOL_HOLIDAYS_PATH)
    openagenda = read_silver_openagenda(OPENAGENDA_PATH)
    sports = read_silver_sports(SPORTS_PATH)
    transport = read_silver_transport(TRANSPORT_PATH)

    merged = merge_all_features(weather, holidays, school, openagenda, sports, transport)
    validate_merged_features(merged)

    FINAL_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(FINAL_PARQUET, index=False)
    print(f"Wrote parquet: {FINAL_PARQUET}")

    merged.head(50).to_csv(FINAL_SAMPLE_CSV, index=False)
    print(f"Wrote CSV sample (first 50 rows): {FINAL_SAMPLE_CSV}")


if __name__ == "__main__":
    main()
