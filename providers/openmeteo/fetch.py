"""
Fetch daily weather from Open-Meteo (historical forecast API) for all Paris zones,
save raw JSON, normalize to a single table, validate, and write silver outputs.

Run from the project root (the folder that contains `config/` and `providers/`):

    python providers/openmeteo/fetch.py
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pandas as pd
import requests

# Project root = parents[2] because this file lives at providers/openmeteo/fetch.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.zones import ZONES  # noqa: E402

# Open-Meteo historical forecast endpoint (same host/path as the user's example URL)
OPEN_METEO_BASE_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

# Fixed start of the pull window
DATA_START_DATE = date(2022, 1, 1)

# Daily variables we request (order matches the example; used in URL and validation)
DAILY_FEATURES = ["rain_sum", "wind_speed_10m_max", "temperature_2m_mean"]

# Column order for the normalized silver table (matches the project spec)
SILVER_COLUMNS = [
    "dt",
    "zone_id",
    "zone_name",
    "latitude",
    "longitude",
    "temperature_2m_mean",
    "rain_sum",
    "wind_speed_10m_max",
]


def build_open_meteo_url(
    latitude: float,
    longitude: float,
    start_date: date,
    end_date: date,
    daily_features: list[str],
    timezone: str = "auto",
) -> str:
    """
    Build a full Open-Meteo API URL from parameters (no single hardcoded URL string).

    The API expects `daily` as a comma-separated list of variable names.
    """
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": ",".join(daily_features),
        "timezone": timezone,
    }
    query = urlencode(params)
    return f"{OPEN_METEO_BASE_URL}?{query}"


def fetch_json(url: str) -> dict[str, Any]:
    """Download JSON from a URL and return it as a Python dict."""
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    return response.json()


def save_raw_json(path: Path, payload: dict[str, Any]) -> None:
    """Write the API response to disk as pretty-printed JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def normalize_zone_payload(
    payload: dict[str, Any],
    zone_id: str,
    zone_name: str,
    latitude: float,
    longitude: float,
) -> pd.DataFrame:
    """
    Turn one API JSON response into a tidy daily dataframe with one row per date.

    Open-Meteo nests arrays under `daily` (e.g. `time`, `rain_sum`, ...).
    """
    daily = payload.get("daily") or {}
    times = daily.get("time") or []

    rows: list[dict[str, Any]] = []
    n = len(times)
    for i in range(n):
        row = {
            "dt": times[i],
            "zone_id": zone_id,
            "zone_name": zone_name,
            "latitude": latitude,
            "longitude": longitude,
            "temperature_2m_mean": _safe_index(daily, "temperature_2m_mean", i),
            "rain_sum": _safe_index(daily, "rain_sum", i),
            "wind_speed_10m_max": _safe_index(daily, "wind_speed_10m_max", i),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        df["dt"] = pd.to_datetime(df["dt"])
    return df


def _safe_index(daily: dict[str, Any], key: str, index: int) -> Any:
    """Return daily[key][index] if present, else None."""
    series = daily.get(key)
    if series is None or index >= len(series):
        return None
    return series[index]


def validate_weather_daily(df: pd.DataFrame) -> None:
    """
    Print validation checks: row count, date range, duplicates, nulls, and sanity bounds.

    This does not stop the pipeline; it only logs what it finds.
    """
    print("\n" + "=" * 60)
    print("VALIDATION: combined weather_daily")
    print("=" * 60)

    n = len(df)
    print(f"\n1) Row count: {n}")

    if df.empty:
        print("   (dataframe is empty — skipping further checks)")
        return

    print("\n2) Min / max dt:")
    print(f"   min_dt = {df['dt'].min()}")
    print(f"   max_dt = {df['dt'].max()}")

    dup_mask = df.duplicated(subset=["dt", "zone_id"], keep=False)
    dup_count = int(dup_mask.sum())
    print("\n3) Duplicates on (dt, zone_id):")
    print(f"   duplicate rows (including both sides of a pair): {dup_count}")
    if dup_count:
        print(df.loc[dup_mask, ["dt", "zone_id"]].sort_values(["dt", "zone_id"]).head(20))

    print("\n4) Missing values per column:")
    for col in df.columns:
        missing = int(df[col].isna().sum())
        print(f"   {col}: {missing}")

    print("\n5) Impossible / suspicious values (rule-based):")
    _print_rule_violations(df, "rain_sum", df["rain_sum"] < 0, "rain_sum < 0")
    _print_rule_violations(
        df,
        "temperature_2m_mean",
        (df["temperature_2m_mean"] < -20) | (df["temperature_2m_mean"] > 45),
        "temperature_2m_mean outside [-20, 45]",
    )
    _print_rule_violations(
        df,
        "wind_speed_10m_max",
        df["wind_speed_10m_max"] < 0,
        "wind_speed_10m_max < 0",
    )

    print("\n" + "=" * 60)
    print("END VALIDATION")
    print("=" * 60 + "\n")


def _print_rule_violations(
    df: pd.DataFrame,
    column: str,
    condition: pd.Series,
    description: str,
) -> None:
    """Count rows where `condition` is True (ignoring NaNs in the condition)."""
    if column not in df.columns:
        print(f"   [{description}] column '{column}' missing — skip")
        return
    bad = condition.fillna(False)
    count = int(bad.sum())
    print(f"   {description}: {count} row(s)")
    if count:
        sample = df.loc[bad, ["dt", "zone_id", column]].head(10)
        print(sample.to_string(index=False))


def main() -> None:
    """Orchestrate fetch → raw JSON → normalize → validate → silver files."""
    end_date = date.today()
    raw_dir = PROJECT_ROOT / "outputs" / "raw"
    silver_dir = PROJECT_ROOT / "outputs" / "silver"
    silver_dir.mkdir(parents=True, exist_ok=True)

    all_frames: list[pd.DataFrame] = []

    for zone in ZONES:
        zone_id = zone["zone_id"]
        zone_name = zone["zone_name"]
        lat = zone["latitude"]
        lon = zone["longitude"]

        url = build_open_meteo_url(
            latitude=lat,
            longitude=lon,
            start_date=DATA_START_DATE,
            end_date=end_date,
            daily_features=DAILY_FEATURES,
            timezone="auto",
        )

        print(f"Fetching {zone_id} ({zone_name}) …")
        print(f"  URL: {url}")

        payload = fetch_json(url)

        raw_path = raw_dir / f"openmeteo_{zone_id}.json"
        save_raw_json(raw_path, payload)
        print(f"  Saved raw JSON: {raw_path}")

        zone_df = normalize_zone_payload(
            payload,
            zone_id=zone_id,
            zone_name=zone_name,
            latitude=lat,
            longitude=lon,
        )
        all_frames.append(zone_df)

    combined = pd.concat(all_frames, ignore_index=True)
    combined = combined[SILVER_COLUMNS]
    combined = combined.sort_values(["zone_id", "dt"]).reset_index(drop=True)

    validate_weather_daily(combined)

    parquet_path = silver_dir / "weather_daily.parquet"
    combined.to_parquet(parquet_path, index=False)
    print(f"Wrote parquet: {parquet_path}")

    sample_path = silver_dir / "weather_daily_sample.csv"
    combined.head(50).to_csv(sample_path, index=False)
    print(f"Wrote CSV sample (first 50 rows): {sample_path}")


if __name__ == "__main__":
    main()
