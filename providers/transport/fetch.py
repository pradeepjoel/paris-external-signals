"""
Build a daily **placeholder** transport disruption table for the MVP.

Real signals should come from open data (e.g. transport.data.gouv.fr, IDFM GTFS-RT).
Until then, every day gets neutral defaults so downstream merges stay stable.

Run from the project root (folder that contains `providers/`):

    python providers/transport/fetch.py
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

# providers/transport/fetch.py → project root is two levels up
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_START_DATE = date(2022, 1, 1)

SILVER_PARQUET = PROJECT_ROOT / "outputs" / "silver" / "transport_daily.parquet"
SILVER_SAMPLE_CSV = PROJECT_ROOT / "outputs" / "silver" / "transport_daily_sample.csv"

OUTPUT_COLUMNS = [
    "dt",
    "transport_disruption_flag",
    "transport_signal_count",
    "transport_source_status",
]

# MVP string stored on every row until a real connector exists.
PLACEHOLDER_STATUS = "placeholder_pending_open_data_integration"


def build_transport_daily(start: date, end: date) -> pd.DataFrame:
    """One row per calendar day with constant placeholder fields."""
    dti = pd.date_range(start=start, end=end, freq="D").normalize()
    df = pd.DataFrame(
        {
            "dt": dti,
            "transport_disruption_flag": False,
            "transport_signal_count": 0,
            "transport_source_status": PLACEHOLDER_STATUS,
        }
    )
    return df[OUTPUT_COLUMNS]


def validate_transport_daily(df: pd.DataFrame) -> None:
    """Log size, duplicate dates, nulls, and date span."""
    print("\n" + "=" * 60)
    print("VALIDATION: transport_daily")
    print("=" * 60)

    n = len(df)
    print(f"\n1) Row count: {n}")

    if df.empty:
        print("   (dataframe is empty — skipping further checks)")
        print("=" * 60 + "\n")
        return

    dup = int(df.duplicated(subset=["dt"]).sum())
    print("\n2) Duplicates on dt:")
    print(f"   duplicate rows: {dup}")
    if dup:
        print(df.loc[df.duplicated(subset=["dt"], keep=False), ["dt"]].head(20))

    print("\n3) Missing values per column:")
    for col in df.columns:
        print(f"   {col}: {int(df[col].isna().sum())}")

    print("\n4) Min / max dt:")
    print(f"   min_dt = {df['dt'].min()}")
    print(f"   max_dt = {df['dt'].max()}")

    print("\n" + "=" * 60)
    print("END VALIDATION")
    print("=" * 60 + "\n")


def main() -> None:
    """Build placeholder transport table, validate, write parquet + CSV sample."""
    end = date.today()
    silver_dir = SILVER_PARQUET.parent
    silver_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Building transport placeholder from {DATA_START_DATE} through {end} (inclusive) …"
    )

    df = build_transport_daily(DATA_START_DATE, end)
    validate_transport_daily(df)

    df.to_parquet(SILVER_PARQUET, index=False)
    print(f"Wrote parquet: {SILVER_PARQUET}")

    df.head(50).to_csv(SILVER_SAMPLE_CSV, index=False)
    print(f"Wrote CSV sample (first 50 rows): {SILVER_SAMPLE_CSV}")


if __name__ == "__main__":
    main()
