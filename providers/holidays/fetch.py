"""
Build a daily France public-holiday calendar for forecasting features.

Uses the `holidays` package (official public holidays) plus weekend flags.

Run from the project root (folder that contains `providers/`):

    python providers/holidays/fetch.py
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import holidays
import pandas as pd

# Same layout as other providers: providers/holidays/fetch.py → project root is two levels up
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# First calendar day we include (inclusive)
DATA_START_DATE = date(2022, 1, 1)

# Silver output paths
SILVER_PARQUET = PROJECT_ROOT / "outputs" / "silver" / "holidays_daily.parquet"
SILVER_SAMPLE_CSV = PROJECT_ROOT / "outputs" / "silver" / "holidays_daily_sample.csv"

# Column order for the output table
OUTPUT_COLUMNS = ["dt", "is_public_holiday", "holiday_name", "is_weekend"]


def date_range_inclusive(start: date, end: date) -> pd.DatetimeIndex:
    """
    Return every calendar day from `start` through `end`, inclusive, as midnight timestamps.

    We use pandas so `dt` lines up with typical time-series joins in downstream pipelines.
    """
    if end < start:
        raise ValueError(f"end ({end}) must be on or after start ({start})")
    return pd.date_range(start=start, end=end, freq="D")


def build_france_public_holidays(years: range) -> holidays.HolidayBase:
    """
    Create a France holiday lookup object for the given years.

    The `holidays` library encodes national rules (e.g. Easter-based holidays) per country.
    """
    return holidays.France(years=years)


def years_spanning(start: date, end: date) -> range:
    """All calendar years that touch the inclusive [start, end] window (for the holidays object)."""
    return range(start.year, end.year + 1)


def build_holidays_daily_dataframe(start: date, end: date) -> pd.DataFrame:
    """
    One row per day with public-holiday flags, optional holiday name, and weekend flag.

    - `is_public_holiday`: True if the day is an official France public holiday.
    - `holiday_name`: localized name from the library, or pandas NA when not a holiday.
    - `is_weekend`: True for Saturday/Sunday (independent of public holidays).
    """
    fr_holidays = build_france_public_holidays(years_spanning(start, end))
    dti = date_range_inclusive(start, end)

    rows: list[dict] = []
    # Iterate each day; convert Timestamp to date for `holidays` membership checks
    for ts in dti:
        d = ts.date()
        is_hol = d in fr_holidays
        raw_name = fr_holidays.get(d)
        # Requirement: holiday_name should be null when not a holiday → use pandas NA
        if is_hol and raw_name is not None:
            name = raw_name
        else:
            name = pd.NA
        # Monday=0 … Friday=4, Saturday=5, Sunday=6
        weekday = ts.weekday()
        is_wknd = weekday >= 5

        rows.append(
            {
                "dt": ts.normalize(),
                "is_public_holiday": bool(is_hol),
                "holiday_name": name,
                "is_weekend": bool(is_wknd),
            }
        )

    df = pd.DataFrame(rows)
    return df[OUTPUT_COLUMNS]


def validate_holidays_daily(df: pd.DataFrame) -> None:
    """
    Print validation checks: size, duplicate dates, nulls, and holidays per year.

    Does not raise on soft issues; logs facts so you can eyeball the calendar in logs/CI.
    """
    print("\n" + "=" * 60)
    print("VALIDATION: holidays_daily")
    print("=" * 60)

    n = len(df)
    print(f"\n1) Row count: {n}")

    if df.empty:
        print("   (dataframe is empty — skipping further checks)")
        print("=" * 60 + "\n")
        return

    dup_count = int(df.duplicated(subset=["dt"]).sum())
    print("\n2) Duplicates on dt:")
    print(f"   duplicate rows: {dup_count}")
    if dup_count:
        print(df.loc[df.duplicated(subset=["dt"], keep=False), ["dt"]].head(20))

    print("\n3) Missing values per column:")
    for col in df.columns:
        missing = int(df[col].isna().sum())
        print(f"   {col}: {missing}")
    print(
        "   (Note: `holiday_name` is expected to be null on most days — only holidays have names.)"
    )

    print("\n4) Public holiday count per year:")
    hol = df.loc[df["is_public_holiday"]]
    if hol.empty:
        print("   (no public holidays flagged — unexpected for France)")
    else:
        counts = hol["dt"].dt.year.value_counts().sort_index()
        for year, cnt in counts.items():
            print(f"   {int(year)}: {int(cnt)} holiday day(s)")

    print("\n" + "=" * 60)
    print("END VALIDATION")
    print("=" * 60 + "\n")


def main() -> None:
    """Build the daily calendar, validate it, and write silver parquet + CSV sample."""
    end = date.today()
    silver_dir = SILVER_PARQUET.parent
    silver_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building France holiday calendar from {DATA_START_DATE} through {end} (inclusive) …")

    df = build_holidays_daily_dataframe(DATA_START_DATE, end)
    validate_holidays_daily(df)

    df.to_parquet(SILVER_PARQUET, index=False)
    print(f"Wrote parquet: {SILVER_PARQUET}")

    df.head(50).to_csv(SILVER_SAMPLE_CSV, index=False)
    print(f"Wrote CSV sample (first 50 rows): {SILVER_SAMPLE_CSV}")


if __name__ == "__main__":
    main()
