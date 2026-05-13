"""
Build a daily France *school* holiday calendar for **academic Zone C** (Paris, Créteil, Versailles).

This MVP uses a small, **manually maintained** list of inclusive date ranges. Each year the
Ministry of Education publishes the official calendar — update `ZONE_C_SCHOOL_PERIODS` when a
new school year is published:

    https://www.education.gouv.fr/calendrier-scolaire

Run from the project root (folder that contains `providers/`):

    python providers/school_holidays/fetch.py
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

# providers/school_holidays/fetch.py → project root is two levels up
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_START_DATE = date(2022, 1, 1)

SILVER_PARQUET = PROJECT_ROOT / "outputs" / "silver" / "school_holidays_daily.parquet"
SILVER_SAMPLE_CSV = PROJECT_ROOT / "outputs" / "silver" / "school_holidays_daily_sample.csv"

SCHOOL_ZONE = "C"

OUTPUT_COLUMNS = ["dt", "is_school_holiday", "school_holiday_name", "school_zone"]

# ---------------------------------------------------------------------------
# Manual Zone C periods: (start_date, end_date, short_label)
# All bounds are **inclusive** calendar days in France.
#
# Sources: calendrier scolaire officiel Zone C (académies Paris, Créteil, Versailles).
# Re-check end dates for summer vs. "rentrée" if you need hour-level precision.
# ---------------------------------------------------------------------------
ZONE_C_SCHOOL_PERIODS: list[tuple[date, date, str]] = [
    # --- Scholar year 2021-2022 (portion visible from 2022-01-01) ---
    (date(2022, 1, 1), date(2022, 1, 3), "vacances_noel"),
    (date(2022, 2, 5), date(2022, 2, 20), "vacances_hiver"),
    (date(2022, 4, 25), date(2022, 5, 11), "vacances_printemps"),
    (date(2022, 7, 7), date(2022, 8, 31), "vacances_ete"),
    # --- 2022-2023 ---
    (date(2022, 10, 22), date(2022, 11, 7), "vacances_toussaint"),
    (date(2022, 12, 17), date(2023, 1, 3), "vacances_noel"),
    (date(2023, 2, 4), date(2023, 2, 19), "vacances_hiver"),
    (date(2023, 4, 22), date(2023, 5, 9), "vacances_printemps"),
    (date(2023, 7, 8), date(2023, 9, 3), "vacances_ete"),
    # --- 2023-2024 ---
    (date(2023, 10, 21), date(2023, 11, 6), "vacances_toussaint"),
    (date(2023, 12, 23), date(2024, 1, 7), "vacances_noel"),
    (date(2024, 2, 10), date(2024, 2, 25), "vacances_hiver"),
    (date(2024, 4, 20), date(2024, 5, 6), "vacances_printemps"),
    (date(2024, 7, 6), date(2024, 9, 1), "vacances_ete"),
    # --- 2024-2025 ---
    (date(2024, 10, 19), date(2024, 11, 4), "vacances_toussaint"),
    (date(2024, 12, 21), date(2025, 1, 6), "vacances_noel"),
    (date(2025, 2, 8), date(2025, 2, 24), "vacances_hiver"),
    (date(2025, 4, 19), date(2025, 5, 5), "vacances_printemps"),
    (date(2025, 7, 5), date(2025, 9, 1), "vacances_ete"),
    # --- 2025-2026 (extend when ministry publishes beyond) ---
    (date(2025, 10, 18), date(2025, 11, 3), "vacances_toussaint"),
    (date(2025, 12, 20), date(2026, 1, 5), "vacances_noel"),
    (date(2026, 2, 7), date(2026, 2, 22), "vacances_hiver"),
    (date(2026, 4, 18), date(2026, 5, 4), "vacances_printemps"),
    (date(2026, 7, 4), date(2026, 8, 31), "vacances_ete"),
    # --- 2026-2027 (stub: update from ministry when available) ---
    (date(2026, 10, 17), date(2026, 11, 2), "vacances_toussaint"),
    (date(2026, 12, 19), date(2027, 1, 4), "vacances_noel"),
]


def date_range_inclusive(start: date, end: date) -> pd.DatetimeIndex:
    """Every calendar day from `start` through `end`, inclusive, at midnight."""
    if end < start:
        raise ValueError(f"end ({end}) must be on or after start ({start})")
    return pd.date_range(start=start, end=end, freq="D")


def lookup_school_holiday(day: date) -> tuple[bool, object]:
    """
    Return (is_holiday, name) for a single calendar day.

    `name` is pandas.NA when the day is a normal school day (for parquet/CSV null semantics).
    If a day accidentally falls in two ranges, the **first matching** period in the list wins
    (should not happen if the manual table is consistent).
    """
    for start, end, label in ZONE_C_SCHOOL_PERIODS:
        if start <= day <= end:
            return True, label
    return False, pd.NA


def build_school_holidays_daily(start: date, end: date) -> pd.DataFrame:
    """One row per day from `start` through `end` with Zone C flags and names."""
    dti = date_range_inclusive(start, end)
    rows: list[dict] = []
    for ts in dti:
        d = ts.date()
        is_hol, name = lookup_school_holiday(d)
        rows.append(
            {
                "dt": ts.normalize(),
                "is_school_holiday": bool(is_hol),
                "school_holiday_name": name,
                "school_zone": SCHOOL_ZONE,
            }
        )
    df = pd.DataFrame(rows)
    return df[OUTPUT_COLUMNS]


def validate_school_holidays_daily(df: pd.DataFrame) -> None:
    """Log row count, duplicate dates, nulls, and how many school-holiday days fall in each year."""
    print("\n" + "=" * 60)
    print("VALIDATION: school_holidays_daily (Zone C)")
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
        "   (Note: `school_holiday_name` is null on most days — only vacation days carry a label.)"
    )

    print("\n4) School holiday day count per calendar year (rows where is_school_holiday is True):")
    hol = df.loc[df["is_school_holiday"]]
    if hol.empty:
        print("   (no school holidays in range — unexpected)")
    else:
        counts = hol["dt"].dt.year.value_counts().sort_index()
        for year, cnt in counts.items():
            print(f"   {int(year)}: {int(cnt)} day(s)")

    print("\n" + "=" * 60)
    print("END VALIDATION")
    print("=" * 60 + "\n")


def main() -> None:
    """Build the daily Zone C table, validate, write parquet + CSV sample."""
    end = date.today()
    silver_dir = SILVER_PARQUET.parent
    silver_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Building France school holiday features (Zone {SCHOOL_ZONE}) "
        f"from {DATA_START_DATE} through {end} (inclusive) …"
    )

    df = build_school_holidays_daily(DATA_START_DATE, end)
    validate_school_holidays_daily(df)

    df.to_parquet(SILVER_PARQUET, index=False)
    print(f"Wrote parquet: {SILVER_PARQUET}")

    df.head(50).to_csv(SILVER_SAMPLE_CSV, index=False)
    print(f"Wrote CSV sample (first 50 rows): {SILVER_SAMPLE_CSV}")


if __name__ == "__main__":
    main()
