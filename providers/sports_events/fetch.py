"""
Read manually seeded major sports / TV signals for Paris and France-wide context,
aggregate to one row per calendar day, and write silver parquet + CSV sample.

This is an MVP **seed** table — replace with an official fixtures API when available.

Run from the project root (folder that contains `config/` and `providers/`):

    python providers/sports_events/fetch.py
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

# providers/sports_events/fetch.py → project root is two levels up
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_START_DATE = date(2022, 1, 1)
SEED_CSV = PROJECT_ROOT / "config" / "major_sports_events.csv"

SILVER_PARQUET = PROJECT_ROOT / "outputs" / "silver" / "sports_events_daily.parquet"
SILVER_SAMPLE_CSV = PROJECT_ROOT / "outputs" / "silver" / "sports_events_daily_sample.csv"

# Silver output columns (one row per calendar day from DATA_START_DATE through today)
OUTPUT_COLUMNS = [
    "dt",
    "sports_event_count",
    "football_event_count",
    "rugby_event_count",
    "tennis_event_count",
    "cycling_event_count",
    "tv_sport_event_count",
    "sports_high_impact_flag",
]

def read_seed_csv(path: Path) -> pd.DataFrame:
    """Load the manual seed file; raise if missing."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing seed CSV: {path}")
    df = pd.read_csv(path)
    expected = {"dt", "event_name", "event_type", "city", "impact_level", "source_note"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")
    return df


def filter_paris_or_france(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep rows useful for a Paris forecasting MVP:

    - `city` == Paris (case-insensitive strip), or
    - `city` == France for nationally relevant TV / broadcast placeholders.
    """
    city_norm = df["city"].astype(str).str.strip().str.casefold()
    mask = city_norm.isin({"paris", "france"})
    return df.loc[mask].copy()


def normalize_impact_high(series: pd.Series) -> pd.Series:
    """True when impact_level indicates high impact (case-insensitive)."""
    s = series.astype(str).str.strip().str.casefold()
    return s.eq("high")


def aggregate_daily(events: pd.DataFrame) -> pd.DataFrame:
    """
    From filtered event rows (one row per dated signal), compute per-day counts and a flag.

    Multiple rows on the same day increment the relevant counters.
    """
    if events.empty:
        return pd.DataFrame(columns=["dt"])

    work = events.copy()
    work["dt"] = pd.to_datetime(work["dt"], errors="coerce").dt.normalize()
    work = work.dropna(subset=["dt"])

    type_norm = work["event_type"].astype(str).str.strip().str.casefold()
    work["_type"] = type_norm
    work["_is_high"] = normalize_impact_high(work["impact_level"])

    def count_type(t: str) -> pd.Series:
        return (work["_type"] == t).astype(int)

    work["_football"] = count_type("football")
    work["_rugby"] = count_type("rugby")
    work["_tennis"] = count_type("tennis")
    work["_cycling"] = count_type("cycling")
    work["_tv"] = count_type("tv_sport")

    grouped = work.groupby("dt", as_index=False).agg(
        sports_event_count=("event_name", "size"),
        football_event_count=("_football", "sum"),
        rugby_event_count=("_rugby", "sum"),
        tennis_event_count=("_tennis", "sum"),
        cycling_event_count=("_cycling", "sum"),
        tv_sport_event_count=("_tv", "sum"),
        sports_high_impact_flag=("_is_high", "max"),
    )
    grouped["sports_high_impact_flag"] = grouped["sports_high_impact_flag"].fillna(False).astype(
        bool
    )
    # Integer counts
    for c in [
        "sports_event_count",
        "football_event_count",
        "rugby_event_count",
        "tennis_event_count",
        "cycling_event_count",
        "tv_sport_event_count",
    ]:
        grouped[c] = grouped[c].astype("int64")

    return grouped


def dense_daily_from_start(
    start: date,
    end: date,
    daily_sparse: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a complete daily index [start, end] and left-merge sparse event aggregates.

    Days without seed rows get zeros and `sports_high_impact_flag` == False.
    """
    full = pd.DataFrame({"dt": pd.date_range(start=start, end=end, freq="D")})
    full["dt"] = full["dt"].dt.normalize()

    if daily_sparse.empty:
        out = full.copy()
        out["sports_event_count"] = 0
        out["football_event_count"] = 0
        out["rugby_event_count"] = 0
        out["tennis_event_count"] = 0
        out["cycling_event_count"] = 0
        out["tv_sport_event_count"] = 0
        out["sports_high_impact_flag"] = False
        return out[OUTPUT_COLUMNS]

    merged = full.merge(daily_sparse, on="dt", how="left")
    merged["sports_event_count"] = merged["sports_event_count"].fillna(0).astype("int64")
    merged["football_event_count"] = merged["football_event_count"].fillna(0).astype("int64")
    merged["rugby_event_count"] = merged["rugby_event_count"].fillna(0).astype("int64")
    merged["tennis_event_count"] = merged["tennis_event_count"].fillna(0).astype("int64")
    merged["cycling_event_count"] = merged["cycling_event_count"].fillna(0).astype("int64")
    merged["tv_sport_event_count"] = merged["tv_sport_event_count"].fillna(0).astype("int64")
    merged["sports_high_impact_flag"] = merged["sports_high_impact_flag"].fillna(False).astype(
        bool
    )
    return merged[OUTPUT_COLUMNS]


def validate_sports_daily(df: pd.DataFrame, seed_filtered: pd.DataFrame) -> None:
    """Print row counts, duplicate dates, date span, counts by type, and high-impact days."""
    print("\n" + "=" * 60)
    print("VALIDATION: sports_events_daily")
    print("=" * 60)

    n = len(df)
    print(f"\n1) Row count (dense calendar): {n}")

    if df.empty:
        print("   (dataframe is empty — skipping further checks)")
        print("=" * 60 + "\n")
        return

    dup = int(df.duplicated(subset=["dt"]).sum())
    print("\n2) Duplicates on dt:")
    print(f"   duplicate rows: {dup}")
    if dup:
        print(df.loc[df.duplicated(subset=["dt"], keep=False), ["dt"]].head(20))

    print("\n3) Min / max dt:")
    print(f"   min_dt = {df['dt'].min()}")
    print(f"   max_dt = {df['dt'].max()}")

    print("\n4) Seed row count by event_type (after Paris/France filter, before aggregation):")
    if seed_filtered.empty:
        print("   (no seed rows)")
    else:
        vc = seed_filtered["event_type"].astype(str).str.strip().value_counts()
        for k, v in vc.items():
            print(f"   {k}: {int(v)}")

    print("\n5) Column totals over full dense range (sum of daily counts / high-impact days):")
    print(f"   sum(sports_event_count) = {int(df['sports_event_count'].sum())}")
    print(f"   sum(football_event_count) = {int(df['football_event_count'].sum())}")
    print(f"   sum(rugby_event_count) = {int(df['rugby_event_count'].sum())}")
    print(f"   sum(tennis_event_count) = {int(df['tennis_event_count'].sum())}")
    print(f"   sum(cycling_event_count) = {int(df['cycling_event_count'].sum())}")
    print(f"   sum(tv_sport_event_count) = {int(df['tv_sport_event_count'].sum())}")
    high_days = int(df["sports_high_impact_flag"].sum())
    print(f"   days with sports_high_impact_flag True: {high_days}")

    print("\n" + "=" * 60)
    print("END VALIDATION")
    print("=" * 60 + "\n")


def main() -> None:
    """Read seed CSV, filter, aggregate by day, write silver outputs."""
    end = date.today()
    silver_dir = SILVER_PARQUET.parent
    silver_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading seed file: {SEED_CSV}")
    raw = read_seed_csv(SEED_CSV)
    filtered = filter_paris_or_france(raw)
    # Do not aggregate future seed rows beyond `end`
    filtered = filtered.copy()
    filtered["dt"] = pd.to_datetime(filtered["dt"], errors="coerce").dt.normalize()
    filtered = filtered.dropna(subset=["dt"])
    filtered = filtered.loc[filtered["dt"].dt.date <= end]

    print(f"Seed rows after Paris/France filter and date clip: {len(filtered)}")

    daily_sparse = aggregate_daily(filtered)
    df = dense_daily_from_start(DATA_START_DATE, end, daily_sparse)

    validate_sports_daily(df, filtered)

    df.to_parquet(SILVER_PARQUET, index=False)
    print(f"Wrote parquet: {SILVER_PARQUET}")

    df.head(50).to_csv(SILVER_SAMPLE_CSV, index=False)
    print(f"Wrote CSV sample (first 50 rows): {SILVER_SAMPLE_CSV}")


if __name__ == "__main__":
    main()
