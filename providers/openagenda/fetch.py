"""
Fetch OpenAgenda events for the Diocese de Paris agenda, normalize rows,
aggregate daily features (Paris-only MVP), and write raw JSON + silver parquet/CSV.

Run from the project root (the folder that contains `config/` and `providers/`):

    python providers/openagenda/fetch.py

Dependencies: requests, pandas (pyarrow recommended for parquet), standard library.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
# This file lives at providers/openagenda/fetch.py → project root is two levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# OpenAgenda REST endpoints (slug is visible in the public agenda URL).
AGENDA_SLUG = "dioceseparis"
EVENTS_API_URL = f"https://openagenda.com/api/agendas/slug/{AGENDA_SLUG}/events"
AGENDA_META_URL = f"https://openagenda.com/api/agendas/slug/{AGENDA_SLUG}"

# Fixed lower bound for the timing filter (inclusive).
DATA_START_DATE = date(2022, 1, 1)

# Page size supported by the API (keep at 100 per requirements).
PAGE_SIZE = 100

# Silver schema: column order matches the project spec.
SILVER_EVENT_COLUMNS = [
    "event_uid",
    "title",
    "description",
    "begin_dt",
    "end_dt",
    "event_date",
    "location_name",
    "city",
    "latitude",
    "longitude",
    "agenda_title",
    "event_type_ids",
    "category_ids",
    "slug",
]

# Output locations (under the project root).
RAW_JSON_PATH = PROJECT_ROOT / "outputs" / "raw" / "openagenda_dioceseparis_raw.json"
EVENTS_PARQUET_PATH = PROJECT_ROOT / "outputs" / "silver" / "openagenda_events.parquet"
DAILY_PARQUET_PATH = PROJECT_ROOT / "outputs" / "silver" / "openagenda_daily.parquet"
EVENTS_SAMPLE_CSV_PATH = PROJECT_ROOT / "outputs" / "silver" / "openagenda_events_sample.csv"
DAILY_SAMPLE_CSV_PATH = PROJECT_ROOT / "outputs" / "silver" / "openagenda_daily_sample.csv"

# Simple keyword rules for MVP classification (title only, case-insensitive).
CONCERT_KEYWORDS = ("concert", "musique", "mozart", "orgue")
CONFERENCE_KEYWORDS = ("conférence", "table ronde", "rencontre", "débat")


# ----------------------------------------------------------------------
# HTTP helpers
# ----------------------------------------------------------------------
def fetch_json(url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """GET JSON and raise if the status is not 2xx."""
    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()
    return response.json()


def fetch_agenda_title() -> str | None:
    """Load the human-readable agenda title once (e.g. 'Diocèse de Paris')."""
    try:
        meta = fetch_json(AGENDA_META_URL)
        return meta.get("title")
    except requests.RequestException as exc:
        print(f"Warning: could not fetch agenda metadata ({exc}); agenda_title will be null.")
        return None


def fetch_all_events(start: date, end: date) -> tuple[list[dict[str, Any]], int | None]:
    """
    Paginate through `/events` using `offset` until all rows are retrieved.

    The API returns `total` (total matching events) and `events` (current page).
    We use `size=100` and increase `offset` by the number of rows received.
    """
    base_params: dict[str, Any] = {
        "size": PAGE_SIZE,
        "timings[gte]": start.isoformat(),
        "timings[lte]": end.isoformat(),
        "timings[timezone]": "Europe/Paris",
    }

    all_events: list[dict[str, Any]] = []
    api_total: int | None = None
    offset = 0

    while True:
        params = {**base_params, "offset": offset}
        payload = fetch_json(EVENTS_API_URL, params=params)

        if api_total is None:
            api_total = payload.get("total")
            if isinstance(api_total, str) and api_total.isdigit():
                api_total = int(api_total)

        batch = payload.get("events") or []
        if not batch:
            break

        all_events.extend(batch)
        offset += len(batch)

        # Stop when we have everything, or the last page was short.
        if api_total is not None and offset >= api_total:
            break
        if len(batch) < PAGE_SIZE:
            break

    return all_events, api_total


def save_raw_json(path: Path, payload: dict[str, Any]) -> None:
    """Pretty-print JSON to disk (UTF-8)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


# ----------------------------------------------------------------------
# Normalization
# ----------------------------------------------------------------------
def pick_localized_text(field: Any, prefer: str = "fr") -> str | None:
    """
    OpenAgenda often returns translations as a dict (`{'fr': '...', 'en': '...'}`).
    Prefer French (`fr`), then fall back to any available language.
    """
    if field is None:
        return None
    if isinstance(field, str):
        return field.strip() or None
    if isinstance(field, dict):
        if prefer in field and field[prefer]:
            return str(field[prefer]).strip()
        for _lang, val in field.items():
            if val:
                return str(val).strip()
        return None
    return str(field).strip() or None


def parse_iso_datetime(value: Any) -> pd.Timestamp | None:
    """Parse API ISO timestamps into pandas timestamps (nullable)."""
    if value is None or value == "":
        return None
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(ts):
        return None
    return ts


def pick_timing_bounds(event: dict[str, Any]) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """
    Choose begin/end from the timing blocks OpenAgenda exposes.

    Priority: `firstTiming` (first occurrence in range), then `nextTiming`, then `lastTiming`.
    """
    for key in ("firstTiming", "nextTiming", "lastTiming"):
        block = event.get(key)
        if isinstance(block, dict):
            begin = parse_iso_datetime(block.get("begin"))
            end = parse_iso_datetime(block.get("end"))
            if begin is not None or end is not None:
                return begin, end
    return None, None


def normalize_events(events: list[dict[str, Any]], agenda_title: str | None) -> pd.DataFrame:
    """Turn raw event dicts into a flat dataframe with the silver columns."""
    rows: list[dict[str, Any]] = []

    for event in events:
        uid = event.get("uid")
        begin_dt, end_dt = pick_timing_bounds(event)

        # Calendar date in Europe/Paris (for grouping / daily features).
        event_date: date | None = None
        if begin_dt is not None:
            event_date = begin_dt.tz_convert("Europe/Paris").date()

        loc = event.get("location") if isinstance(event.get("location"), dict) else {}

        event_types = event.get("types-devenement")
        if not isinstance(event_types, list):
            event_types = []

        categories = event.get("categories")
        if not isinstance(categories, list):
            categories = []

        rows.append(
            {
                "event_uid": uid,
                "title": pick_localized_text(event.get("title")),
                "description": pick_localized_text(event.get("description")),
                "begin_dt": begin_dt,
                "end_dt": end_dt,
                "event_date": event_date,
                "location_name": loc.get("name"),
                "city": loc.get("city"),
                "latitude": loc.get("latitude"),
                "longitude": loc.get("longitude"),
                "agenda_title": agenda_title,
                "event_type_ids": event_types,
                "category_ids": categories,
                "slug": event.get("slug"),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        # Keep a stable schema even when the API returns zero rows (easier downstream).
        return pd.DataFrame(columns=SILVER_EVENT_COLUMNS)

    # Enforce stable column order (missing columns would raise KeyError — good for debugging).
    return df[SILVER_EVENT_COLUMNS]


def classify_title(title: str | None) -> tuple[bool, bool]:
    """
    Return (is_concert, is_conference) using simple substring rules on the title.

    Matching is case-insensitive. Accented French characters are preserved because
    Python's `str.lower()` handles them as expected.
    """
    if not title:
        return False, False
    t = title.lower()
    is_concert = any(k in t for k in CONCERT_KEYWORDS)
    is_conference = any(k in t for k in CONFERENCE_KEYWORDS)
    return is_concert, is_conference


def build_daily_features(paris_only: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate Paris-only events to one row per calendar day.

    Columns:
      - dt
      - openagenda_event_count
      - openagenda_unique_location_count
      - openagenda_concert_count
      - openagenda_conference_count
    """
    if paris_only.empty:
        return pd.DataFrame(
            columns=[
                "dt",
                "openagenda_event_count",
                "openagenda_unique_location_count",
                "openagenda_concert_count",
                "openagenda_conference_count",
            ]
        )

    working = paris_only.copy()
    working["dt"] = pd.to_datetime(working["event_date"])

    concert_flags = []
    conference_flags = []
    for title in working["title"]:
        c, cf = classify_title(title if pd.notna(title) else None)
        concert_flags.append(c)
        conference_flags.append(cf)
    working["_is_concert"] = concert_flags
    working["_is_conference"] = conference_flags

    # Build a lightweight location key so distinct venues do not collapse when the name repeats.
    working["_loc_key"] = (
        working["location_name"].astype(str)
        + "|"
        + working["latitude"].astype(str)
        + "|"
        + working["longitude"].astype(str)
    )

    grouped = working.groupby("dt", sort=True).agg(
        openagenda_event_count=("event_uid", "count"),
        openagenda_unique_location_count=("_loc_key", "nunique"),
        openagenda_concert_count=("_is_concert", "sum"),
        openagenda_conference_count=("_is_conference", "sum"),
    )
    grouped = grouped.reset_index()
    return grouped


# ----------------------------------------------------------------------
# Validation logging
# ----------------------------------------------------------------------
def log_validation(
    api_total: int | None,
    normalized: pd.DataFrame,
    paris_only: pd.DataFrame,
    daily: pd.DataFrame,
) -> None:
    """Print summary checks required by the MVP (counts, dates, duplicates, nulls)."""
    print("\n" + "=" * 70)
    print("VALIDATION: OpenAgenda Diocese Paris pipeline")
    print("=" * 70)

    print("\n1) Raw total from API (`total` field on the first response page):")
    print(f"   api_total = {api_total}")

    print("\n2) Normalized row count (all events returned by pagination):")
    print(f"   normalized_rows = {len(normalized)}")

    print("\n3) Paris-only row count (`city == 'Paris'`, MVP filter):")
    print(f"   paris_rows = {len(paris_only)}")

    print("\n4) Min / max `event_date` (Paris-only, non-null):")
    if paris_only.empty or paris_only["event_date"].isna().all():
        print("   (no Paris rows or all event_date values missing)")
    else:
        dates = paris_only["event_date"].dropna()
        print(f"   min_event_date = {dates.min()}")
        print(f"   max_event_date = {dates.max()}")

    print("\n5) Duplicates by `event_uid` (normalized table, before Paris filter):")
    if normalized.empty:
        print("   (empty normalized dataframe)")
    else:
        dup_mask = normalized.duplicated(subset=["event_uid"], keep=False)
        dup_rows = int(dup_mask.sum())
        dup_ids = normalized.loc[dup_mask, "event_uid"].nunique()
        print(f"   rows involved in duplicate uid groups: {dup_rows}")
        print(f"   distinct uids that appear more than once: {dup_ids}")
        if dup_rows:
            sample = (
                normalized.loc[dup_mask, ["event_uid", "title", "event_date"]]
                .sort_values("event_uid")
                .head(15)
            )
            print(sample.to_string(index=False))

    print("\n6) Missing values per column (Paris-only silver export):")
    if paris_only.empty:
        print("   (empty Paris dataframe — all counts zero)")
    else:
        for col in SILVER_EVENT_COLUMNS:
            if col not in paris_only.columns:
                continue
            missing = int(paris_only[col].isna().sum())
            print(f"   {col}: {missing}")

    print("\n7) Daily aggregated row count:")
    print(f"   daily_rows = {len(daily)}")

    print("\n" + "=" * 70)
    print("END VALIDATION")
    print("=" * 70 + "\n")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> None:
    """Download → raw JSON → normalize → Paris filter → daily features → parquet + CSV samples."""
    end_date = date.today()

    print(f"Fetching OpenAgenda events from {DATA_START_DATE} through {end_date} (inclusive bounds) …")
    print(f"Endpoint: {EVENTS_API_URL}")

    agenda_title = fetch_agenda_title()
    if agenda_title:
        print(f"Agenda title: {agenda_title}")

    events, api_total = fetch_all_events(DATA_START_DATE, end_date)
    print(f"Downloaded {len(events)} event record(s). API reports total={api_total}.")

    # If pagination ever fails silently, warn when counts diverge.
    if api_total is not None and len(events) != api_total:
        print(
            f"Warning: fetched_count ({len(events)}) != api_total ({api_total}). "
            "Check API parameters or pagination logic."
        )

    raw_payload: dict[str, Any] = {
        "source": EVENTS_API_URL,
        "agenda_slug": AGENDA_SLUG,
        "timings_gte": DATA_START_DATE.isoformat(),
        "timings_lte": end_date.isoformat(),
        "timings_timezone": "Europe/Paris",
        "api_total": api_total,
        "fetched_count": len(events),
        "events": events,
    }
    save_raw_json(RAW_JSON_PATH, raw_payload)
    print(f"Wrote raw JSON: {RAW_JSON_PATH}")

    normalized = normalize_events(events, agenda_title=agenda_title)

    # Paris-only MVP filter for silver outputs.
    paris_mask = normalized["city"].astype(str).str.strip().eq("Paris")
    paris_only = normalized.loc[paris_mask].copy()

    # The API may still attach an early `firstTiming` for recurring series; clip silver to the
    # requested calendar window so `event_date` aligns with 2022-01-01 … today.
    if not paris_only.empty:
        in_window = (
            paris_only["event_date"].notna()
            & (paris_only["event_date"] >= DATA_START_DATE)
            & (paris_only["event_date"] <= end_date)
        )
        paris_only = paris_only.loc[in_window].copy()

    daily = build_daily_features(paris_only)

    log_validation(api_total=api_total, normalized=normalized, paris_only=paris_only, daily=daily)

    silver_dir = EVENTS_PARQUET_PATH.parent
    silver_dir.mkdir(parents=True, exist_ok=True)

    paris_only.to_parquet(EVENTS_PARQUET_PATH, index=False)
    print(f"Wrote parquet: {EVENTS_PARQUET_PATH}")

    daily.to_parquet(DAILY_PARQUET_PATH, index=False)
    print(f"Wrote parquet: {DAILY_PARQUET_PATH}")

    paris_only.head(50).to_csv(EVENTS_SAMPLE_CSV_PATH, index=False)
    print(f"Wrote CSV sample: {EVENTS_SAMPLE_CSV_PATH}")

    daily.head(50).to_csv(DAILY_SAMPLE_CSV_PATH, index=False)
    print(f"Wrote CSV sample: {DAILY_SAMPLE_CSV_PATH}")


if __name__ == "__main__":
    main()
