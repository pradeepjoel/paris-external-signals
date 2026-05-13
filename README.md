# Paris external signals

## Project goal

Build a **multi-source daily feature table** for Paris forecasting experiments: weather,
calendars, civic events, seeded sports signals, and a transport placeholder — aligned on
calendar day and merged onto a fixed set of **Paris zones** from Open-Meteo.

The MVP prioritizes **reproducible pipelines** (plain Python + Parquet) over perfect
coverage of every real-world signal.

## Data sources

| Source | Role |
|--------|------|
| **Open-Meteo** | Historical / forecast-style daily weather per zone (`providers/openmeteo/fetch.py`) |
| **France public holidays** | `holidays` package + weekend flag (`providers/holidays/fetch.py`) |
| **School holidays (academic Zone C)** | Manual calendar for Paris / Créteil / Versailles (`providers/school_holidays/fetch.py`) |
| **OpenAgenda** | Diocese Paris agenda events, aggregated to Paris daily counts (`providers/openagenda/fetch.py`) |
| **Sports seed CSV** | Curated major dates / placeholders (`config/major_sports_events.csv` → `providers/sports_events/fetch.py`) |
| **Transport** | Neutral placeholder until open data is wired (`providers/transport/fetch.py`) |

## Architecture

```text
providers/*/fetch.py  →  outputs/silver/*.parquet
                              ↓
              providers/merge_features.py  →  outputs/final/paris_daily_external_features.parquet
```

- **Silver**: one table per domain (normalized, daily where applicable).
- **Final**: a **single left-join stack** starting from weather (driver), so every zone-day
  is preserved.

## Final dataset grain

**One row = one Paris zone × one calendar day.**

Weather defines the keys (`dt`, `zone_id`, …). Calendar and city-wide signals are joined on
`dt` only and therefore **repeat across zones** for the same day.

## Current sources (MVP)

- Open-Meteo weather (multi-zone)
- France public holidays + `is_weekend`
- France school holidays **Zone C**
- OpenAgenda (Paris-filtered event aggregates)
- Sports seed events (manual CSV, daily counts + high-impact flag)
- Transport placeholder (`transport_source_status` explains integration state)

## Validation strategy

Each provider prints **counts, duplicate keys, nulls, and sensible ranges** where applicable.
`merge_features.py` repeats checks on the final table:

- Row count and duplicate `(dt, zone_id)`
- Missing values per column
- `dt` min/max and distinct zones
- Public / school holiday **zone-rows** (flags × zones)
- OpenAgenda and sports totals using **one row per distinct `dt`** (not multiplied by zones)
- Transport disruption days (distinct `dt` with `transport_disruption_flag`)

## Missing-data strategy

- **Left joins** from weather: every zone-day is kept.
- **Counts** (OpenAgenda, sports, transport signals): missing lookup → **0**.
- **Booleans** (sports high impact, transport disruption): missing → **False**.
- **Transport status string**: missing → **`no_record`** (distinct from the live placeholder
  string used when the transport silver file exists).
- **Holiday names**: remain null on non-holidays (same semantics as the silver holidays table).

## Output files

| Path | Description |
|------|-------------|
| `outputs/silver/weather_daily.parquet` | Weather per zone-day |
| `outputs/silver/holidays_daily.parquet` | Public holidays + weekend |
| `outputs/silver/school_holidays_daily.parquet` | School holidays Zone C |
| `outputs/silver/openagenda_daily.parquet` | OpenAgenda daily aggregates |
| `outputs/silver/sports_events_daily.parquet` | Sports seed daily aggregates |
| `outputs/silver/transport_daily.parquet` | Transport placeholder |
| `outputs/final/paris_daily_external_features.parquet` | **Merged feature matrix** |
| `outputs/**/*_sample.csv` | Small CSV samples for quick inspection |

Run order (from project root, the directory that contains `config/` and `providers/`):

```bash
python providers/openmeteo/fetch.py
python providers/holidays/fetch.py
python providers/school_holidays/fetch.py
python providers/openagenda/fetch.py
python providers/sports_events/fetch.py
python providers/transport/fetch.py
python providers/merge_features.py
```

## Future improvements

- **Official sports APIs** (fixtures, attendance, TV ratings proxies) to replace the CSV seed.
- **transport.data.gouv.fr** and operator GTFS / GTFS-RT for real disruption counts.
- **More OpenAgenda and Paris open-data feeds** (culture, mobility, sanitation, etc.).
- **Arrondissement-level** event assignment instead of city-wide aggregates.
- **Impact scoring** beyond binary high-impact flags.
- **dbt / DuckDB** layer for tests, documentation, and incremental modeling when the project
  outgrows flat scripts.
