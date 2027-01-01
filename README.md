# Atlas5

Atlas5 is an independent quantitative cryptocurrency research and paper-trading intelligence system.

## First milestone: trustworthy market data

The initial implementation establishes a reproducible data pipeline:

- Kraken public OHLCV ingestion (no exchange credentials and no trading).
- Closed-candle handling: Kraken's newest OHLC row is treated as incomplete and excluded.
- Strict candle validation and deterministic deduplication.
- Supabase persistence through the PostgREST API.
- GitHub Actions scheduled execution; no local scheduler.
- Explicit retention cleanup for old market candles and ingestion logs.
- Integration with the existing Atlas5 decision, trade, and learning ledgers. The ingestion foundation does not create duplicate prediction or trade tables.

## Architecture

`Kraken -> ingestion/validation -> Supabase market data -> research -> prediction -> evaluation -> paper trading`

The existing Atlas5 database already contains decision, trade, market-snapshot, engine-checkpoint, and learning tables. This milestone adds only `market_candles` and `ingestion_runs`; it preserves the existing schema and records.

The quantitative research and prediction layers will be developed only after data integrity is demonstrated. LLM-generated explanations will never substitute for calibrated statistical predictions.

## Configuration

Set these GitHub Actions repository secrets:

- `SUPABASE_URL`: URL of the dedicated Atlas5 Supabase project.
- `SUPABASE_SERVICE_ROLE_KEY`: service-role key for that same project. Never commit it or expose it to client-side code.

Optional repository variables:

- `ATLAS5_PAIRS`: comma-separated Kraken pair names; default `XBT/USD,ETH/USD`.
- `ATLAS5_INTERVALS`: comma-separated Kraken minute intervals; default `60,240,1440`.
- `ATLAS5_RETENTION_DAYS`: candle retention; default `730`.
- `ATLAS5_RUN_RETENTION_DAYS`: ingestion-run retention; default `90`.

The market-data migration is `supabase/migrations/0001_market_data_foundation.sql`. It is safe to apply to the existing Atlas5 project because it adds only the two ingestion tables and does not replace the existing decision/trade/learning schema.

## Run locally for development

Python 3.12+:

```bash
python -m pip install -e ".[dev]"
python -m atlas5.cli ingest
pytest
```

Local execution is for development and testing only. Scheduled production ingestion runs in GitHub Actions.

## Safety and scope

- Public Kraken market data only.
- No MEXC connection.
- No live trading, exchange keys, order placement, or automatic execution.
- No fixed indicator-based trading strategy.
- No claim of profitability.
- Retention applies only to the new market-data and ingestion-run tables; existing Atlas5 records are untouched.
