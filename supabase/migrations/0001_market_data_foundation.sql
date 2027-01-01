-- Atlas5 market-data ingestion foundation.
-- The existing Atlas5 project already owns its decision, trade, and learning ledgers.
-- This migration adds only the missing market-data and ingestion-run tables.

create table if not exists public.market_candles (
    venue text not null check (venue = 'kraken'),
    pair text not null,
    interval_minutes integer not null check (interval_minutes in (1,5,15,30,60,240,1440,10080,21600)),
    open_time timestamptz not null,
    open double precision not null check (open > 0),
    high double precision not null check (high > 0),
    low double precision not null check (low > 0),
    close double precision not null check (close > 0),
    vwap double precision not null check (vwap > 0),
    volume double precision not null check (volume >= 0),
    trade_count bigint not null check (trade_count >= 0),
    ingested_at timestamptz not null default now(),
    primary key (venue, pair, interval_minutes, open_time),
    check (high >= greatest(open, close, low)),
    check (low <= least(open, close, high))
);

create index if not exists market_candles_pair_time_idx
    on public.market_candles (pair, open_time desc);

create table if not exists public.ingestion_runs (
    id bigint generated always as identity primary key,
    started_at timestamptz not null,
    finished_at timestamptz not null,
    status text not null check (status in ('success','partial','failed')),
    candles_upserted integer not null default 0 check (candles_upserted >= 0),
    error_summary text
);

create index if not exists ingestion_runs_started_idx
    on public.ingestion_runs (started_at desc);

-- GitHub Actions uses the service-role key. No anonymous/public access.
alter table public.market_candles enable row level security;
alter table public.ingestion_runs enable row level security;
