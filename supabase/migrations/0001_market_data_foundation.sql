-- Atlas5 database foundation. Apply ONLY to the dedicated Atlas5 Supabase project.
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

-- Prediction ledger is deliberately model-agnostic. Predictions must be immutable
-- records of what was knowable at decision time; outcomes are attached separately.
create table if not exists public.predictions (
    id bigint generated always as identity primary key,
    model_name text not null,
    model_version text not null,
    pair text not null,
    horizon_minutes integer not null check (horizon_minutes > 0),
    issued_at timestamptz not null,
    reference_price double precision not null check (reference_price > 0),
    probability_up double precision not null check (probability_up between 0 and 1),
    probability_down double precision not null check (probability_down between 0 and 1),
    probability_flat double precision not null check (probability_flat between 0 and 1),
    expected_return double precision,
    downside_estimate double precision,
    decision text not null check (decision in ('LONG','SHORT','NO_TRADE')),
    evidence jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now(),
    check (abs(probability_up + probability_down + probability_flat - 1.0) < 0.000001)
);
create index if not exists predictions_pair_issued_idx
    on public.predictions (pair, issued_at desc);

create table if not exists public.prediction_outcomes (
    prediction_id bigint primary key references public.predictions(id) on delete cascade,
    evaluated_at timestamptz not null,
    horizon_price double precision not null check (horizon_price > 0),
    realized_return double precision not null,
    direction_correct boolean not null,
    outcome_metadata jsonb not null default '{}'::jsonb
);

-- Service-role-only ingestion is performed by GitHub Actions. No public access.
alter table public.market_candles enable row level security;
alter table public.ingestion_runs enable row level security;
alter table public.predictions enable row level security;
alter table public.prediction_outcomes enable row level security;
