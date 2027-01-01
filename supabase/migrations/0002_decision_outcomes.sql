-- Record matured forward outcomes for quantitative model decisions.
create table if not exists public.atlas5_decision_outcomes (
    decision_id bigint primary key references public.atlas5_decisions(id) on delete cascade,
    symbol text not null,
    timeframe text not null check (timeframe in ('1h','4h','1d')),
    decision_time timestamptz not null,
    entry_price double precision not null check (entry_price > 0),
    exit_price double precision not null check (exit_price > 0),
    actual_return double precision not null,
    realized_net_return double precision not null,
    actual_direction text not null check (actual_direction in ('UP','DOWN','FLAT')),
    predicted_action text not null check (predicted_action in ('LONG','SHORT','WAIT')),
    probability_long double precision not null check (probability_long between 0 and 1),
    probability_short double precision not null check (probability_short between 0 and 1),
    probability_wait double precision not null check (probability_wait between 0 and 1),
    brier_score double precision not null check (brier_score >= 0),
    was_directionally_correct boolean not null,
    model_id text not null,
    model_revision text not null,
    evaluated_at timestamptz not null default now()
);
create index if not exists atlas5_decision_outcomes_symbol_time_idx
    on public.atlas5_decision_outcomes (symbol, decision_time desc);
create index if not exists atlas5_decision_outcomes_model_time_idx
    on public.atlas5_decision_outcomes (model_id, model_revision, decision_time desc);
alter table public.atlas5_decision_outcomes enable row level security;
