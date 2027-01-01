-- Persistent, isolated paper-trading lifecycle. No exchange execution.
create table if not exists public.atlas5_paper_positions (
 id uuid primary key default gen_random_uuid(),
 position_key text not null unique,
 symbol text not null,
 venue text not null default 'kraken',
 timeframe text not null default '4h' check (timeframe='4h'),
 side text not null check (side in ('LONG','SHORT')),
 status text not null default 'OPEN' check (status in ('OPEN','PARTIAL','CLOSED','CANCELLED')),
 entry_price double precision not null check (entry_price > 0),
 initial_stop double precision not null check (initial_stop > 0),
 current_stop double precision not null check (current_stop > 0),
 target1 double precision not null check (target1 > 0),
 target2 double precision,
 remaining_fraction double precision not null default 1 check (remaining_fraction >= 0 and remaining_fraction <= 1),
 partial_taken boolean not null default false,
 peak_price double precision,
 last_managed_bar timestamptz,
 opened_at timestamptz not null,
 closed_at timestamptz,
 exit_price double precision,
 realised_net_return double precision not null default 0,
 unrealised_net_return double precision not null default 0,
 decision_id bigint references public.atlas5_decisions(id),
 model_revision text not null,
 plan jsonb not null default '{}'::jsonb,
 state jsonb not null default '{}'::jsonb,
 created_at timestamptz not null default now(),
 updated_at timestamptz not null default now()
);
create index if not exists atlas5_paper_positions_status_symbol_idx on public.atlas5_paper_positions(status,symbol,opened_at desc);
create index if not exists atlas5_paper_positions_opened_idx on public.atlas5_paper_positions(opened_at desc);
alter table public.atlas5_paper_positions enable row level security;
create table if not exists public.atlas5_paper_events (
 id bigserial primary key,
 position_id uuid not null references public.atlas5_paper_positions(id) on delete cascade,
 event_key text not null unique,
 event_type text not null check (event_type in ('ENTRY','PARTIAL_PROFIT','STOP_UPDATE','TARGET_UPDATE','EXIT','CANCEL')),
 event_time timestamptz not null,
 price double precision,
 quantity_fraction double precision,
 net_return double precision,
 reason text not null,
 payload jsonb not null default '{}'::jsonb,
 alert_sent_at timestamptz,
 created_at timestamptz not null default now()
);
create index if not exists atlas5_paper_events_position_time_idx on public.atlas5_paper_events(position_id,event_time);
alter table public.atlas5_paper_events enable row level security;
