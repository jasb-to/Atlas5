-- Kraken downloadable OHLCVT CSVs do not include VWAP.
-- Keep REST VWAP when present and store NULL for archive-sourced rows.
alter table public.market_candles alter column vwap drop not null;
alter table public.market_candles drop constraint if exists market_candles_vwap_check;
alter table public.market_candles add constraint market_candles_vwap_check
    check (vwap is null or vwap > 0);
