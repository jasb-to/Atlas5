# Atlas5

Atlas5 is an independent quantitative cryptocurrency research and paper-trading intelligence system. It runs in GitHub Actions and stores market history and research decisions in the dedicated Atlas5 Supabase project.

## Current market universe

Kraken USD spot markets:
- XBT/USD (Bitcoin)
- ETH/USD (Ethereum)
- SOL/USD (Solana)
- SUI/USD
- VIRTUAL/USD (Virtuals Protocol)
- ZEC/USD (Zcash)
- DOGE/USD (Dogecoin)
- LINK/USD (Chainlink)

BTC and ETH remain the core benchmarks. The six additions are SOL, SUI, VIRTUAL, ZEC, DOGE and LINK. Kraken is the primary data source. No MEXC connection or exchange trading credentials are used.

## Current pipeline

Kraken OHLC -> closed-candle validation -> Supabase -> empirical research model -> recorded decision -> later outcome evaluation

### Data collection
- Kraken public OHLCV ingestion on 1h, 4h and 1d intervals.
- Only completed candles are stored; Kraken's newest in-progress candle is excluded.
- Strict OHLC validation, deterministic deduplication and idempotent upserts.
- Hourly GitHub Actions execution; no local scheduler.
- A manually triggered full-history import reads only the selected Kraken hourly, 4h and daily pair CSVs directly from the verified ZIP archive; it never extracts the entire archive.
- Existing Atlas5 decision, trade and learning ledgers are preserved.

### Quantitative baseline

The first research model is a transparent empirical analogue model, not an LLM guessing prices:
- Builds features from trailing returns, realised volatility, trend and relative volume.
- Compares the latest closed four-hour state with earlier historical states.
- Uses only historical examples whose full 24-hour forward outcome had matured before the prediction cutoff.
- Estimates LONG / SHORT / WAIT probabilities and expected 24-hour return from nearest historical analogues.
- Runs a rolling-origin walk-forward backtest. Each historical prediction is trained only on examples whose 24-hour outcome had matured before that test timestamp; reports trade count, win rate, compounded net return, drawdown, profit factor and buy-and-hold benchmark.
- Applies an explicit configurable round-trip cost assumption (default 60 basis points).
- Requires a minimum sample count; otherwise it records no decision rather than fabricating confidence.
- Writes idempotent decisions to the existing atlas5_decisions table with model revision and evidence metadata.
- Evaluates each decision after its 24-hour horizon has elapsed and records realized direction, net directional return, correctness and Brier score in the new atlas5_decision_outcomes ledger.

This is a research baseline, not a proven profitable strategy. It does not place orders. Estimates are limited by the available history and must be evaluated out of sample before being trusted.

## GitHub Actions

Two independent workflows run in GitHub Actions:
- .github/workflows/market-data.yml: hourly Kraken ingestion at minute 17.
- .github/workflows/analysis.yml: hourly quantitative analysis at minute 37, after ingestion; it evaluates the four-hour timeframe with a 24-hour outcome horizon.
- .github/workflows/tests.yml: automated unit tests on pushes and pull requests.
- .github/workflows/history-backfill.yml: manual one-time full-history import; downloads and checksum-verifies Kraken's five archive parts, then imports hourly, 4h and daily history for all eight markets.

Both production workflows use repository secrets SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY. Never commit or expose the service-role key.

Optional repository variables:
- ATLAS5_PAIRS: comma-separated Kraken pair names; defaults to the eight markets above.
- ATLAS5_INTERVALS: Kraken minute intervals; default 60,240,1440.
- ATLAS5_RETENTION_DAYS: market candle retention; default 36500 days (approximately 100 years), so imported history is retained.
- ATLAS5_RUN_RETENTION_DAYS: ingestion log retention; default 90.
- ATLAS5_ROUND_TRIP_COST_BPS: model cost assumption; default 60 basis points.
- ATLAS5_RESEARCH_MAX_BARS: most recent four-hour candles loaded for analysis; default 5000.

## Research integrity and limitations
- Features at time t use only candles available at t.
- Training labels are excluded until their entire 24-hour forward horizon has elapsed.
- The model does not fill no-trade intervals with invented prices. Kraken archive candles omit no-trade intervals and have no VWAP field; archive rows store VWAP as NULL rather than substituting the close.
- Fees, spread and slippage are represented by a configurable round-trip cost assumption; this is not venue-specific execution modelling.
- Historical performance is not evidence of future returns. Walk-forward and untouched out-of-sample evaluation is required before any strategy is considered for paper trading.
- Kraken REST OHLC is limited to the latest 720 completed candles per pair/interval. The manual full-history workflow imports selected hourly, 4h and daily OHLCVT CSVs from market inception through 30 September 2026; hourly history remains limited to the REST window. The outcome ledger fills only after each decision has had its full 24-hour evaluation window.

## Development

Python 3.12+:
```bash
python -m pip install -e ".[dev]"
pytest
python -m atlas5.cli ingest
python -m atlas5.cli analyse
python -m atlas5.cli evaluate
python -m atlas5.cli import-history --archive /path/to/Kraken_OHLCVT_Full.zip
```

Local execution is for development and testing only. Scheduled production work runs in GitHub Actions.

## Safety
- Public Kraken market data only.
- No MEXC connection.
- No live trading, order placement or automatic execution.
- No LLM-generated probabilities; numerical estimates come from the explicit quantitative model.
- No dashboard until data quality, research evaluation and decision tracking are reliable.
