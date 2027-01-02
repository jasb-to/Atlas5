"""Kraken public OHLCV ingestion and Supabase persistence.

Only completed candles are returned. No exchange credentials or trading endpoints
are used anywhere in this module.
"""
from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

KRAKEN_OHLC_URL = "https://api.kraken.com/0/public/OHLC"
KRAKEN_INTERVALS = {1, 5, 15, 30, 60, 240, 1440, 10080, 21600}


class DataError(RuntimeError):
    """Raised when upstream market data is invalid or unavailable."""


@dataclass(frozen=True)
class Candle:
    venue: str
    pair: str
    interval_minutes: int
    open_time: str
    open: float
    high: float
    low: float
    close: float
    vwap: float | None
    volume: float
    trade_count: int

    def as_row(self) -> dict[str, Any]:
        return {
            "venue": self.venue, "pair": self.pair,
            "interval_minutes": self.interval_minutes, "open_time": self.open_time,
            "open": self.open, "high": self.high, "low": self.low,
            "close": self.close, "vwap": self.vwap, "volume": self.volume,
            "trade_count": self.trade_count,
        }


def _utc_timestamp(seconds: int | float) -> str:
    return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()


def validate_candle(candle: Candle) -> None:
    values = (candle.open, candle.high, candle.low, candle.close, candle.volume)
    if not all(math.isfinite(value) for value in values):
        raise DataError("Candle contains a non-finite numeric value")
    if candle.vwap is not None and not math.isfinite(candle.vwap):
        raise DataError("Candle VWAP is non-finite")
    if min(candle.open, candle.high, candle.low, candle.close) <= 0:
        raise DataError("Candle prices must be positive")
    if candle.vwap is not None and candle.vwap <= 0:
        raise DataError("Candle VWAP must be positive")
    if candle.volume < 0 or candle.trade_count < 0:
        raise DataError("Volume and trade count cannot be negative")
    if candle.high < max(candle.open, candle.close, candle.low):
        raise DataError("Candle high is below another OHLC value")
    if candle.low > min(candle.open, candle.close, candle.high):
        raise DataError("Candle low is above another OHLC value")
    if candle.interval_minutes not in KRAKEN_INTERVALS:
        raise DataError("Unsupported Kraken interval")


def parse_kraken_ohlc(payload: dict[str, Any], pair: str,
                      interval_minutes: int) -> list[Candle]:
    errors = payload.get("error", [])
    if errors:
        raise DataError(f"Kraken API error: {errors}")
    result = payload.get("result")
    if not isinstance(result, dict):
        raise DataError("Kraken response is missing result data")
    data_keys = [key for key in result if key != "last"]
    if len(data_keys) != 1:
        raise DataError("Expected exactly one OHLC result series")
    rows = result[data_keys[0]]
    if not isinstance(rows, list):
        raise DataError("Kraken OHLC series is malformed")

    # Kraken documents the final row as the current, not-yet-committed interval.
    candles: list[Candle] = []
    for row in rows[:-1]:
        if not isinstance(row, list) or len(row) < 8:
            raise DataError("Malformed OHLC row")
        try:
            candle = Candle(
                venue="kraken", pair=pair, interval_minutes=interval_minutes,
                open_time=_utc_timestamp(int(row[0])),
                open=float(row[1]), high=float(row[2]), low=float(row[3]),
                close=float(row[4]), vwap=float(row[5]), volume=float(row[6]),
                trade_count=int(row[7]),
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise DataError("OHLC row contains invalid fields") from exc
        # Kraken zero-count rows are no-trade intervals (their VWAP may be 0).
        # Omit them rather than synthesising a flat candle.
        if candle.trade_count == 0:
            continue
        validate_candle(candle)
        candles.append(candle)

    # Stable ordering and de-duplication by candle identity.
    unique = {c.open_time: c for c in candles}
    return [unique[key] for key in sorted(unique)]


def fetch_kraken_ohlc(pair: str, interval_minutes: int,
                      timeout: int = 20) -> list[Candle]:
    if interval_minutes not in KRAKEN_INTERVALS:
        raise DataError(f"Unsupported Kraken interval: {interval_minutes}")
    api_pair = pair.replace("/", "")
    query = urllib.parse.urlencode({"pair": api_pair, "interval": interval_minutes})
    request = urllib.request.Request(
        f"{KRAKEN_OHLC_URL}?{query}",
        headers={"User-Agent": "Atlas5/0.1 market-data-research"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, UnicodeDecodeError,
            json.JSONDecodeError) as exc:
        raise DataError(f"Kraken request failed for {pair}: {exc}") from exc
    return parse_kraken_ohlc(payload, pair, interval_minutes)


class SupabaseRest:
    def __init__(self, url: str, service_key: str, timeout: int = 30):
        if not url or not service_key:
            raise DataError("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are required")
        self.base = url.rstrip("/") + "/rest/v1"
        self.key = service_key
        self.timeout = timeout

    def request(self, table: str, method: str, body: Any = None,
                query: str = "", prefer: str = "return=minimal") -> None:
        url = f"{self.base}/{table}" + (f"?{query}" if query else "")
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(url, data=data, method=method, headers={
            "apikey": self.key, "Authorization": f"Bearer {self.key}",
            "Content-Type": "application/json", "Prefer": prefer,
        })
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            raise DataError(f"Supabase {method} {table} failed ({exc.code}): {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise DataError(f"Supabase request failed: {exc}") from exc

    def read_rows(self, table: str, filters: dict[str, str]) -> list[dict[str, Any]]:
        """Read a bounded PostgREST result set for research-only learning."""
        query = urllib.parse.urlencode(filters, doseq=True)
        url = f"{self.base}/{table}?{query}"
        request = urllib.request.Request(url, headers={
            "apikey": self.key, "Authorization": f"Bearer {self.key}",
        })
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                rows = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            raise DataError(f"Supabase GET {table} failed ({exc.code}): {detail}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise DataError(f"Supabase GET {table} failed: {exc}") from exc
        if not isinstance(rows, list):
            raise DataError(f"Unexpected Supabase row response from {table}")
        return rows

    def upsert_candles(self, candles: Iterable[Candle]) -> int:
        rows = [c.as_row() for c in candles]
        for start in range(0, len(rows), 500):
            self.request(
                "market_candles", "POST", rows[start:start + 500],
                query="on_conflict=venue,pair,interval_minutes,open_time",
                prefer="resolution=merge-duplicates,return=minimal",
            )
        return len(rows)

    def upsert_archive_candles(self, candles: Iterable[Candle]) -> int:
        rows = [c.as_row() for c in candles]
        for start in range(0, len(rows), 500):
            self.request(
                "market_candles", "POST", rows[start:start + 500],
                query="on_conflict=venue,pair,interval_minutes,open_time",
                prefer="resolution=ignore-duplicates,return=minimal",
            )
        return len(rows)

    def insert_run(self, row: dict[str, Any]) -> None:
        self.request("ingestion_runs", "POST", row)

    def cleanup(self, candle_days: int, run_days: int) -> None:
        now = time.time()
        candle_cutoff = _utc_timestamp(now - candle_days * 86400)
        run_cutoff = _utc_timestamp(now - run_days * 86400)
        self.request("market_candles", "DELETE", query="open_time=lt." +
                     urllib.parse.quote(candle_cutoff, safe=":-.TZ"))
        self.request("ingestion_runs", "DELETE", query="started_at=lt." +
                     urllib.parse.quote(run_cutoff, safe=":-.TZ"))


def audit_market_data() -> dict[str, Any]:
    """Audit recent closed candles for the configured universe and all tracked intervals.

    Kraken omits zero-trade intervals, so gaps are reported but are not treated
    as feed failures. Research code separately refuses to bridge those gaps.
    """
    url = os.environ.get("SUPABASE_URL", "")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    pairs_raw = os.getenv("ATLAS5_PAIRS") or "XBT/USD,ETH/USD,SOL/USD,SUI/USD,HYPE/USD,NEAR/USD,DOGE/USD,LINK/USD"
    pairs = [value.strip() for value in pairs_raw.split(",") if value.strip()]
    intervals_raw = os.getenv("ATLAS5_INTERVALS") or "60,240,1440"
    intervals = [int(value.strip()) for value in intervals_raw.split(",") if value.strip()]
    if not pairs or not intervals or any(value not in KRAKEN_INTERVALS for value in intervals):
        raise DataError("Market-data audit requires valid configured pairs and Kraken intervals")

    db = SupabaseRest(url, key)
    now = datetime.now(timezone.utc)
    cutoff = (now - timedelta(days=30)).isoformat()
    rows_by_key: dict[tuple[str, int], list[dict[str, Any]]] = {}

    def fetch_recent(pair: str, interval: int) -> list[dict[str, Any]]:
        return db.read_rows("market_candles", {
            "venue": "eq.kraken", "pair": f"eq.{pair}",
            "interval_minutes": f"eq.{interval}",
            "select": "open_time,trade_count",
            "open_time": f"gte.{cutoff}",
            "order": "open_time.asc", "limit": "1000",
        })

    for pair in pairs:
        for interval in intervals:
            rows_by_key[(pair, interval)] = fetch_recent(pair, interval)

    btc_rows = rows_by_key.get(("XBT/USD", 240), [])
    btc_times = {datetime.fromisoformat(row["open_time"].replace("Z", "+00:00")).astimezone(timezone.utc)
                 for row in btc_rows}
    reports: dict[str, Any] = {}
    failures: list[str] = []
    grace_hours = {60: 2.0, 240: 6.0, 1440: 30.0}

    for (pair, interval), rows in rows_by_key.items():
        interval_delta = timedelta(minutes=interval)
        times = [datetime.fromisoformat(row["open_time"].replace("Z", "+00:00")).astimezone(timezone.utc)
                 for row in rows]
        gaps = [times[index] - times[index - 1] for index in range(1, len(times))
                if times[index] - times[index - 1] > interval_delta]
        misaligned = [value for value in times
                      if int(value.timestamp()) % int(interval_delta.total_seconds()) != 0]
        latest = times[-1] if times else None
        age_hours = ((now - (latest + interval_delta)).total_seconds() / 3600
                     if latest is not None else None)
        stale = latest is None or age_hours is None or age_hours > grace_hours.get(interval, 30.0)
        btc_aligned = True
        if interval == 240 and pair != "XBT/USD" and latest is not None:
            btc_aligned = latest in btc_times
        if stale:
            failures.append(f"{pair}/{interval}: missing or stale latest closed candle")
        if misaligned:
            failures.append(f"{pair}/{interval}: candle timestamps off interval boundary")
        if not btc_aligned:
            failures.append(f"{pair}/{interval}: latest candle has no exact BTC timestamp match")
        reports[f"{pair}/{interval}"] = {
            "candles_30d": len(times),
            "gaps_over_interval": len(gaps),
            "largest_gap_hours": round(max((gap.total_seconds() / 3600 for gap in gaps), default=0.0), 2),
            "latest_open_time": latest.isoformat() if latest else None,
            "latest_closed_age_hours": round(age_hours, 2) if age_hours is not None else None,
            "stale": stale,
            "misaligned_candles": len(misaligned),
            "btc_timestamp_aligned": btc_aligned if interval == 240 else None,
        }

    result = {
        "status": "failed" if failures else "success",
        "lookback_days": 30,
        "pairs": pairs,
        "intervals_minutes": intervals,
        "checks": reports,
        "failures": failures,
        "gap_policy": "reported_only_kraken_omits_zero_trade_intervals; model_windows_must_be_contiguous",
    }
    if failures:
        raise DataError(json.dumps(result, sort_keys=True))
    return result


def run_ingestion() -> dict[str, int]:
    url = os.environ.get("SUPABASE_URL", "")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    pairs_raw = os.getenv("ATLAS5_PAIRS") or "XBT/USD,ETH/USD,SOL/USD,SUI/USD,HYPE/USD,NEAR/USD,DOGE/USD,LINK/USD"
    pairs = [x.strip() for x in pairs_raw.split(",") if x.strip()]
    intervals_raw = os.getenv("ATLAS5_INTERVALS") or "60,240,1440"
    intervals = [int(x.strip()) for x in intervals_raw.split(",") if x.strip()]
    candle_days = int(os.getenv("ATLAS5_RETENTION_DAYS") or "36500")
    run_days = int(os.getenv("ATLAS5_RUN_RETENTION_DAYS") or "90")
    if candle_days < 30 or run_days < 7:
        raise DataError("Retention must be at least 30 candle days and 7 run days")

    db = SupabaseRest(url, key)
    started = datetime.now(timezone.utc)
    inserted = 0
    errors: list[str] = []
    for pair in pairs:
        for interval in intervals:
            try:
                candles = fetch_kraken_ohlc(pair, interval)
                inserted += db.upsert_candles(candles)
            except (DataError, ValueError) as exc:
                errors.append(f"{pair}/{interval}: {exc}")

    status = "success" if not errors else ("partial" if inserted else "failed")
    db.insert_run({
        "started_at": started.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "status": status, "candles_upserted": inserted,
        "error_summary": "\n".join(errors)[:4000] or None,
    })
    db.cleanup(candle_days, run_days)
    # A partial feed must fail the Actions job after recording its audit row;
    # otherwise GitHub reports a green ingestion despite missing markets.
    if errors:
        raise DataError("; ".join(errors))
    return {"candles_upserted": inserted, "errors": 0}
