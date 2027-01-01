"""Selective importer for Kraken's official split OHLCVT history archive."""
from __future__ import annotations

import csv
import io
import os
import zipfile
from pathlib import PurePosixPath
from datetime import datetime, timezone
from typing import Any

from atlas5.market_data import (
    Candle, DataError, SupabaseRest, _utc_timestamp, validate_candle,
)

PAIR_ALIASES = {
    "XBT/USD": ("XBTUSD", "XXBTZUSD", "XBTZUSD"),
    "ETH/USD": ("ETHUSD", "XETHZUSD", "ETHZUSD"),
    "SOL/USD": ("SOLUSD", "SOLZUSD"),
    "SUI/USD": ("SUIUSD", "SUIZUSD"),
    "VIRTUAL/USD": ("VIRTUALUSD", "VIRTUALZUSD"),
    "ZEC/USD": ("ZECUSD", "XZECZUSD", "ZECZUSD"),
    "DOGE/USD": ("DOGEUSD", "XDGUSD", "XDGZUSD"),
    "LINK/USD": ("LINKUSD", "LINKZUSD"),
}
ARCHIVE_INTERVALS = (60, 240, 1440)


def find_archive_member(names: list[str], pair: str, interval: int) -> str:
    aliases = {value.upper() for value in PAIR_ALIASES[pair]}
    suffix = f"_{interval}.CSV"
    matches = [
        name for name in names
        if PurePosixPath(name).name.upper().endswith(suffix)
        and PurePosixPath(name).stem.upper().rsplit('_', 1)[0] in aliases
    ]
    if len(matches) != 1:
        raise DataError(
            f"Expected one archive CSV for {pair}/{interval}, found {len(matches)}"
        )
    return matches[0]


def import_archive(archive_path: str, db: SupabaseRest,
                   pairs: tuple[str, ...] = tuple(PAIR_ALIASES),
                   intervals: tuple[int, ...] = ARCHIVE_INTERVALS) -> dict[str, int]:
    """Stream selected hourly, 4h and daily CSVs; never extract the whole archive."""
    totals: dict[str, int] = {}
    started = datetime.now(timezone.utc)
    try:
        archive = zipfile.ZipFile(archive_path, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        raise DataError(f"Historical archive is not a readable ZIP: {exc}") from exc

    with archive:
        names = archive.namelist()
        for pair in pairs:
            for interval in intervals:
                member = find_archive_member(names, pair, interval)
                imported = 0
                batch: list[Candle] = []
                with archive.open(member, "r") as raw:
                    stream = io.TextIOWrapper(raw, encoding="utf-8", newline="")
                    for line_number, row in enumerate(csv.reader(stream), start=1):
                        if not row:
                            continue
                        if len(row) < 7:
                            raise DataError(f"Malformed {member} row {line_number}")
                        try:
                            candle = Candle(
                                venue="kraken", pair=pair, interval_minutes=interval,
                                open_time=_utc_timestamp(int(float(row[0]))),
                                open=float(row[1]), high=float(row[2]), low=float(row[3]),
                                close=float(row[4]), vwap=None, volume=float(row[5]),
                                trade_count=int(row[6]),
                            )
                        except (TypeError, ValueError, OverflowError) as exc:
                            raise DataError(f"Invalid {member} row {line_number}") from exc
                        if candle.trade_count == 0:
                            continue
                        validate_candle(candle)
                        batch.append(candle)
                        if len(batch) >= 500:
                            db.upsert_archive_candles(batch)
                            imported += len(batch)
                            batch.clear()
                    if batch:
                        db.upsert_archive_candles(batch)
                        imported += len(batch)
                totals[f"{pair}/{interval}"] = imported

    total = sum(totals.values())
    finished = datetime.now(timezone.utc)
    db.insert_run({
        "started_at": started.isoformat(), "finished_at": finished.isoformat(),
        "status": "success", "candles_upserted": total,
        "error_summary": None,
    })
    return totals


def run_archive_import(archive_path: str) -> dict[str, Any]:
    db = SupabaseRest(os.getenv("SUPABASE_URL", ""), os.getenv("SUPABASE_SERVICE_ROLE_KEY", ""))
    totals = import_archive(archive_path, db)
    return {"files_imported": len(totals), "candles_upserted": sum(totals.values()),
            "by_pair_interval": totals}
