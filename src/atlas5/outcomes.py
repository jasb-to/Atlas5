"""Matured forward outcome ledger for recorded Atlas5 decisions."""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any

from atlas5.market_data import DataError, SupabaseRest

HORIZON = timedelta(hours=24)


def _get(db: SupabaseRest, table: str, params: dict[str, str]) -> list[dict[str, Any]]:
    query = urllib.parse.urlencode(params)
    request = urllib.request.Request(f"{db.base}/{table}?{query}", headers={
        "apikey": db.key, "Authorization": f"Bearer {db.key}",
    })
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            value = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise DataError(f"Could not read {table}: {exc}") from exc
    if not isinstance(value, list):
        raise DataError(f"Unexpected response from {table}")
    return value


def _post_upsert(db: SupabaseRest, table: str, row: dict[str, Any], conflict: str) -> None:
    query = urllib.parse.urlencode({"on_conflict": conflict})
    request = urllib.request.Request(f"{db.base}/{table}?{query}",
        data=json.dumps(row).encode("utf-8"), method="POST", headers={
            "apikey": db.key, "Authorization": f"Bearer {db.key}",
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates,return=minimal",
        })
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            response.read()
    except Exception as exc:
        raise DataError(f"Could not write {table}: {exc}") from exc


def run_evaluation() -> dict[str, int]:
    db = SupabaseRest(os.getenv("SUPABASE_URL", ""), os.getenv("SUPABASE_SERVICE_ROLE_KEY", ""))
    decisions = _get(db, "atlas5_decisions", {
        "select": "id,symbol,timeframe,decision_time,bar_open_time,action,probability_long,probability_short,probability_wait,model_id,model_revision",
        "timeframe": "eq.4h", "order": "decision_time.desc", "limit": "500",
    })
    existing = _get(db, "atlas5_decision_outcomes", {
        "select": "decision_id", "limit": "5000",
    })
    evaluated_ids = {int(row["decision_id"]) for row in existing}
    evaluated = 0
    pending = 0
    cost = float(os.getenv("ATLAS5_ROUND_TRIP_COST_BPS") or "60") / 10_000
    now = datetime.now(timezone.utc)

    for decision in decisions:
        decision_id = int(decision["id"])
        if decision_id in evaluated_ids:
            continue
        decision_time = datetime.fromisoformat(decision["decision_time"].replace("Z", "+00:00"))
        if decision_time + HORIZON > now:
            pending += 1
            continue
        symbol = decision["symbol"]
        pair = symbol if "/" in symbol else f"{symbol}/USD"
        entry_time = datetime.fromisoformat(decision["bar_open_time"].replace("Z", "+00:00"))
        exit_time = entry_time + HORIZON
        base = {
            "venue": "eq.kraken", "pair": f"eq.{pair}", "interval_minutes": "eq.240",
            "select": "open_time,close", "limit": "1",
        }
        entry_rows = _get(db, "market_candles", {
            **base, "open_time": f"eq.{entry_time.isoformat()}",
        })
        exit_rows = _get(db, "market_candles", {
            **base, "open_time": f"eq.{exit_time.isoformat()}",
        })
        if not entry_rows or not exit_rows:
            pending += 1
            continue
        entry = float(entry_rows[0]["close"])
        exit_price = float(exit_rows[0]["close"])
        gross = exit_price / entry - 1
        action = decision["action"]
        net = gross - cost if action == "LONG" else (-gross - cost if action == "SHORT" else 0.0)
        actual = "UP" if gross > cost else ("DOWN" if gross < -cost else "FLAT")
        pl = float(decision["probability_long"])
        ps = float(decision["probability_short"])
        pw = float(decision["probability_wait"])
        target = {"UP": (1, 0, 0), "DOWN": (0, 1, 0), "FLAT": (0, 0, 1)}[actual]
        brier = (pl-target[0])**2 + (ps-target[1])**2 + (pw-target[2])**2
        correct = ((action == "LONG" and actual == "UP") or
                   (action == "SHORT" and actual == "DOWN") or
                   (action == "WAIT" and actual == "FLAT"))
        row = {
            "decision_id": decision_id, "symbol": symbol, "timeframe": "4h",
            "decision_time": decision_time.isoformat(), "entry_price": entry,
            "exit_price": exit_price, "actual_return": gross,
            "realized_net_return": net, "actual_direction": actual,
            "predicted_action": action, "probability_long": pl,
            "probability_short": ps, "probability_wait": pw,
            "brier_score": brier, "was_directionally_correct": correct,
            "model_id": decision["model_id"], "model_revision": decision["model_revision"],
            "evaluated_at": now.isoformat(),
        }
        _post_upsert(db, "atlas5_decision_outcomes", row, "decision_id")
        evaluated += 1
    return {"evaluated": evaluated, "pending": pending, "already_evaluated": len(evaluated_ids)}
