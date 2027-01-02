"""Leakage-safe historical evaluation of the 1H early-opportunity advisory.

This is a diagnostic only. It does not write decisions, create paper trades, or
change live/paper entry rules. Evaluation uses an expanding chronological
training set and scores only fully matured, contiguous forward paths.
"""
from __future__ import annotations

import math
import statistics
import urllib.parse
import urllib.request
from datetime import timedelta
from typing import Any

from atlas5.early_warning import (
    COST_BPS_DEFAULT, HORIZON, LOOKBACK, MIN_SAMPLES, MAX_NEIGHBOURS,
    HourBar, OpportunitySample, _distance, build_opportunity_samples,
    classify_forward_opportunity, opportunity_features,
)
from atlas5.market_data import DataError, SupabaseRest

EVALUATION_FRACTION = 0.60
EVALUATION_STRIDE = 1
VOLATILITY_MULTIPLE = 1.5
MIN_EVENT_THRESHOLD = 0.012


def _future_event(bars: list[HourBar], index: int, cost_bps: float) -> dict[str, Any] | None:
    """Use the same matured, volatility-adjusted barrier labels as model training."""
    return classify_forward_opportunity(bars, index, cost_bps)


def _predict(current: tuple[float, ...], training: list[OpportunitySample], cost_bps: float) -> str:
    dimensions = list(zip(*(sample.features for sample in training)))
    scales = tuple(max(statistics.pstdev(values), 1e-6) for values in dimensions)
    ranked = sorted(
        ((_distance(current, sample.features, scales), sample) for sample in training),
        key=lambda item: (item[0], item[1].time),
    )[:min(MAX_NEIGHBOURS, len(training))]
    votes = {"up": 0.0, "down": 0.0, "flat": 0.0}
    expected = total = 0.0
    for distance, sample in ranked:
        weight = 1.0 / max(distance, 0.05)
        votes[sample.label] += weight
        expected += sample.outcome * weight
        total += weight
    if not total:
        return "NONE"
    p_up, p_down = votes["up"] / total, votes["down"] / total
    expected /= total
    if p_up >= 0.48 and p_up > p_down and expected > cost_bps / 10_000:
        return "LONG"
    if p_down >= 0.48 and p_down > p_up and expected < -cost_bps / 10_000:
        return "SHORT"
    return "NONE"


def evaluate_opportunity_capture(
    bars: list[HourBar], cost_bps: float = COST_BPS_DEFAULT,
    evaluation_fraction: float = EVALUATION_FRACTION,
    stride: int = EVALUATION_STRIDE,
) -> dict[str, Any]:
    """Expanding-window walk-forward score at hourly decision points by default.

Each positive label is a 12-hour opportunity window, not a unique market episode;
windows overlap by design when stride=1. Recall therefore measures covered
opportunity windows, not the percentage of distinct trend episodes captured.
"""
    if not 0.5 <= evaluation_fraction < 1 or stride < 1:
        raise ValueError("Invalid walk-forward evaluation settings")
    if len(bars) < LOOKBACK + HORIZON + MIN_SAMPLES + 10:
        return {"ready": False, "reason": "insufficient_history", "bars": len(bars)}
    samples = build_opportunity_samples(bars, cost_bps)
    start = max(LOOKBACK + HORIZON + MIN_SAMPLES,
                int(len(bars) * evaluation_fraction))
    warning_count = correct_warnings = false_warnings = 0
    event_count = detected_events = missed_events = 0
    hours_to_hit: list[int] = []
    remaining_moves: list[float] = []
    baseline_counts = {
        name: {"warnings": 0, "correct": 0, "false": 0, "detected_events": 0}
        for name in ("momentum_6h_sign", "momentum_12h_sign", "ema8_21_sign")
    }
    scored = 0
    for index in range(start, len(bars) - HORIZON, stride):
        current = opportunity_features(bars, index)
        event = _future_event(bars, index, cost_bps)
        if current is None or event is None:
            continue
        # A sample is eligible only when its full 12h forward label had
        # matured before this decision timestamp. The extra hour accounts
        # for candle close time rather than treating open_time as close_time.
        cutoff = bars[index].time
        training = [sample for sample in samples
                    if sample.time + timedelta(hours=HORIZON + 1) <= cutoff]
        if len(training) < MIN_SAMPLES:
            continue
        warning = _predict(current, training, cost_bps)
        # Simple, untrained direction baselines on the exact same windows.
        # These intentionally have no abstention filter: they reveal whether
        # the analogue model adds useful precision without hiding missed moves.
        baselines = {
            "momentum_6h_sign": "LONG" if current[2] > 0 else ("SHORT" if current[2] < 0 else "NONE"),
            "momentum_12h_sign": "LONG" if current[3] > 0 else ("SHORT" if current[3] < 0 else "NONE"),
            "ema8_21_sign": "LONG" if current[6] > 0 else ("SHORT" if current[6] < 0 else "NONE"),
        }
        scored += 1
        if event["direction"] != "NONE":
            event_count += 1
            if warning == event["direction"]:
                detected_events += 1
                hours_to_hit.append(int(event["hit_hours"]))
                remaining_moves.append(float(event["excursion"]))
            else:
                missed_events += 1
        if warning != "NONE":
            warning_count += 1
            if warning == event["direction"]:
                correct_warnings += 1
            else:
                false_warnings += 1
        for name, direction in baselines.items():
            if direction == "NONE":
                continue
            counts = baseline_counts[name]
            counts["warnings"] += 1
            if direction == event["direction"]:
                counts["correct"] += 1
            else:
                counts["false"] += 1
            if event["direction"] != "NONE" and direction == event["direction"]:
                counts["detected_events"] += 1
    if scored == 0:
        return {"ready": False, "reason": "no_valid_walk_forward_windows",
                "bars": len(bars), "evaluation_start_index": start}
    return {
        "ready": True,
        "diagnostic_only": True,
        "bars": len(bars),
        "evaluation_start": bars[start].time.isoformat(),
        "evaluation_windows": scored,
        "walk_forward": "expanding_chronological_no_lookahead",
        "stride_hours": stride,
        "horizon_hours": HORIZON,
        "significant_move_threshold": "max(1.2%, 2x round-trip costs, 1.5x trailing volatility * sqrt(12))",
        "training_label_definition": "same_volatility_adjusted_12h_excursion_barrier",
        "warnings": warning_count,
        "correct_warnings": correct_warnings,
        "false_warnings": false_warnings,
        "warning_precision": round(correct_warnings / warning_count, 4) if warning_count else None,
        "false_warning_rate": round(false_warnings / warning_count, 4) if warning_count else 0.0,
        "significant_opportunity_windows": event_count,
        "detected_events": detected_events,
        "missed_events": missed_events,
        "opportunity_window_recall": round(detected_events / event_count, 4) if event_count else None,
        "average_hours_to_threshold_hit": round(statistics.fmean(hours_to_hit), 2) if hours_to_hit else None,
        "average_forward_excursion_after_warning": round(statistics.fmean(remaining_moves), 6) if remaining_moves else None,
        "baseline_comparison": {
            name: {
                "warnings": counts["warnings"],
                "warning_precision": round(counts["correct"] / counts["warnings"], 4) if counts["warnings"] else None,
                "false_warning_rate": round(counts["false"] / counts["warnings"], 4) if counts["warnings"] else None,
                "opportunity_window_recall": round(counts["detected_events"] / event_count, 4) if event_count else None,
                "policy": "unfiltered_direction_sign; diagnostic_only",
            }
            for name, counts in baseline_counts.items()
        },
        "cost_bps_round_trip": cost_bps,
    }


def _fetch_hour_bars(db: SupabaseRest, pair: str, limit: int = 5000) -> list[HourBar]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while offset < limit:
        page_limit = min(1000, limit - offset)
        query = urllib.parse.urlencode({
            "venue": "eq.kraken", "pair": f"eq.{pair}",
            "interval_minutes": "eq.60",
            "select": "open_time,open,high,low,close,volume",
            "order": "open_time.desc", "limit": str(page_limit), "offset": str(offset),
        })
        request = urllib.request.Request(f"{db.base}/market_candles?{query}", headers={
            "apikey": db.key, "Authorization": f"Bearer {db.key}",
        })
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                page = __import__("json").loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise DataError(f"Could not fetch 1H capture history for {pair}: {exc}") from exc
        if not isinstance(page, list):
            raise DataError(f"Unexpected 1H candle response for {pair}")
        rows.extend(page)
        if len(page) < page_limit:
            break
        offset += len(page)
    rows.reverse()
    from datetime import datetime, timezone
    return [HourBar(
        datetime.fromisoformat(row["open_time"].replace("Z", "+00:00")).astimezone(timezone.utc),
        float(row["open"]), float(row["high"]), float(row["low"]),
        float(row["close"]), float(row["volume"]),
    ) for row in rows]


def run_capture_evaluation() -> dict[str, Any]:
    """Run the offline historical capture diagnostic for the configured universe."""
    import os
    db = SupabaseRest(os.getenv("SUPABASE_URL", ""), os.getenv("SUPABASE_SERVICE_ROLE_KEY", ""))
    pairs_raw = os.getenv("ATLAS5_PAIRS") or "XBT/USD,ETH/USD,SOL/USD,SUI/USD,HYPE/USD,NEAR/USD,DOGE/USD,LINK/USD"
    cost_bps = float(os.getenv("ATLAS5_ROUND_TRIP_COST_BPS") or str(COST_BPS_DEFAULT))
    output: dict[str, Any] = {}
    for pair in [item.strip() for item in pairs_raw.split(",") if item.strip()]:
        bars = _fetch_hour_bars(db, pair, int(os.getenv("ATLAS5_CAPTURE_MAX_BARS") or "5000"))
        if bars:
            latest_close = bars[-1].time + timedelta(hours=1)
            from datetime import datetime, timezone
            age = datetime.now(timezone.utc) - latest_close
            if age > timedelta(hours=2):
                output[pair] = {"ready": False, "reason": "stale_1h_data",
                                "latest_closed_bar": bars[-1].time.isoformat(),
                                "data_age_minutes": round(age.total_seconds() / 60)}
                continue
        output[pair] = evaluate_opportunity_capture(bars, cost_bps)
    return output
