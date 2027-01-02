"""Diagnostic attribution from completed Atlas5 paper trades only.

This proxy is not used to alter inference weights until counterfactual expert attribution is validated.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

EXPERTS = ("trend", "momentum", "mean_reversion")
EQUAL_WEIGHTS = {name: 1.0 / 3.0 for name in EXPERTS}


def _timestamp(value: str | datetime) -> datetime:
    parsed = value if isinstance(value, datetime) else datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _bounded_weights(raw: dict[str, float]) -> dict[str, float]:
    """Project three weights onto a bounded simplex: each 0.20–0.60, sum 1."""
    low, high = -2.0, 2.0
    for _ in range(100):
        shift = (low + high) / 2
        weights = {name: max(0.20, min(0.60, raw[name] - shift)) for name in EXPERTS}
        if sum(weights.values()) > 1.0:
            low = shift
        else:
            high = shift
    shift = (low + high) / 2
    return {name: max(0.20, min(0.60, raw[name] - shift)) for name in EXPERTS}


def derive_paper_expert_weights(
    positions: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    regime: dict[str, str],
    as_of: str | datetime,
    min_closed_trades: int = 30,
) -> dict[str, Any]:
    """Report prior closed-trade attribution diagnostics without changing weights."""
    cutoff = _timestamp(as_of)
    decision_by_id = {str(row.get("id")): row for row in decisions}
    scores: dict[str, list[float]] = {name: [] for name in EXPERTS}
    eligible = 0
    ignored = {"not_closed": 0, "after_cutoff": 0, "missing_decision": 0, "regime_mismatch": 0}

    for position in positions:
        if position.get("status") != "CLOSED":
            ignored["not_closed"] += 1
            continue
        closed_at = position.get("closed_at")
        if not closed_at:
            ignored["not_closed"] += 1
            continue
        if _timestamp(closed_at) >= cutoff:
            ignored["after_cutoff"] += 1
            continue
        decision = decision_by_id.get(str(position.get("decision_id")))
        if not decision:
            ignored["missing_decision"] += 1
            continue
        evidence = decision.get("evidence_for") or {}
        historical_regime = evidence.get("regime") or {}
        if (historical_regime.get("trend") != regime.get("trend")
                or historical_regime.get("volatility") != regime.get("volatility")):
            ignored["regime_mismatch"] += 1
            continue
        try:
            realised = float(position["realised_net_return"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (-1.0 <= realised <= 10.0):
            continue
        eligible += 1
        votes = evidence.get("expert_votes") or {}
        side = position.get("side")
        for name in EXPERTS:
            vote = votes.get(name)
            if vote == side:
                scores[name].append(realised)
            elif vote in {"LONG", "SHORT"}:
                scores[name].append(-realised)

    counts = {name: len(values) for name, values in scores.items()}
    if eligible < min_closed_trades or not all(counts[name] >= 5 for name in EXPERTS):
        return {
            "enabled": False,
            "reason": "insufficient_completed_paper_history",
            "eligible_closed_trades": eligible,
            "minimum_closed_trades": min_closed_trades,
            "expert_observations": counts,
            "weights": dict(EQUAL_WEIGHTS),
            "ignored": ignored,
            "as_of": cutoff.isoformat(),
        }

    means = {name: sum(values) / len(values) for name, values in scores.items()}
    # These scores reuse ensemble trade P&L as a proxy for each expert's
    # counterfactual result. That is not valid causal attribution, so never
    # feed the resulting weights back into live inference.
    return {
        "enabled": False,
        "diagnostic_only": True,
        "reason": "counterfactual_expert_attribution_not_validated",
        "eligible_closed_trades": eligible,
        "minimum_closed_trades": min_closed_trades,
        "expert_observations": counts,
        "diagnostic_expert_mean_attributed_net_return": {
            name: round(value, 8) for name, value in means.items()
        },
        "weights": dict(EQUAL_WEIGHTS),
        "ignored": ignored,
        "as_of": cutoff.isoformat(),
        "method": "diagnostic_only_non_counterfactual_attribution_v1",
    }
