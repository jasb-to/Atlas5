from datetime import datetime, timedelta, timezone

from atlas5.paper_learning import derive_paper_expert_weights


def fixture_rows(count=30):
    now = datetime(2027, 1, 2, tzinfo=timezone.utc)
    positions = []
    decisions = []
    for i in range(count):
        decision_id = i + 1
        positions.append({
            "decision_id": decision_id,
            "status": "CLOSED",
            "closed_at": (now - timedelta(hours=i + 1)).isoformat(),
            "side": "LONG",
            "realised_net_return": 0.01,
        })
        decisions.append({
            "id": decision_id,
            "evidence_for": {
                "regime": {"trend": "BULLISH", "volatility": "NORMAL"},
                "expert_votes": {
                    "trend": "LONG",
                    "momentum": "SHORT",
                    "mean_reversion": "LONG",
                },
            },
        })
    return now, positions, decisions


def test_paper_learning_uses_only_prior_closed_positions_in_same_regime():
    now, positions, decisions = fixture_rows()
    positions.extend([
        {"decision_id": 31, "status": "OPEN", "side": "LONG", "realised_net_return": 0.9},
        {"decision_id": 32, "status": "CLOSED", "closed_at": (now + timedelta(hours=1)).isoformat(),
         "side": "LONG", "realised_net_return": 0.9},
    ])
    result = derive_paper_expert_weights(
        positions, decisions,
        {"trend": "BULLISH", "volatility": "NORMAL"},
        now,
    )
    assert result["enabled"] is False
    assert result["diagnostic_only"] is True
    assert result["reason"] == "counterfactual_expert_attribution_not_validated"
    assert result["eligible_closed_trades"] == 30
    assert result["ignored"]["not_closed"] == 1
    assert result["ignored"]["after_cutoff"] == 1
    assert result["diagnostic_expert_mean_attributed_net_return"]["trend"] > 0
    assert result["diagnostic_expert_mean_attributed_net_return"]["momentum"] < 0
    assert all(abs(value - 1 / 3) < 1e-9 for value in result["weights"].values())


def test_paper_learning_falls_back_to_equal_weights_with_insufficient_history():
    now, positions, decisions = fixture_rows(12)
    result = derive_paper_expert_weights(
        positions, decisions,
        {"trend": "BULLISH", "volatility": "NORMAL"},
        now,
    )
    assert result["enabled"] is False
    assert result["reason"] == "insufficient_completed_paper_history"
    assert all(abs(value - 1 / 3) < 1e-9 for value in result["weights"].values())


def test_paper_learning_does_not_mix_market_regimes():
    now, positions, decisions = fixture_rows()
    result = derive_paper_expert_weights(
        positions, decisions,
        {"trend": "BEARISH", "volatility": "EXPANDING"},
        now,
    )
    assert result["enabled"] is False
    assert result["eligible_closed_trades"] == 0
    assert result["ignored"]["regime_mismatch"] == 30
