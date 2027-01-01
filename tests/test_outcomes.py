from atlas5.outcomes import score_outcome


def test_long_outcome_includes_cost_and_directional_accuracy():
    result = score_outcome("LONG", 100, 102, 60, 0.7, 0.2, 0.1)
    assert result["actual_direction"] == "UP"
    assert abs(result["realized_net_return"] - 0.014) < 1e-12
    assert result["was_directionally_correct"] is True
    assert result["brier_score"] >= 0


def test_short_outcome_earns_when_market_falls():
    result = score_outcome("SHORT", 100, 98, 60, 0.1, 0.8, 0.1)
    assert result["actual_direction"] == "DOWN"
    assert abs(result["realized_net_return"] - 0.014) < 1e-12
    assert result["was_directionally_correct"] is True


def test_wait_has_no_simulated_exposure():
    result = score_outcome("WAIT", 100, 103, 60, 0.2, 0.2, 0.6)
    assert result["realized_net_return"] == 0
    assert result["actual_direction"] == "UP"
    assert result["was_directionally_correct"] is False
