from datetime import datetime, timedelta, timezone
import math

from atlas5.backtest import walk_forward_backtest
from atlas5.research import Bar


def test_walk_forward_backtest_uses_rolling_matured_training_only():
    bars = []
    price = 100.0
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(300):
        price *= 1 + 0.0015 * math.sin(i / 6) + 0.0005 * math.cos(i / 11)
        bars.append(Bar(start + timedelta(hours=4 * i), price, price * 1.01,
                        price * 0.99, price, 1000 + 100 * math.sin(i / 4)))
    result = walk_forward_backtest(bars)
    assert result["out_of_sample_predictions"] > 0
    assert result["test_start"] < result["test_end"]
    assert result["trades"] <= result["out_of_sample_predictions"]
    assert result["max_drawdown"] >= 0
    by_side = result["out_of_sample_by_side"]
    assert set(by_side) == {"LONG", "SHORT"}
    assert sum(item["trades"] for item in by_side.values()) == result["trades"]
    assert all(item["max_drawdown"] >= 0 for item in by_side.values())
    assert isinstance(result["directional_by_asset_regime"], dict)
    assert isinstance(result["directional_by_btc_regime"], dict)
    splits = result["directional_chronological_splits"]
    assert set(splits) == {"early", "middle", "late"}
    assert sum(sum(side["trades"] for side in split["by_side"].values())
               for split in splits.values()) == result["trades"]
    assert all(item["trades"] == 0 or item["average_net_return"] is not None
               for item in by_side.values())
    assert result["model_type"] == "regime_aware_three_expert_ensemble"
    assert set(result["expert_oos"]) == {"trend", "momentum", "mean_reversion"}
    assert all(item["trades"] >= 0 for item in result["expert_oos"].values())
    assert isinstance(result["expert_oos_by_regime"], dict)
    assert all(set(experts) == {"trend", "momentum", "mean_reversion"}
               for experts in result["expert_oos_by_regime"].values())
    adaptive = result["adaptive_meta_layer"]
    assert adaptive["method"] == "prior_regime_oos_shrunk_expert_weights_v1"
    assert adaptive["predictions"] == result["out_of_sample_predictions"]
    assert abs(sum(adaptive["mean_expert_weights"].values()) - 1.0) < 0.01
    assert "live inference remains equal-weighted" in adaptive["note"]
    assert adaptive["trades"] <= adaptive["predictions"]
    assert adaptive["average_net_return_per_prediction"] is not None
    assert adaptive["equal_weight_baseline_average_net_return_per_prediction"] is not None
    calibration = result["probability_calibration"]
    assert calibration["predictions"] == result["out_of_sample_predictions"]
    assert calibration["multiclass_brier_score"] >= 0
    assert calibration["multiclass_log_loss"] >= 0
    assert len(calibration["top_class_reliability"]) == 5
