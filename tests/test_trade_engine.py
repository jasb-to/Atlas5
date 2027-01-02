from datetime import datetime, timedelta, timezone
import math

from atlas5.research import Bar
from atlas5.trade_engine import build_trade_plan, manage_open_trade, _barrier_result

def bars(count=260):
    result=[]
    price=100.0
    start=datetime(2026,1,1,tzinfo=timezone.utc)
    for i in range(count):
        step=0.0015*math.sin(i/5)+0.0005*math.cos(i/13)
        price*=1+step
        result.append(Bar(start+timedelta(hours=4*i),price*0.999,price*1.008,
                          price*0.992,price,1000+100*math.sin(i/7)))
    return result

def test_same_candle_stop_and_target_is_scored_as_stop():
    path=[Bar(datetime.now(timezone.utc),100,110,90,105,1)]
    assert _barrier_result(path,100,"LONG",0.05,0.05)==("STOP",-0.05)

def test_trade_plan_never_returns_arbitrary_multiple_targets():
    result=build_trade_plan(bars(), "LONG", cost_bps=20)
    assert "ready" in result
    if result["ready"]:
        assert result["entry"] > result["stop"] > 0
        assert result["target1"] > result["entry"]
        assert result["target1_hit_probability"] >= 0.40
        assert result["expected_net_return"] > 0
        assert result["method"] == "matured_nearest_state_OHLC_barrier_quantiles_v1"

def test_short_plan_levels_are_directionally_valid():
    result=build_trade_plan(bars(), "SHORT", cost_bps=20)
    assert "ready" in result
    if result["ready"]:
        assert result["stop"] > result["entry"] > result["target1"] > 0

def test_management_never_widens_stop():
    history=bars(80)
    result=manage_open_trade(history,"LONG",history[-20].close,history[-20].close*0.97,
                             history[-20].close*1.03,history[-20].close*1.06)
    assert result["action"] in {"EXIT","TAKE_PARTIAL","MANAGE","WAIT"}
    if "stop" in result:
        assert result["stop"] >= history[-20].close*0.97

def test_management_waits_instead_of_bridging_a_missing_4h_candle():
    history = bars(80)
    item = history[-5]
    history[-5] = Bar(item.time + timedelta(hours=8), item.open, item.high,
                      item.low, item.close, item.volume)
    result = manage_open_trade(history, "LONG", 100, 97, 103)
    assert result == {"action": "WAIT", "reason": "gapped_management_history"}


def test_trade_plan_rejects_gapped_current_feature_window():
    history = bars(260)
    item = history[200]
    history[200] = Bar(item.time + timedelta(hours=8), item.open, item.high,
                       item.low, item.close, item.volume)
    result = build_trade_plan(history, "LONG")
    assert result["ready"] is False
    assert result["reason"] == "insufficient_features"


def test_managed_trade_rejects_gapped_forward_path():
    from atlas5.trade_engine import simulate_managed_trade

    history = bars(30)
    start = history[-1].time
    future = [
        Bar(start + timedelta(hours=4), 100, 101, 99, 100, 1000),
        Bar(start + timedelta(hours=12), 100, 102, 99, 101, 1000),
    ]
    plan = {"ready": True, "side": "LONG", "entry": 100, "stop": 98,
            "target1": 101, "target2": None, "risk_pct": 0.02,
            "target1_gross_pct": 0.01, "atr": 1.0}
    result = simulate_managed_trade(history, future, plan)
    assert result == {"filled": False, "reason": "gapped_future_path"}


def test_trailing_stop_uses_prior_candles_not_current_candle_extreme():
    start=datetime(2026,1,1,tzinfo=timezone.utc)
    history=[Bar(start+timedelta(hours=4*i),100,100.5,99.5,100,1000) for i in range(30)]
    # The final candle rallies through TP1 and retraces. A trail created from
    # this candle's high must not be retroactively tested against its low.
    previous=history[-1]
    history[-1]=Bar(previous.time,100,120,99.5,119,1000)
    result=manage_open_trade(history,"LONG",100,90,110,115)
    assert result["action"] == "TAKE_PARTIAL"
    assert result["peak_price"] == 120

def test_managed_trade_books_partial_profit_and_second_target_after_costs():
    from atlas5.trade_engine import simulate_managed_trade
    start=datetime(2026,1,1,tzinfo=timezone.utc)
    history=[Bar(start+timedelta(hours=4*i),100,100.5,99.5,100,1000) for i in range(30)]
    future=[
        Bar(start+timedelta(hours=4*30),100,101.5,99.5,101.2,1000),
        Bar(start+timedelta(hours=4*31),101.2,102.5,100.5,102.2,1000),
    ]
    plan={"ready":True,"side":"LONG","entry":100,"stop":98,
          "target1":101,"target2":102,"risk_pct":0.02,
          "target1_gross_pct":0.01,"atr":1.0}
    result=simulate_managed_trade(history,future,plan,cost_bps=60)
    assert result["filled"] is True
    assert result["partial_taken"] is True
    assert result["exit_reason"] == "empirical_second_target_reached"
    assert abs(result["net_return"]-0.009) < 1e-9

def test_walk_forward_trade_backtest_returns_dynamic_and_comparator_metrics():
    from atlas5.trade_engine import walk_forward_trade_backtest
    result=walk_forward_trade_backtest(bars(260),cost_bps=60,stride_bars=24)
    assert result["method"] == "rolling_origin_dynamic_ohlc_v1"
    assert set(result["dynamic_exit"]) == set(result["fixed_target"]) == set(result["hold_to_horizon"])
    assert result["stride_bars"] == 24


def test_trade_backtest_uses_same_btc_context_as_live_inference(monkeypatch):
    from atlas5 import research, trade_engine
    seen = []

    def fake_predict(history, cost_bps, btc_bars=None):
        seen.append(btc_bars)
        return {"ready": False, "reason": "test_stub"}

    monkeypatch.setattr(research, "predict", fake_predict)
    alt = bars(220)
    btc = bars(220)
    trade_engine.walk_forward_trade_backtest(alt, cost_bps=60, stride_bars=48, btc_bars=btc)
    assert seen
    assert all(item is btc for item in seen)
