import pytest

from atlas5.market_data import Candle, DataError, parse_kraken_ohlc, validate_candle


def payload():
    return {
        "error": [],
        "result": {
            "XXBTZUSD": [
                [1700000000, "100", "110", "95", "105", "103", "12.5", 42],
                [1700003600, "105", "115", "101", "112", "109", "8.0", 31],
                [1700007200, "112", "120", "111", "118", "116", "2.0", 8],
            ],
            "last": 1700007200,
        },
    }


def test_parser_excludes_current_incomplete_candle_and_maps_pair():
    candles = parse_kraken_ohlc(payload(), "XBT/USD", 60)
    assert len(candles) == 2
    assert candles[0].pair == "XBT/USD"
    assert candles[0].venue == "kraken"
    assert candles[0].close == 105
    assert candles[1].trade_count == 31


def test_parser_rejects_api_errors():
    with pytest.raises(DataError, match="Kraken API error"):
        parse_kraken_ohlc({"error": ["EGeneral:Temporary"]}, "XBT/USD", 60)


def test_parser_rejects_invalid_ohlc():
    data = payload()
    data["result"]["XXBTZUSD"][0][2] = "90"
    with pytest.raises(DataError, match="high"):
        parse_kraken_ohlc(data, "XBT/USD", 60)


def test_validation_rejects_nan():
    candle = Candle("kraken", "XBT/USD", 60, "2024-01-01T00:00:00+00:00",
                    float("nan"), 2, 1, 1.5, 1.5, 1, 2)
    with pytest.raises(DataError, match="non-finite"):
        validate_candle(candle)


def test_parser_rejects_missing_result_series():
    with pytest.raises(DataError, match="exactly one"):
        parse_kraken_ohlc({"error": [], "result": {"last": 1}},
                          "XBT/USD", 60)



def test_empty_github_variables_use_safe_defaults(monkeypatch):
    import atlas5.market_data as market_data

    calls = []

    class FakeDB:
        def __init__(self, url, key):
            assert url == "https://example.supabase.co"
            assert key == "test-service-key"

        def upsert_candles(self, candles):
            return len(candles)

        def insert_run(self, row):
            calls.append(("run", row["status"]))

        def cleanup(self, candle_days, run_days):
            calls.append(("cleanup", candle_days, run_days))

    monkeypatch.setattr(market_data, "SupabaseRest", FakeDB)
    monkeypatch.setattr(
        market_data, "fetch_kraken_ohlc",
        lambda pair, interval: calls.append((pair, interval)) or [],
    )
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    for name in (
        "ATLAS5_PAIRS", "ATLAS5_INTERVALS",
        "ATLAS5_RETENTION_DAYS", "ATLAS5_RUN_RETENTION_DAYS",
    ):
        monkeypatch.setenv(name, "")

    result = market_data.run_ingestion()

    assert result == {"candles_upserted": 0, "errors": 0}
    assert [item for item in calls if len(item) == 2 and item[0] in ("XBT/USD", "ETH/USD", "SOL/USD", "SUI/USD", "HYPE/USD", "NEAR/USD", "DOGE/USD", "LINK/USD")] == [
        ("XBT/USD", 60), ("XBT/USD", 240), ("XBT/USD", 1440),
        ("ETH/USD", 60), ("ETH/USD", 240), ("ETH/USD", 1440),
        ("SOL/USD", 60), ("SOL/USD", 240), ("SOL/USD", 1440),
        ("SUI/USD", 60), ("SUI/USD", 240), ("SUI/USD", 1440),
        ("HYPE/USD", 60), ("HYPE/USD", 240), ("HYPE/USD", 1440),
        ("NEAR/USD", 60), ("NEAR/USD", 240), ("NEAR/USD", 1440),
        ("DOGE/USD", 60), ("DOGE/USD", 240), ("DOGE/USD", 1440),
        ("LINK/USD", 60), ("LINK/USD", 240), ("LINK/USD", 1440),
    ]
    assert ("cleanup", 36500, 90) in calls



def test_market_data_audit_reports_gaps_but_passes_fresh_aligned_data(monkeypatch):
    from datetime import datetime, timezone
    import atlas5.market_data as market_data

    now = datetime.now(timezone.utc)
    rows_by_interval = {}
    for interval in (60, 240, 1440):
        seconds = interval * 60
        open_epoch = int(now.timestamp()) // seconds * seconds
        latest = datetime.fromtimestamp(open_epoch, timezone.utc).isoformat()
        previous = datetime.fromtimestamp(open_epoch - seconds * 2, timezone.utc).isoformat()
        rows_by_interval[interval] = [
            {"open_time": previous, "trade_count": 1},
            {"open_time": latest, "trade_count": 1},
        ]

    class FakeDB:
        def __init__(self, url, key):
            pass

        def read_rows(self, table, filters):
            return rows_by_interval[int(filters["interval_minutes"].split(".")[1])]

    monkeypatch.setattr(market_data, "SupabaseRest", FakeDB)
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    monkeypatch.setenv("ATLAS5_PAIRS", "XBT/USD")
    monkeypatch.setenv("ATLAS5_INTERVALS", "60,240,1440")

    result = market_data.audit_market_data()

    assert result["status"] == "success"
    assert result["checks"]["XBT/USD/60"]["gaps_over_interval"] == 1
    assert result["checks"]["XBT/USD/60"]["stale"] is False
    assert result["gap_policy"].startswith("reported_only")


def test_market_data_audit_fails_when_active_pair_has_no_recent_candles(monkeypatch):
    import atlas5.market_data as market_data

    class FakeDB:
        def __init__(self, url, key):
            pass

        def read_rows(self, table, filters):
            return []

    monkeypatch.setattr(market_data, "SupabaseRest", FakeDB)
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    monkeypatch.setenv("ATLAS5_PAIRS", "XBT/USD")
    monkeypatch.setenv("ATLAS5_INTERVALS", "60")

    with pytest.raises(DataError, match="missing or stale"):
        market_data.audit_market_data()


def test_partial_ingestion_is_recorded_and_fails_the_workflow(monkeypatch):
    import atlas5.market_data as market_data

    calls = []

    class FakeDB:
        def __init__(self, url, key):
            pass

        def upsert_candles(self, candles):
            return len(candles)

        def insert_run(self, row):
            calls.append(("run", row["status"], row["candles_upserted"]))

        def cleanup(self, candle_days, run_days):
            calls.append(("cleanup", candle_days, run_days))

    monkeypatch.setattr(market_data, "SupabaseRest", FakeDB)
    monkeypatch.setattr(
        market_data, "fetch_kraken_ohlc",
        lambda pair, interval: (_ for _ in ()).throw(DataError("temporary feed failure"))
        if pair == "XBT/USD" and interval == 60 else [object()],
    )
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    monkeypatch.setenv("ATLAS5_PAIRS", "XBT/USD")
    monkeypatch.setenv("ATLAS5_INTERVALS", "60,240")

    with pytest.raises(DataError, match="temporary feed failure"):
        market_data.run_ingestion()

    assert ("run", "partial", 1) in calls
    assert ("cleanup", 36500, 90) in calls


def test_postgrest_timestamp_filter_encodes_utc_plus_sign():
    from urllib.parse import quote

    timestamp = "2025-01-01T00:00:00+00:00"
    assert quote(timestamp, safe=":-.TZ") == "2025-01-01T00:00:00%2B00:00"


def test_parser_skips_zero_trade_rows_instead_of_fabricating_prices():
    data = payload()
    data["result"]["XXBTZUSD"][0][1:8] = ["0", "0", "0", "0", "0", "0", 0]
    candles = parse_kraken_ohlc(data, "XBT/USD", 60)
    assert len(candles) == 1
    assert candles[0].close == 112
