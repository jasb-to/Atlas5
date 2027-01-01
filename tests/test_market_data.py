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
