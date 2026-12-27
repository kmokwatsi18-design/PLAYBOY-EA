
"""PLAYBOY EA - Multi-Timeframe Engine Tests."""

import pytest

from backend.core.market_data import Candle
from backend.core.multi_timeframe import (
    analyse_timeframe,
    analyse_multiple_timeframes,
)


def make_candles(timeframe="M5", count=70, direction="UP"):
    """Generate deterministic historical test candles."""

    candles = []

    for i in range(count):
        if direction == "UP":
            price = 100 + (i * 0.5)
        elif direction == "DOWN":
            price = 150 - (i * 0.5)
        else:
            price = 100

        day = 1 + (i // 288)
        hour = (i // 12) % 24
        minute = (i % 12) * 5

        candles.append(
            Candle(
                symbol="EURUSD",
                timeframe=timeframe,
                timestamp=(
                    f"2026-01-{day:02d}"
                    f"T{hour:02d}:{minute:02d}:00+00:00"
                ),
                open=price,
                high=price + 0.3,
                low=price - 0.3,
                close=price + 0.1,
                volume=100,
            )
        )

    return candles


def test_single_timeframe_analysis():
    result = analyse_timeframe(make_candles())

    assert result["symbol"] == "EURUSD"
    assert result["timeframe"] == "M5"
    assert result["candle_count"] == 70
    assert result["trend"] == "BULLISH"
    assert result["history_status"] == "READY"


def test_single_timeframe_contains_indicators():
    result = analyse_timeframe(make_candles())

    indicators = result["indicators"]

    assert indicators["ema_20"] is not None
    assert indicators["ema_50"] is not None
    assert indicators["rsi_14"] is not None
    assert indicators["atr_14"] is not None
    assert indicators["macd_histogram"] is not None


def test_short_history_is_marked_limited():
    result = analyse_timeframe(make_candles(count=20))

    assert result["history_status"] == "LIMITED"
    assert result["trend"] == "INSUFFICIENT_DATA"


def test_empty_timeframe_is_rejected():
    with pytest.raises(ValueError):
        analyse_timeframe([])


def test_multiple_timeframe_analysis():
    market_data = {
        "M5": make_candles("M5"),
        "M15": make_candles("M15"),
        "H1": make_candles("H1"),
    }

    result = analyse_multiple_timeframes(market_data)

    assert result["symbol"] == "EURUSD"
    assert result["timeframe_count"] == 3
    assert result["overall_context"] == "BULLISH_ALIGNMENT"
    assert result["directional_agreement"] == 1.0


def test_all_nine_timeframes_are_supported():
    timeframes = [
        "M1", "M5", "M15", "M30",
        "H1", "H4", "D1", "W1", "MN",
    ]

    market_data = {
        timeframe: make_candles(timeframe)
        for timeframe in timeframes
    }

    result = analyse_multiple_timeframes(market_data)

    assert result["timeframe_count"] == 9
    assert result["timeframes_analyzed"] == timeframes


def test_mixed_trends_are_identified():
    market_data = {
        "M5": make_candles("M5", direction="UP"),
        "M15": make_candles("M15", direction="DOWN"),
        "H1": make_candles("H1", direction="UP"),
    }

    result = analyse_multiple_timeframes(
        market_data,
        minimum_agreement=0.70,
    )

    assert result["overall_context"] == "MIXED"
    assert result["trend_counts"]["BULLISH"] == 2
    assert result["trend_counts"]["BEARISH"] == 1


def test_unsupported_timeframe_is_rejected():
    with pytest.raises(ValueError, match="Unsupported timeframe"):
        analyse_multiple_timeframes({
            "M2": make_candles("M2")
        })


def test_empty_market_data_is_rejected():
    with pytest.raises(ValueError):
        analyse_multiple_timeframes({})


def test_different_symbols_are_rejected():
    eurusd = make_candles("M5")

    gbpusd = [
        Candle(
            symbol="GBPUSD",
            timeframe="H1",
            timestamp=candle.timestamp,
            open=candle.open,
            high=candle.high,
            low=candle.low,
            close=candle.close,
            volume=candle.volume,
        )
        for candle in make_candles("H1")
    ]

    with pytest.raises(ValueError, match="same symbol"):
        analyse_multiple_timeframes({
            "M5": eurusd,
            "H1": gbpusd,
        })


def test_timeframe_mismatch_is_rejected():
    with pytest.raises(ValueError, match="does not match"):
        analyse_multiple_timeframes({
            "H1": make_candles("M5")
        })


def test_invalid_agreement_threshold_is_rejected():
    with pytest.raises(ValueError):
        analyse_multiple_timeframes(
            {"M5": make_candles()},
            minimum_agreement=0.5,
        )


def test_analysis_is_descriptive_not_a_trade_instruction():
    result = analyse_multiple_timeframes({
        "M5": make_candles("M5"),
    })

    assert "Historical technical analysis only" in (
        result["interpretation"]
    )
