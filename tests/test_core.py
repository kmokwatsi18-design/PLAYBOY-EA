
"""PLAYBOY EA - Core Engine Automated Tests"""

import pytest

from backend.core.market_data import Candle, validate_candles
from backend.core.market_structure import (
    find_confirmed_swings,
    find_structure_breaks,
)
from backend.core.indicators import (
    sma,
    ema,
    rsi,
    atr,
    macd,
    bollinger_bands,
    calculate_indicators,
)
from backend.core.liquidity import (
    detect_liquidity_levels,
    detect_liquidity_sweeps,
    analyse_liquidity,
)


# --------------------------------------------------
# TEST DATA
# --------------------------------------------------

def make_candle(
    index,
    high,
    low,
    close,
    open_price=None
):
    if open_price is None:
        open_price = (high + low) / 2

    return Candle(
        symbol="TEST",
        timeframe="M5",
        timestamp=f"2026-01-01T00:{index:02d}:00+00:00",
        open=open_price,
        high=high,
        low=low,
        close=close,
        volume=100.0,
    )


# --------------------------------------------------
# MARKET DATA TESTS
# --------------------------------------------------

def test_valid_candle():
    item = make_candle(0, 12, 8, 10)

    assert item.validate() is True


def test_valid_candle_sequence():
    candles = [
        make_candle(0, 12, 8, 10),
        make_candle(1, 13, 9, 11),
    ]

    assert validate_candles(candles) == candles


def test_invalid_candle_is_rejected():
    item = Candle(
        symbol="TEST",
        timeframe="M5",
        timestamp="2026-01-01T00:00:00+00:00",
        open=9,
        high=10,
        low=8,
        close=11,
        volume=100,
    )

    with pytest.raises(ValueError):
        item.validate()


def test_out_of_order_candles_are_rejected():
    candles = [
        make_candle(1, 12, 8, 10),
        make_candle(0, 13, 9, 11),
    ]

    with pytest.raises(ValueError):
        validate_candles(candles)


# --------------------------------------------------
# MARKET STRUCTURE TESTS
# --------------------------------------------------

def test_confirmed_swing_high_is_detected():
    candles = [
        make_candle(0, 10, 8, 9),
        make_candle(1, 12, 9, 11),
        make_candle(2, 11, 8.5, 10),
        make_candle(3, 13, 9, 12),
        make_candle(4, 12, 9, 10),
    ]

    swings = find_confirmed_swings(
        candles,
        left=1,
        right=1,
    )

    assert any(
        swing.index == 1 and swing.kind == "HIGH"
        for swing in swings
    )


def test_bullish_structure_break_is_detected():
    candles = [
        make_candle(0, 10, 8, 9),
        make_candle(1, 12, 9, 11),
        make_candle(2, 11, 8.5, 10),
        make_candle(3, 13, 9, 12.5),
        make_candle(4, 12, 9, 10),
    ]

    breaks = find_structure_breaks(
        candles,
        left=1,
        right=1,
    )

    assert any(
        event.direction == "BULLISH"
        and event.level == 12
        and event.break_index == 3
        for event in breaks
    )


# --------------------------------------------------
# TECHNICAL INDICATOR TESTS
# --------------------------------------------------

def test_sma_calculation():
    result = sma([1, 2, 3, 4], 3)

    assert result[:2] == [None, None]
    assert result[2:] == pytest.approx([2, 3])


def test_ema_calculation():
    result = ema([1, 2, 3, 4], 2)

    assert result[0] is None
    assert result[1:] == pytest.approx([1.5, 2.5, 3.5])


def test_rsi_on_rising_prices():
    result = rsi([10, 11, 12, 13], 2)

    assert result[2] == pytest.approx(100)
    assert result[3] == pytest.approx(100)


def test_rsi_on_flat_prices():
    result = rsi([5, 5, 5], 2)

    assert result[2] == pytest.approx(50)


def test_atr_calculation():
    candles = [
        make_candle(0, 11, 9, 10),
        make_candle(1, 13, 10, 12),
        make_candle(2, 14, 12, 13),
    ]

    result = atr(candles, 2)

    assert result[0] is None
    assert result[1] == pytest.approx(2.5)
    assert result[2] == pytest.approx(2.25)


def test_macd_output_structure():
    prices = [float(i) for i in range(1, 61)]

    macd_line, signal_line, histogram = macd(prices)

    assert len(macd_line) == 60
    assert len(signal_line) == 60
    assert len(histogram) == 60

    assert macd_line[24] is None
    assert macd_line[25] is not None
    assert signal_line[33] is not None
    assert histogram[33] is not None


def test_bollinger_bands():
    upper, middle, lower = bollinger_bands(
        [1, 2, 3],
        period=3,
        deviations=2,
    )

    assert middle[2] == pytest.approx(2)
    assert upper[2] > middle[2]
    assert lower[2] < middle[2]


def test_invalid_indicator_period_is_rejected():
    with pytest.raises(ValueError):
        sma([1, 2, 3], 0)


def test_complete_indicator_engine():
    candles = []

    for i in range(60):
        price = 100 + i

        candles.append(
            make_candle(
                i,
                price + 2,
                price - 2,
                price,
            )
        )

    result = calculate_indicators(candles)

    expected_keys = [
        "sma_20",
        "sma_50",
        "ema_20",
        "ema_50",
        "rsi_14",
        "atr_14",
        "macd",
        "macd_signal",
        "macd_histogram",
        "bollinger_upper",
        "bollinger_middle",
        "bollinger_lower",
    ]

    for key in expected_keys:
        assert key in result
        assert len(result[key]) == 60


# --------------------------------------------------
# LIQUIDITY ENGINE TESTS
# --------------------------------------------------

def liquidity_sample():
    return [
        make_candle(0, 10, 8, 9),
        make_candle(1, 12, 9, 11),
        make_candle(2, 11, 8.5, 9.5),
        make_candle(3, 12.1, 9, 11),
        make_candle(4, 11, 8.5, 9.5),
        make_candle(5, 12.4, 9, 11.5),
    ]


def test_equal_high_liquidity_is_detected():
    candles = liquidity_sample()

    levels = detect_liquidity_levels(
        candles,
        tolerance=0.2,
        left=1,
        right=1,
        minimum_touches=2,
    )

    buy_levels = [
        level for level in levels
        if level.kind == "HIGH"
    ]

    assert len(buy_levels) == 1
    assert buy_levels[0].touches == 2
    assert buy_levels[0].price == pytest.approx(12.05)


def test_liquidity_sweep_is_detected():
    candles = liquidity_sample()

    levels = detect_liquidity_levels(
        candles,
        tolerance=0.2,
        left=1,
        right=1,
        minimum_touches=2,
    )

    sweeps = detect_liquidity_sweeps(
        candles,
        levels,
    )

    assert any(
        sweep.kind == "BUY_SIDE"
        and sweep.bias == "BEARISH"
        and sweep.candle_index == 5
        for sweep in sweeps
    )


def test_complete_liquidity_analysis():
    result = analyse_liquidity(
        liquidity_sample(),
        tolerance=0.2,
        left=1,
        right=1,
        minimum_touches=2,
    )

    assert result["total_levels"] >= 1
    assert result["total_sweeps"] >= 1
    assert len(result["buy_side_levels"]) >= 1


def test_invalid_liquidity_tolerance_is_rejected():
    with pytest.raises(ValueError):
        detect_liquidity_levels(
            liquidity_sample(),
            tolerance=-1,
        )
