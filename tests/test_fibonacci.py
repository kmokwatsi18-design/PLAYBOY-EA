"""PLAYBOY EA - Fibonacci Engine Automated Tests."""

import pytest

from backend.core.market_data import Candle
from backend.core.fibonacci import (
    analyse_fibonacci,
    analyze_fibonacci,
)


def make_candle(index, high, low, close):
    return Candle(
        symbol="EURUSD",
        timeframe="M5",
        timestamp=f"2026-01-01T00:{index:02d}:00+00:00",
        open=(high + low) / 2,
        high=high,
        low=low,
        close=close,
        volume=100.0,
    )


def fibonacci_sample():
    """Create deterministic alternating confirmed swing points."""
    values = [
        (11, 9, 10),
        (12, 10, 11),
        (10, 8, 9),
        (11, 9, 10),
        (13, 10, 12),
        (12, 9, 10),
        (11, 7, 8),
        (12, 8, 11),
        (14, 10, 13),
        (13, 9, 12),
    ]

    return [
        make_candle(i, high, low, close)
        for i, (high, low, close) in enumerate(values)
    ]


def test_fibonacci_engine_returns_expected_structure():
    result = analyse_fibonacci(
        fibonacci_sample(),
        left=1,
        right=1,
    )

    assert result["engine"] == (
        "PLAYBOY EA Fibonacci Historical Structure Engine"
    )
    assert result["version"] == "1.0.0"
    assert result["scope"] == "HISTORICAL_ANALYSIS_ONLY"
    assert result["live_execution"] is False
    assert result["diagnostics"]["status"] == "READY"
    assert result["latest_leg"] is not None


def test_bullish_swing_leg_is_identified():
    result = analyse_fibonacci(
        fibonacci_sample(),
        left=1,
        right=1,
    )

    leg = result["latest_leg"]

    assert leg["direction"] == "BULLISH"
    assert leg["low"] == pytest.approx(7)
    assert leg["high"] == pytest.approx(14)
    assert leg["range"] == pytest.approx(7)


def test_bullish_retracement_calculations():
    result = analyse_fibonacci(
        fibonacci_sample(),
        left=1,
        right=1,
    )

    levels = result["latest_leg"]["retracement_levels"]

    level_50 = next(
        item for item in levels
        if item["ratio"] == 0.5
    )

    level_618 = next(
        item for item in levels
        if item["ratio"] == 0.618
    )

    assert level_50["price"] == pytest.approx(10.5)
    assert level_618["price"] == pytest.approx(9.674)


def test_bullish_extension_calculations():
    result = analyse_fibonacci(
        fibonacci_sample(),
        left=1,
        right=1,
    )

    levels = result["latest_leg"]["measured_move_extensions"]

    level_1618 = next(
        item for item in levels
        if item["ratio"] == 1.618
    )

    assert level_1618["price"] == pytest.approx(18.326)
    assert level_1618["extension_basis"] == "IMPULSE_ORIGIN"


def test_pivot_confirmation_index_is_reported():
    result = analyse_fibonacci(
        fibonacci_sample(),
        left=1,
        right=1,
    )

    leg = result["latest_leg"]

    assert leg["end_index"] == 8
    assert leg["end_confirmation_index"] == 9
    assert leg["end_confirmation_timestamp"] == (
        "2026-01-01T00:09:00+00:00"
    )


def test_unconfirmed_latest_pivot_is_not_used():
    candles = fibonacci_sample()[:-1]

    result = analyse_fibonacci(
        candles,
        left=1,
        right=1,
    )

    assert result["latest_leg"]["end_index"] == 6
    assert result["latest_leg"]["end_index"] != 8


def test_reference_level_confluence_is_detected():
    result = analyse_fibonacci(
        fibonacci_sample(),
        left=1,
        right=1,
        confluence_tolerance=0.001,
        reference_levels={
            "TEST_REFERENCE": 9.674,
        },
    )

    reference = result["reference_level_confluence"][0]

    assert reference["reference_name"] == "TEST_REFERENCE"
    assert reference["confluence_count"] >= 1
    assert any(
        match["ratio"] == 0.618
        for match in reference["matches"]
    )


def test_custom_ratios_are_supported():
    result = analyse_fibonacci(
        fibonacci_sample(),
        left=1,
        right=1,
        retracement_ratios=(0.25, 0.5, 0.75),
        extension_ratios=(1.5, 2.0),
    )

    retracements = result["latest_leg"]["retracement_levels"]
    extensions = result["latest_leg"]["measured_move_extensions"]

    assert [item["ratio"] for item in retracements] == [
        0.25, 0.5, 0.75
    ]

    assert [item["ratio"] for item in extensions] == [
        1.5, 2.0
    ]


def test_insufficient_history_returns_diagnostic():
    candles = fibonacci_sample()[:3]

    result = analyse_fibonacci(
        candles,
        left=2,
        right=2,
    )

    assert result["latest_leg"] is None
    assert result["diagnostics"]["status"] == (
        "INSUFFICIENT_CONFIRMED_SWINGS"
    )


def test_empty_dataset_is_rejected():
    with pytest.raises(ValueError):
        analyse_fibonacci([])


def test_invalid_pivot_settings_are_rejected():
    with pytest.raises(ValueError):
        analyse_fibonacci(
            fibonacci_sample(),
            left=0,
            right=1,
        )


def test_boolean_pivot_setting_is_rejected():
    with pytest.raises(ValueError):
        analyse_fibonacci(
            fibonacci_sample(),
            left=True,
            right=1,
        )


def test_negative_confluence_tolerance_is_rejected():
    with pytest.raises(ValueError):
        analyse_fibonacci(
            fibonacci_sample(),
            left=1,
            right=1,
            confluence_tolerance=-1,
        )


def test_invalid_retracement_ratio_is_rejected():
    with pytest.raises(ValueError):
        analyse_fibonacci(
            fibonacci_sample(),
            retracement_ratios=(0.5, 1.5),
        )


def test_invalid_extension_ratio_is_rejected():
    with pytest.raises(ValueError):
        analyse_fibonacci(
            fibonacci_sample(),
            extension_ratios=(0.618, 1.618),
        )


def test_duplicate_ratios_are_rejected():
    with pytest.raises(ValueError):
        analyse_fibonacci(
            fibonacci_sample(),
            retracement_ratios=(0.5, 0.5),
        )


def test_invalid_reference_price_is_rejected():
    with pytest.raises(ValueError):
        analyse_fibonacci(
            fibonacci_sample(),
            reference_levels={
                "INVALID": -10,
            },
        )


def test_invalid_reference_name_is_rejected():
    with pytest.raises(ValueError):
        analyse_fibonacci(
            fibonacci_sample(),
            reference_levels={
                "": 10,
            },
        )


def test_american_english_alias_matches_main_function():
    candles = fibonacci_sample()

    first = analyse_fibonacci(
        candles,
        left=1,
        right=1,
    )

    second = analyze_fibonacci(
        candles,
        left=1,
        right=1,
    )

    assert first == second


def test_analysis_contains_no_trade_instructions():
    result = analyse_fibonacci(
        fibonacci_sample(),
        left=1,
        right=1,
    )

    assert result["diagnostics"]["no_trade_instruction"] is True
    assert result["scope"] == "HISTORICAL_ANALYSIS_ONLY"
    assert result["live_execution"] is False