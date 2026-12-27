
"""PLAYBOY EA - Technical Indicators Engine"""

from math import isfinite, sqrt
from typing import Optional, Sequence

from .market_data import Candle, validate_candles


IndicatorSeries = list[Optional[float]]


def _check_period(period: int):
    if not isinstance(period, int) or period < 1:
        raise ValueError("Period must be a positive integer")


def _check_values(values: Sequence[float]):
    if not all(isfinite(float(value)) for value in values):
        raise ValueError("Indicator input contains invalid values")


def sma(values: Sequence[float], period: int) -> IndicatorSeries:
    """Simple Moving Average."""
    _check_period(period)
    _check_values(values)

    result = [None] * len(values)

    for i in range(period - 1, len(values)):
        window = values[i - period + 1:i + 1]
        result[i] = sum(window) / period

    return result


def ema(values: Sequence[float], period: int) -> IndicatorSeries:
    """Exponential Moving Average, seeded with an SMA."""
    _check_period(period)
    _check_values(values)

    result = [None] * len(values)

    if len(values) < period:
        return result

    multiplier = 2 / (period + 1)
    previous = sum(values[:period]) / period
    result[period - 1] = previous

    for i in range(period, len(values)):
        previous = (
            values[i] * multiplier
            + previous * (1 - multiplier)
        )
        result[i] = previous

    return result


def rsi(values: Sequence[float], period: int = 14) -> IndicatorSeries:
    """Relative Strength Index using Wilder smoothing."""
    _check_period(period)
    _check_values(values)

    result = [None] * len(values)

    if len(values) <= period:
        return result

    gains = []
    losses = []

    for i in range(1, period + 1):
        change = values[i] - values[i - 1]
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))

    average_gain = sum(gains) / period
    average_loss = sum(losses) / period

    def calculate_value(gain, loss):
        if gain == 0 and loss == 0:
            return 50.0
        if loss == 0:
            return 100.0
        if gain == 0:
            return 0.0

        relative_strength = gain / loss
        return 100 - (100 / (1 + relative_strength))

    result[period] = calculate_value(
        average_gain, average_loss
    )

    for i in range(period + 1, len(values)):
        change = values[i] - values[i - 1]
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        average_gain = (
            average_gain * (period - 1) + gain
        ) / period

        average_loss = (
            average_loss * (period - 1) + loss
        ) / period

        result[i] = calculate_value(
            average_gain, average_loss
        )

    return result


def true_range(candles: Sequence[Candle]) -> list[float]:
    """Calculate True Range for each candle."""
    validate_candles(candles)

    result = []

    for i, candle in enumerate(candles):
        if i == 0:
            value = candle.high - candle.low
        else:
            previous_close = candles[i - 1].close

            value = max(
                candle.high - candle.low,
                abs(candle.high - previous_close),
                abs(candle.low - previous_close)
            )

        result.append(value)

    return result


def atr(
    candles: Sequence[Candle],
    period: int = 14
) -> IndicatorSeries:
    """Average True Range using Wilder smoothing."""
    _check_period(period)

    ranges = true_range(candles)
    result = [None] * len(ranges)

    if len(ranges) < period:
        return result

    previous = sum(ranges[:period]) / period
    result[period - 1] = previous

    for i in range(period, len(ranges)):
        previous = (
            previous * (period - 1) + ranges[i]
        ) / period

        result[i] = previous

    return result


def macd(
    values: Sequence[float],
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9
):
    """Moving Average Convergence Divergence."""
    _check_period(fast_period)
    _check_period(slow_period)
    _check_period(signal_period)
    _check_values(values)

    if fast_period >= slow_period:
        raise ValueError("Fast period must be smaller than slow period")

    fast_line = ema(values, fast_period)
    slow_line = ema(values, slow_period)

    macd_line = [None] * len(values)

    for i in range(len(values)):
        if fast_line[i] is not None and slow_line[i] is not None:
            macd_line[i] = fast_line[i] - slow_line[i]

    valid_values = [
        value for value in macd_line if value is not None
    ]

    valid_signal = ema(valid_values, signal_period)
    signal_line = [None] * len(values)

    valid_index = 0

    for i, value in enumerate(macd_line):
        if value is not None:
            signal_line[i] = valid_signal[valid_index]
            valid_index += 1

    histogram = [None] * len(values)

    for i in range(len(values)):
        if macd_line[i] is not None and signal_line[i] is not None:
            histogram[i] = macd_line[i] - signal_line[i]

    return macd_line, signal_line, histogram


def bollinger_bands(
    values: Sequence[float],
    period: int = 20,
    deviations: float = 2.0
):
    """Bollinger Bands using population standard deviation."""
    _check_period(period)
    _check_values(values)

    if not isfinite(deviations) or deviations <= 0:
        raise ValueError("Deviations must be positive")

    middle = sma(values, period)
    upper = [None] * len(values)
    lower = [None] * len(values)

    for i in range(period - 1, len(values)):
        window = values[i - period + 1:i + 1]
        average = middle[i]

        variance = sum(
            (value - average) ** 2 for value in window
        ) / period

        standard_deviation = sqrt(variance)

        upper[i] = average + deviations * standard_deviation
        lower[i] = average - deviations * standard_deviation

    return upper, middle, lower


def calculate_indicators(
    candles: Sequence[Candle]
) -> dict:
    """Calculate the complete indicator set for candle history."""
    validate_candles(candles)

    closes = [candle.close for candle in candles]

    macd_line, signal_line, histogram = macd(closes)

    upper, middle, lower = bollinger_bands(closes)

    return {
        "sma_20": sma(closes, 20),
        "sma_50": sma(closes, 50),
        "ema_20": ema(closes, 20),
        "ema_50": ema(closes, 50),
        "rsi_14": rsi(closes, 14),
        "atr_14": atr(candles, 14),
        "macd": macd_line,
        "macd_signal": signal_line,
        "macd_histogram": histogram,
        "bollinger_upper": upper,
        "bollinger_middle": middle,
        "bollinger_lower": lower
    }
