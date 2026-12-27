
"""PLAYBOY EA - Multi-Timeframe Analysis Engine.

Combines validated historical candle data into a descriptive
cross-timeframe market context report.
"""

from typing import Mapping, Sequence

from .indicators import calculate_indicators
from .market_data import (
    Candle,
    SUPPORTED_TIMEFRAMES,
    validate_candles,
)
from .market_structure import find_structure_breaks


TIMEFRAME_ORDER = (
    "M1", "M5", "M15", "M30",
    "H1", "H4", "D1", "W1", "MN",
)


def _latest_value(values):
    for value in reversed(values):
        if value is not None:
            return float(value)
    return None


def _classify_trend(latest_close, ema20, ema50):
    if ema20 is None or ema50 is None or latest_close is None:
        return "INSUFFICIENT_DATA"

    if ema20 > ema50 and latest_close > ema20:
        return "BULLISH"

    if ema20 < ema50 and latest_close < ema20:
        return "BEARISH"

    return "NEUTRAL"


def analyse_timeframe(candles: Sequence[Candle]) -> dict:
    """Analyse one timeframe using historical candles."""

    if not candles:
        raise ValueError("A timeframe requires at least one candle")

    validate_candles(list(candles))
    indicators = calculate_indicators(candles)

    latest_close = float(candles[-1].close)
    ema20 = _latest_value(indicators["ema_20"])
    ema50 = _latest_value(indicators["ema_50"])
    rsi14 = _latest_value(indicators["rsi_14"])
    macd_histogram = _latest_value(
        indicators["macd_histogram"]
    )

    breaks = find_structure_breaks(candles)
    latest_break = None

    if breaks:
        event = breaks[-1]
        latest_break = {
            "direction": event.direction,
            "level": float(event.level),
            "pivot_index": event.pivot_index,
            "break_index": event.break_index,
        }

    return {
        "symbol": candles[0].symbol.strip().upper(),
        "timeframe": candles[0].timeframe.strip().upper(),
        "candle_count": len(candles),
        "latest_timestamp": candles[-1].timestamp,
        "latest_close": latest_close,
        "trend": _classify_trend(
            latest_close, ema20, ema50
        ),
        "ema_20": ema20,
        "ema_50": ema50,
        "rsi_14": rsi14,
        "macd_histogram": macd_histogram,
        "latest_structure_break": latest_break,
        "history_status": (
            "READY" if len(candles) >= 50 else "LIMITED"
        ),
    }


def analyse_multiple_timeframes(
    market_data: Mapping[str, Sequence[Candle]],
    minimum_agreement: float = 0.60,
) -> dict:
    """Compare available timeframes for one market symbol."""

    if not isinstance(market_data, Mapping) or not market_data:
        raise ValueError(
            "At least one timeframe dataset is required"
        )

    if (
        isinstance(minimum_agreement, bool)
        or not isinstance(minimum_agreement, (int, float))
        or not 0.5 < minimum_agreement <= 1.0
    ):
        raise ValueError(
            "minimum_agreement must be greater than 0.5 and at most 1"
        )

    normalized = {}

    for raw_timeframe, candles in market_data.items():
        if not isinstance(raw_timeframe, str):
            raise ValueError("Timeframe keys must be text")

        timeframe = raw_timeframe.strip().upper()

        if timeframe not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe: {raw_timeframe}"
            )

        if timeframe in normalized:
            raise ValueError(
                f"Duplicate timeframe: {timeframe}"
            )

        if not candles:
            raise ValueError(
                f"No candles supplied for {timeframe}"
            )

        series = list(candles)
        validate_candles(series)

        if any(
            candle.timeframe.strip().upper() != timeframe
            for candle in series
        ):
            raise ValueError(
                f"Candle timeframe does not match dataset key {timeframe}"
            )

        normalized[timeframe] = series

    symbols = {
        series[0].symbol.strip().upper()
        for series in normalized.values()
    }

    if len(symbols) != 1:
        raise ValueError(
            "All timeframes must belong to the same symbol"
        )

    symbol = next(iter(symbols))
    reports = {}

    for timeframe in TIMEFRAME_ORDER:
        if timeframe in normalized:
            reports[timeframe] = analyse_timeframe(
                normalized[timeframe]
            )

    counts = {
        "BULLISH": 0,
        "BEARISH": 0,
        "NEUTRAL": 0,
        "INSUFFICIENT_DATA": 0,
    }

    for report in reports.values():
        counts[report["trend"]] += 1

    directional_total = (
        counts["BULLISH"] + counts["BEARISH"]
    )

    dominant_count = max(
        counts["BULLISH"],
        counts["BEARISH"],
    )

    agreement = (
        dominant_count / directional_total
        if directional_total
        else 0.0
    )

    if (
        directional_total == 0
        or agreement < minimum_agreement
    ):
        overall_context = "MIXED"
    elif counts["BULLISH"] > counts["BEARISH"]:
        overall_context = "BULLISH_ALIGNMENT"
    else:
        overall_context = "BEARISH_ALIGNMENT"

    return {
        "symbol": symbol,
        "overall_context": overall_context,
        "directional_agreement": round(agreement, 4),
        "minimum_agreement": float(minimum_agreement),
        "timeframes_analyzed": list(reports.keys()),
        "timeframe_count": len(reports),
        "trend_counts": counts,
        "timeframes": reports,
        "interpretation": (
            "Descriptive historical analysis only. "
            "Alignment is not a probability, forecast, "
            "or trade instruction."
        ),
    }
