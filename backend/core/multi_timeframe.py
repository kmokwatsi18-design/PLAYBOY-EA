
"""PLAYBOY EA - Multi-Timeframe Analysis Engine.

Combines historical candle analysis across multiple timeframes
to produce one descriptive market-context report.
"""

from typing import Mapping, Sequence

from .market_data import (
    Candle,
    SUPPORTED_TIMEFRAMES,
    validate_candles,
)
from .indicators import calculate_indicators
from .market_structure import find_structure_breaks


TIMEFRAME_ORDER = (
    "M1",
    "M5",
    "M15",
    "M30",
    "H1",
    "H4",
    "D1",
    "W1",
    "MN",
)


def _latest_valid_value(values):
    """Return the latest non-empty indicator value."""
    for value in reversed(values):
        if value is not None:
            return float(value)

    return None


def _classify_trend(
    latest_close: float,
    ema20,
    ema50,
) -> str:
    """Classify trend using price and EMA alignment."""

    if ema20 is None or ema50 is None:
        return "INSUFFICIENT_DATA"

    if latest_close > ema20 > ema50:
        return "BULLISH"

    if latest_close < ema20 < ema50:
        return "BEARISH"

    return "NEUTRAL"


def analyse_timeframe(
    candles: Sequence[Candle],
) -> dict:
    """Analyse one timeframe independently."""

    if not candles:
        raise ValueError(
            "A timeframe requires at least one candle"
        )

    candle_data = list(candles)
    validate_candles(candle_data)

    indicators = calculate_indicators(candle_data)

    latest = candle_data[-1]

    ema20 = _latest_valid_value(
        indicators["ema_20"]
    )

    ema50 = _latest_valid_value(
        indicators["ema_50"]
    )

    rsi14 = _latest_valid_value(
        indicators["rsi_14"]
    )

    atr14 = _latest_valid_value(
        indicators["atr_14"]
    )

    macd_histogram = _latest_valid_value(
        indicators["macd_histogram"]
    )

    structure_breaks = find_structure_breaks(
        candle_data
    )

    latest_break = None

    if structure_breaks:
        event = structure_breaks[-1]

        latest_break = {
            "direction": event.direction,
            "level": float(event.level),
            "pivot_index": event.pivot_index,
            "break_index": event.break_index,
        }

    trend = _classify_trend(
        float(latest.close),
        ema20,
        ema50,
    )

    return {
        "symbol": latest.symbol.strip().upper(),
        "timeframe": latest.timeframe.strip().upper(),
        "candle_count": len(candle_data),
        "latest_timestamp": latest.timestamp,
        "latest_close": float(latest.close),
        "trend": trend,
        "indicators": {
            "ema_20": ema20,
            "ema_50": ema50,
            "rsi_14": rsi14,
            "atr_14": atr14,
            "macd_histogram": macd_histogram,
        },
        "latest_structure_break": latest_break,
        "history_status": (
            "READY"
            if len(candle_data) >= 50
            else "LIMITED"
        ),
    }


def analyse_multiple_timeframes(
    market_data: Mapping[str, Sequence[Candle]],
    minimum_agreement: float = 0.60,
) -> dict:
    """
    Analyse one symbol across multiple supplied timeframes.

    market_data example:
        {
            "M15": candles_m15,
            "H1": candles_h1,
            "H4": candles_h4,
            "D1": candles_d1,
        }
    """

    if not isinstance(market_data, Mapping):
        raise ValueError(
            "Market data must be a timeframe mapping"
        )

    if not market_data:
        raise ValueError(
            "At least one timeframe dataset is required"
        )

    if (
        isinstance(minimum_agreement, bool)
        or not isinstance(minimum_agreement, (int, float))
        or not 0.5 < minimum_agreement <= 1.0
    ):
        raise ValueError(
            "minimum_agreement must be greater than 0.5 "
            "and no greater than 1.0"
        )

    normalized_data = {}

    for raw_timeframe, candles in market_data.items():

        if not isinstance(raw_timeframe, str):
            raise ValueError(
                "Timeframe keys must be strings"
            )

        timeframe = raw_timeframe.strip().upper()

        if timeframe not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe: {raw_timeframe}"
            )

        if timeframe in normalized_data:
            raise ValueError(
                f"Duplicate timeframe: {timeframe}"
            )

        if not candles:
            raise ValueError(
                f"No candles supplied for {timeframe}"
            )

        candle_data = list(candles)

        validate_candles(candle_data)

        for candle in candle_data:
            if candle.timeframe.strip().upper() != timeframe:
                raise ValueError(
                    f"Candle timeframe does not match "
                    f"dataset key {timeframe}"
                )

        normalized_data[timeframe] = candle_data

    symbols = {
        candles[0].symbol.strip().upper()
        for candles in normalized_data.values()
    }

    if len(symbols) != 1:
        raise ValueError(
            "All timeframes must belong to the same symbol"
        )

    symbol = next(iter(symbols))

    reports = {}

    for timeframe in TIMEFRAME_ORDER:

        if timeframe not in normalized_data:
            continue

        reports[timeframe] = analyse_timeframe(
            normalized_data[timeframe]
        )

    trend_counts = {
        "BULLISH": 0,
        "BEARISH": 0,
        "NEUTRAL": 0,
        "INSUFFICIENT_DATA": 0,
    }

    for report in reports.values():
        trend_counts[report["trend"]] += 1

    timeframe_count = len(reports)

    dominant_count = max(
        trend_counts["BULLISH"],
        trend_counts["BEARISH"],
    )

    agreement = (
        dominant_count / timeframe_count
        if timeframe_count
        else 0.0
    )

    if (
        trend_counts["BULLISH"] == 0
        and trend_counts["BEARISH"] == 0
    ):
        overall_context = "INSUFFICIENT_DIRECTIONAL_DATA"

    elif agreement < minimum_agreement:
        overall_context = "MIXED"

    elif (
        trend_counts["BULLISH"]
        > trend_counts["BEARISH"]
    ):
        overall_context = "BULLISH_ALIGNMENT"

    elif (
        trend_counts["BEARISH"]
        > trend_counts["BULLISH"]
    ):
        overall_context = "BEARISH_ALIGNMENT"

    else:
        overall_context = "MIXED"

    return {
        "engine": "PLAYBOY EA MULTI-TIMEFRAME ENGINE",
        "symbol": symbol,
        "overall_context": overall_context,
        "directional_agreement": round(
            agreement,
            4,
        ),
        "minimum_agreement": float(
            minimum_agreement
        ),
        "timeframe_count": timeframe_count,
        "timeframes_analyzed": list(reports.keys()),
        "trend_counts": trend_counts,
        "timeframes": reports,
        "interpretation": (
            "Historical technical analysis only. "
            "Timeframe alignment is not a probability, "
            "forecast, or trade instruction."
        ),
    }
