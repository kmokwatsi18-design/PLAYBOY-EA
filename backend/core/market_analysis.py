
"""
PLAYBOY EA - Unified Market Intelligence Engine
Version: 2.0.0

Integrates:
- Historical market data validation
- Technical indicators
- Market trend and momentum
- Confirmed market structure
- Historical liquidity levels
- Historical liquidity sweeps
- Multi-timeframe analysis
- Data readiness and analysis diagnostics

This engine produces historical market intelligence.
It does not execute trades or guarantee future outcomes.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from math import isfinite
from numbers import Real
from typing import Optional

from .market_data import (
    Candle,
    SUPPORTED_TIMEFRAMES,
    validate_candles,
)
from .indicators import calculate_indicators
from .market_structure import find_structure_breaks
from .liquidity import analyse_liquidity
from .multi_timeframe import analyse_multiple_timeframes


ENGINE_NAME = "PLAYBOY EA MARKET INTELLIGENCE ENGINE"
ENGINE_VERSION = "2.0.0"

MINIMUM_HISTORY_CANDLES = 50

TIMEFRAME_ORDER = (
    "M1", "M5", "M15", "M30",
    "H1", "H4", "D1", "W1", "MN",
)


# ---------------------------------------------------------
# INPUT VALIDATION
# ---------------------------------------------------------

def _validate_integer_setting(
    name: str,
    value: int,
    minimum: int,
) -> int:
    """Validate integer configuration values."""

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
    ):
        raise ValueError(
            f"{name} must be an integer of at least {minimum}"
        )

    return value


def _validate_nonnegative_number(
    name: str,
    value: Real,
) -> float:
    """Validate finite, non-negative numerical settings."""

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(float(value))
        or float(value) < 0
    ):
        raise ValueError(
            f"{name} must be a finite, non-negative number"
        )

    return float(value)


def _validated_candle_series(
    candles,
    name: str,
) -> list[Candle]:
    """Validate one chronological candle series."""

    if (
        isinstance(candles, (str, bytes))
        or not isinstance(candles, Sequence)
    ):
        raise ValueError(
            f"{name} must be a sequence of Candle objects"
        )

    result = list(candles)

    if not result:
        raise ValueError(f"{name} cannot be empty")

    if not all(isinstance(item, Candle) for item in result):
        raise ValueError(
            f"{name} must contain only Candle objects"
        )

    validate_candles(result)

    return result


def _timestamp_key(value: str) -> datetime:
    """Normalize timestamps for comparing candle datasets."""

    raw = value.strip()

    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"

    parsed = datetime.fromisoformat(raw)

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            "Candle timestamps must include a timezone"
        )

    return parsed.astimezone(timezone.utc)


def _candle_signature(candles: Sequence[Candle]) -> tuple:
    """Build a normalized signature for a candle dataset."""

    return tuple(
        (
            candle.symbol.strip().upper(),
            candle.timeframe.strip().upper(),
            _timestamp_key(candle.timestamp),
            float(candle.open),
            float(candle.high),
            float(candle.low),
            float(candle.close),
            float(candle.volume),
        )
        for candle in candles
    )


def _normalise_timeframe_data(
    timeframe_data: Optional[
        Mapping[str, Sequence[Candle]]
    ],
    primary_candles: Sequence[Candle],
) -> Optional[dict]:
    """
    Validate optional timeframe datasets.

    The primary candle series is automatically included.
    If the caller also supplies it, the data must match.
    """

    if timeframe_data is None:
        return None

    if not isinstance(timeframe_data, Mapping):
        raise ValueError(
            "Timeframe data must be a mapping"
        )

    primary_symbol = (
        primary_candles[-1].symbol.strip().upper()
    )

    primary_timeframe = (
        primary_candles[-1].timeframe.strip().upper()
    )

    normalized = {}

    for raw_timeframe, raw_candles in timeframe_data.items():

        if not isinstance(raw_timeframe, str):
            raise ValueError(
                "Timeframe mapping keys must be strings"
            )

        timeframe = raw_timeframe.strip().upper()

        if timeframe not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe: {raw_timeframe}"
            )

        if timeframe in normalized:
            raise ValueError(
                f"Duplicate timeframe after normalization: {timeframe}"
            )

        series = _validated_candle_series(
            raw_candles,
            f"{timeframe} candle series",
        )

        for candle in series:

            if candle.timeframe.strip().upper() != timeframe:
                raise ValueError(
                    f"Candle timeframe does not match {timeframe}"
                )

            if candle.symbol.strip().upper() != primary_symbol:
                raise ValueError(
                    "All timeframe datasets must use the same symbol"
                )

        normalized[timeframe] = series

    # The primary timeframe is always included.
    if primary_timeframe in normalized:

        supplied_signature = _candle_signature(
            normalized[primary_timeframe]
        )

        primary_signature = _candle_signature(
            primary_candles
        )

        if supplied_signature != primary_signature:
            raise ValueError(
                "The primary timeframe dataset conflicts "
                "with the main candle series"
            )

    else:
        normalized[primary_timeframe] = list(primary_candles)

    # Return datasets in a predictable timeframe order.
    return {
        timeframe: normalized[timeframe]
        for timeframe in TIMEFRAME_ORDER
        if timeframe in normalized
    }


# ---------------------------------------------------------
# INDICATOR HELPERS
# ---------------------------------------------------------

def _latest(values) -> Optional[float]:
    """Return the latest available finite indicator value."""

    for value in reversed(values):

        if value is None:
            continue

        result = float(value)

        if isfinite(result):
            return result

    return None


def _classify_trend(
    latest_close: float,
    ema20: Optional[float],
    ema50: Optional[float],
) -> str:
    """Classify price and moving-average alignment."""

    if ema20 is None or ema50 is None:
        return "INSUFFICIENT_DATA"

    if latest_close > ema20 > ema50:
        return "BULLISH"

    if latest_close < ema20 < ema50:
        return "BEARISH"

    return "NEUTRAL"


def _momentum_state(
    rsi_value: Optional[float],
    macd_histogram: Optional[float],
) -> str:
    """Combine RSI and MACD momentum conditions."""

    if rsi_value is None or macd_histogram is None:
        return "INSUFFICIENT_DATA"

    if rsi_value > 50 and macd_histogram > 0:
        return "BULLISH_MOMENTUM"

    if rsi_value < 50 and macd_histogram < 0:
        return "BEARISH_MOMENTUM"

    return "MIXED_MOMENTUM"


def _price_position(
    price: float,
    ema20: Optional[float],
    ema50: Optional[float],
) -> str:
    """Describe current price relative to its moving averages."""

    if ema20 is None or ema50 is None:
        return "INSUFFICIENT_DATA"

    if price > ema20 and price > ema50:
        return "ABOVE_BOTH_EMAS"

    if price < ema20 and price < ema50:
        return "BELOW_BOTH_EMAS"

    return "BETWEEN_OR_CROSSING_EMAS"


# ---------------------------------------------------------
# SERIALIZATION HELPERS
# ---------------------------------------------------------

def _structure_to_dict(event) -> dict:
    return {
        "direction": event.direction,
        "level": float(event.level),
        "pivot_index": int(event.pivot_index),
        "break_index": int(event.break_index),
    }


def _level_to_dict(level) -> dict:
    return {
        "kind": level.kind,
        "price": float(level.price),
        "touches": int(level.touches),
        "touch_indices": [
            int(index)
            for index in level.touch_indices
        ],
        "confirmed_at": int(level.confirmed_at),
    }


def _sweep_to_dict(sweep) -> dict:
    return {
        "kind": sweep.kind,
        "historical_bias": sweep.bias,
        "level": float(sweep.level),
        "candle_index": int(sweep.candle_index),
        "penetration": float(sweep.penetration),
        "touch_count": int(sweep.touch_count),
    }


def _recent_items(items, limit: int) -> list:
    """Return the most recent items without changing the source."""

    return list(items[-limit:])


# ---------------------------------------------------------
# DATA READINESS
# ---------------------------------------------------------

def _build_data_quality(
    candle_count: int,
    ema20: Optional[float],
    ema50: Optional[float],
    rsi14: Optional[float],
    atr14: Optional[float],
    macd_histogram: Optional[float],
    timeframe_data_available: bool,
    liquidity_level_count: int,
    historical_sweep_count: int,
) -> dict:
    """Build transparent data-readiness diagnostics."""

    warnings = []
    limitations = []

    if candle_count < MINIMUM_HISTORY_CANDLES:
        warnings.append(
            "Fewer than 50 candles are available. "
            "EMA50-based trend classification is incomplete."
        )

    if ema20 is None:
        warnings.append("EMA20 is not available.")

    if ema50 is None:
        warnings.append("EMA50 is not available.")

    if rsi14 is None:
        warnings.append("RSI14 is not available.")

    if atr14 is None:
        warnings.append("ATR14 is not available.")

    if macd_histogram is None:
        warnings.append("MACD histogram is not available.")

    if not timeframe_data_available:
        limitations.append(
            "Only the primary timeframe was supplied. "
            "Cross-timeframe context was not calculated."
        )

    if liquidity_level_count == 0:
        warnings.append(
            "No qualifying equal-high or equal-low "
            "liquidity clusters were detected."
        )

    if historical_sweep_count == 0:
        warnings.append(
            "No qualifying historical liquidity sweeps were detected."
        )

    limitations.extend([
        (
            "The engine cannot independently determine whether "
            "the final supplied candle is closed."
        ),
        (
            "Swing-based events depend on right-bar confirmation. "
            "Unconfirmed pivots are excluded."
        ),
        (
            "Liquidity detection depends on the configured "
            "instrument-specific price tolerance."
        ),
    ])

    indicators_ready = all(
        value is not None
        for value in (
            ema20,
            ema50,
            rsi14,
            atr14,
            macd_histogram,
        )
    )

    return {
        "validation_status": "PASSED",
        "indicator_status": (
            "READY"
            if indicators_ready
            else "LIMITED"
        ),
        "history_status": (
            "READY"
            if candle_count >= MINIMUM_HISTORY_CANDLES
            else "LIMITED"
        ),
        "candle_count": int(candle_count),
        "minimum_history_for_ema50": MINIMUM_HISTORY_CANDLES,
        "multi_timeframe_data_available": (
            timeframe_data_available
        ),
        "warnings": warnings,
        "limitations": limitations,
    }


# ---------------------------------------------------------
# MAIN MARKET INTELLIGENCE ENGINE
# ---------------------------------------------------------

def analyse_market(
    candles: Sequence[Candle],
    liquidity_tolerance: float,
    timeframe_data: Optional[
        Mapping[str, Sequence[Candle]]
    ] = None,
    left: int = 2,
    right: int = 2,
    minimum_touches: int = 2,
    minimum_penetration: float = 0.0,
    event_limit: int = 100,
) -> dict:
    """
    Run integrated historical market analysis.

    Args:
        candles:
            Chronological candles for one instrument and timeframe.

        liquidity_tolerance:
            Absolute price-distance tolerance for grouping
            potential equal-high and equal-low liquidity levels.
            Configure this for the instrument being analysed.

        timeframe_data:
            Optional mapping of timeframe names to candle series.
            The primary timeframe is automatically included.

        left:
            Number of candles required to the left of a pivot.

        right:
            Number of candles required to confirm a pivot.

        minimum_touches:
            Minimum swing points needed to form a liquidity level.

        minimum_penetration:
            Minimum wick distance beyond a liquidity level.

        event_limit:
            Maximum number of recent events returned per event list.
            Total event counts are still calculated across all data.

    Returns:
        A JSON-compatible dictionary containing technical,
        structural, liquidity and multi-timeframe analysis.
    """

    # 1. Validate configuration.
    tolerance = _validate_nonnegative_number(
        "liquidity_tolerance",
        liquidity_tolerance,
    )

    penetration = _validate_nonnegative_number(
        "minimum_penetration",
        minimum_penetration,
    )

    left = _validate_integer_setting(
        "left",
        left,
        1,
    )

    right = _validate_integer_setting(
        "right",
        right,
        1,
    )

    minimum_touches = _validate_integer_setting(
        "minimum_touches",
        minimum_touches,
        2,
    )

    event_limit = _validate_integer_setting(
        "event_limit",
        event_limit,
        1,
    )

    # 2. Validate primary historical data.
    candle_data = _validated_candle_series(
        candles,
        "Primary candle series",
    )

    latest = candle_data[-1]

    symbol = latest.symbol.strip().upper()
    timeframe = latest.timeframe.strip().upper()
    latest_close = float(latest.close)

    # 3. Calculate technical indicators once.
    indicators = calculate_indicators(candle_data)

    sma20 = _latest(indicators["sma_20"])
    sma50 = _latest(indicators["sma_50"])

    ema20 = _latest(indicators["ema_20"])
    ema50 = _latest(indicators["ema_50"])

    rsi14 = _latest(indicators["rsi_14"])
    atr14 = _latest(indicators["atr_14"])

    macd_line = _latest(indicators["macd"])
    macd_signal = _latest(indicators["macd_signal"])
    macd_histogram = _latest(
        indicators["macd_histogram"]
    )

    bollinger_upper = _latest(
        indicators["bollinger_upper"]
    )

    bollinger_middle = _latest(
        indicators["bollinger_middle"]
    )

    bollinger_lower = _latest(
        indicators["bollinger_lower"]
    )

    # 4. Trend and momentum classification.
    trend = _classify_trend(
        latest_close,
        ema20,
        ema50,
    )

    momentum = _momentum_state(
        rsi14,
        macd_histogram,
    )

    price_position = _price_position(
        latest_close,
        ema20,
        ema50,
    )

    # 5. Volatility measurement.
    atr_percentage = (
        (atr14 / latest_close) * 100
        if atr14 is not None
        else None
    )

    # 6. Historical market structure.
    structure_breaks = find_structure_breaks(
        candle_data,
        left=left,
        right=right,
    )

    latest_break = (
        structure_breaks[-1]
        if structure_breaks
        else None
    )

    bullish_break_count = sum(
        1
        for event in structure_breaks
        if event.direction == "BULLISH"
    )

    bearish_break_count = sum(
        1
        for event in structure_breaks
        if event.direction == "BEARISH"
    )

    latest_break_age = (
        len(candle_data) - 1 - latest_break.break_index
        if latest_break is not None
        else None
    )

    # 7. Historical liquidity analysis.
    liquidity = analyse_liquidity(
        candle_data,
        tolerance=tolerance,
        left=left,
        right=right,
        minimum_touches=minimum_touches,
        minimum_penetration=penetration,
    )

    all_levels = liquidity["levels"]
    all_sweeps = liquidity["sweeps"]

    all_buy_side_levels = liquidity["buy_side_levels"]
    all_sell_side_levels = liquidity["sell_side_levels"]

    latest_sweep = (
        all_sweeps[-1]
        if all_sweeps
        else None
    )

    # 8. Optional multi-timeframe analysis.
    normalized_timeframes = _normalise_timeframe_data(
        timeframe_data,
        candle_data,
    )

    multi_timeframe_report = None

    if normalized_timeframes is not None:
        multi_timeframe_report = analyse_multiple_timeframes(
            normalized_timeframes
        )

        if multi_timeframe_report["symbol"] != symbol:
            raise ValueError(
                "Multi-timeframe symbol does not match "
                "the primary instrument"
            )

    # 9. Generate transparent market context.
    market_context = {
        "trend": trend,
        "momentum": momentum,
        "price_position": price_position,
        "latest_structure_direction": (
            latest_break.direction
            if latest_break is not None
            else "NO_CONFIRMED_BREAK"
        ),
        "latest_historical_sweep_bias": (
            latest_sweep.bias
            if latest_sweep is not None
            else None
        ),
        "multi_timeframe_context": (
            multi_timeframe_report["overall_context"]
            if multi_timeframe_report is not None
            else "NOT_AVAILABLE"
        ),
    }

    # 10. Data quality and warnings.
    data_quality = _build_data_quality(
        candle_count=len(candle_data),
        ema20=ema20,
        ema50=ema50,
        rsi14=rsi14,
        atr14=atr14,
        macd_histogram=macd_histogram,
        timeframe_data_available=(
            normalized_timeframes is not None
        ),
        liquidity_level_count=len(all_levels),
        historical_sweep_count=len(all_sweeps),
    )

    # 11. Return a JSON-compatible analysis report.
    return {
        "engine": ENGINE_NAME,
        "engine_version": ENGINE_VERSION,
        "analysis_type": "HISTORICAL_TECHNICAL_ANALYSIS",

        "instrument": {
            "symbol": symbol,
            "timeframe": timeframe,
            "candle_count": len(candle_data),
            "first_timestamp": candle_data[0].timestamp,
            "latest_timestamp": latest.timestamp,
            "latest_close": latest_close,
        },

        "market_context": market_context,

        "trend_analysis": {
            "classification": trend,
            "price_position": price_position,
            "sma_20": sma20,
            "sma_50": sma50,
            "ema_20": ema20,
            "ema_50": ema50,
        },

        "momentum_analysis": {
            "classification": momentum,
            "rsi_14": rsi14,
            "macd_line": macd_line,
            "macd_signal": macd_signal,
            "macd_histogram": macd_histogram,
        },

        "volatility_analysis": {
            "atr_14": atr14,
            "atr_percentage": atr_percentage,
            "measurement": (
                "ATR divided by latest close, expressed as a percentage"
            ),
        },

        "bollinger_analysis": {
            "upper": bollinger_upper,
            "middle": bollinger_middle,
            "lower": bollinger_lower,
        },

        "market_structure": {
            "latest_break": (
                _structure_to_dict(latest_break)
                if latest_break is not None
                else None
            ),
            "bars_since_latest_break": latest_break_age,
            "total_historical_breaks": len(structure_breaks),
            "bullish_breaks": bullish_break_count,
            "bearish_breaks": bearish_break_count,
            "recent_breaks": [
                _structure_to_dict(event)
                for event in _recent_items(
                    structure_breaks,
                    event_limit,
                )
            ],
            "events_truncated": (
                len(structure_breaks) > event_limit
            ),
        },

        "liquidity_analysis": {
            "total_levels": len(all_levels),
            "total_historical_sweeps": len(all_sweeps),

            "buy_side_levels": [
                _level_to_dict(level)
                for level in _recent_items(
                    all_buy_side_levels,
                    event_limit,
                )
            ],

            "sell_side_levels": [
                _level_to_dict(level)
                for level in _recent_items(
                    all_sell_side_levels,
                    event_limit,
                )
            ],

            "historical_sweeps": [
                _sweep_to_dict(sweep)
                for sweep in _recent_items(
                    all_sweeps,
                    event_limit,
                )
            ],

            "latest_historical_sweep": (
                _sweep_to_dict(latest_sweep)
                if latest_sweep is not None
                else None
            ),

            "events_truncated": {
                "buy_side_levels": (
                    len(all_buy_side_levels) > event_limit
                ),
                "sell_side_levels": (
                    len(all_sell_side_levels) > event_limit
                ),
                "historical_sweeps": (
                    len(all_sweeps) > event_limit
                ),
            },
        },

        "multi_timeframe_analysis": multi_timeframe_report,

        "configuration": {
            "swing_left_bars": left,
            "swing_right_bars": right,
            "liquidity_tolerance": tolerance,
            "minimum_liquidity_touches": minimum_touches,
            "minimum_sweep_penetration": penetration,
            "event_limit": event_limit,
        },

        "data_quality": data_quality,

        "interpretation": (
            "This report describes the supplied historical candle data. "
            "Trend, momentum, structure and liquidity measurements "
            "are analytical observations, not calibrated probabilities, "
            "forecasts or trade instructions. Historical results do not "
            "establish future performance."
        ),
    }
