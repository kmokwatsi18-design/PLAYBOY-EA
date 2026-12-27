"""
PLAYBOY EA - Candlestick Pattern Recognition Engine
Version: 1.0.0

Purpose:
    Detect and describe historical candlestick formations.

Design:
    - Uses only candles supplied to the function.
    - A pattern is timestamped at the close of its final candle.
    - No future candles are used to confirm a pattern.
    - No trade execution or trade recommendations.
    - Works with the project's validated Candle data model.

Detected formations:
    Single candle:
        DOJI
        LONG_LEGGED_DOJI
        SPINNING_TOP
        HAMMER_SHAPE
        INVERTED_HAMMER_SHAPE
        MARUBOZU

    Two candles:
        BULLISH_ENGULFING
        BEARISH_ENGULFING
        INSIDE_BAR
        OUTSIDE_BAR

    Three candles:
        MORNING_STAR
        EVENING_STAR

Important:
    Candlestick formations are descriptive historical patterns.
    Their presence does not establish predictive accuracy.
"""

from __future__ import annotations

import math

from collections import Counter
from typing import Any, Dict, List, Sequence

from backend.core.market_data import Candle, validate_candles


ENGINE_NAME = "PLAYBOY EA Candlestick Pattern Recognition"
ENGINE_VERSION = "1.0.0"


# ---------------------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------------------

def _validate_integer(
    value: int,
    name: str,
    minimum: int = 1,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")

    if value < minimum:
        raise ValueError(
            f"{name} must be at least {minimum}."
        )


def _validate_ratio(
    value: float,
    name: str,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> None:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric.")

    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric.") from None

    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")

    if not minimum <= number <= maximum:
        raise ValueError(
            f"{name} must be between {minimum} and {maximum}."
        )


def _validate_positive_number(
    value: float,
    name: str,
) -> None:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric.")

    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric.") from None

    if not math.isfinite(number) or number <= 0:
        raise ValueError(
            f"{name} must be a finite positive number."
        )


def _normalise_candles(
    candles: Sequence[Candle],
) -> List[Candle]:
    if isinstance(candles, (str, bytes)):
        raise ValueError("Candles must be a sequence of Candle objects.")

    if not isinstance(candles, Sequence):
        raise ValueError("Candles must be a sequence.")

    data = list(candles)

    if not data:
        raise ValueError("At least one candle is required.")

    # Apply the project's central market-data validation.
    validate_candles(data)

    return data


# ---------------------------------------------------------------------
# CANDLE GEOMETRY
# ---------------------------------------------------------------------

def _candle_metrics(candle: Candle) -> Dict[str, float]:
    """
    Calculate the geometry of one candle.

    All measurements are descriptive.
    """

    open_price = float(candle.open)
    high_price = float(candle.high)
    low_price = float(candle.low)
    close_price = float(candle.close)

    candle_range = high_price - low_price
    body = abs(close_price - open_price)

    upper_wick = (
        high_price - max(open_price, close_price)
    )

    lower_wick = (
        min(open_price, close_price) - low_price
    )

    if candle_range <= 0:
        raise ValueError(
            "Candle range must be greater than zero."
        )

    body_ratio = body / candle_range

    upper_wick_ratio = upper_wick / candle_range
    lower_wick_ratio = lower_wick / candle_range

    total_wick = upper_wick + lower_wick
    wick_ratio = total_wick / candle_range

    if close_price > open_price:
        direction = "BULLISH"
    elif close_price < open_price:
        direction = "BEARISH"
    else:
        direction = "NEUTRAL"

    return {
        "open": open_price,
        "high": high_price,
        "low": low_price,
        "close": close_price,
        "range": candle_range,
        "body": body,
        "body_ratio": body_ratio,
        "upper_wick": upper_wick,
        "lower_wick": lower_wick,
        "upper_wick_ratio": upper_wick_ratio,
        "lower_wick_ratio": lower_wick_ratio,
        "wick_ratio": wick_ratio,
        "body_top": max(open_price, close_price),
        "body_bottom": min(open_price, close_price),
        "direction": direction,
    }


def _timestamp_string(candle: Candle) -> str:
    timestamp = candle.timestamp

    if hasattr(timestamp, "isoformat"):
        return timestamp.isoformat()

    return str(timestamp)


# ---------------------------------------------------------------------
# EVENT SERIALISATION
# ---------------------------------------------------------------------

def _make_event(
    candles: Sequence[Candle],
    pattern: str,
    category: str,
    direction: str,
    start_index: int,
    end_index: int,
    description: str,
    metrics: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Create a consistently structured pattern event.

    The final candle's timestamp is the detection timestamp.
    """

    confirmation_candle = candles[end_index]

    return {
        "pattern": pattern,
        "category": category,
        "direction": direction,
        "start_index": start_index,
        "end_index": end_index,
        "confirmation_timestamp": _timestamp_string(
            confirmation_candle
        ),
        "description": description,
        "metrics": metrics or {},
    }


# ---------------------------------------------------------------------
# SINGLE-CANDLE PATTERNS
# ---------------------------------------------------------------------

def _detect_single_candle_patterns(
    candle: Candle,
    index: int,
    candles: Sequence[Candle],
    doji_max_body_ratio: float,
    small_body_max_ratio: float,
    long_wick_to_body: float,
) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []

    m = _candle_metrics(candle)

    body_ratio = m["body_ratio"]
    upper_ratio = m["upper_wick_ratio"]
    lower_ratio = m["lower_wick_ratio"]

    candle_range = m["range"]
    body = m["body"]

    direction = "NEUTRAL_CONTEXT_REQUIRED"

    # DOJI
    if body_ratio <= doji_max_body_ratio:

        is_long_legged = (
            upper_ratio >= 0.30
            and lower_ratio >= 0.30
            and abs(upper_ratio - lower_ratio) <= 0.20
        )

        pattern = (
            "LONG_LEGGED_DOJI"
            if is_long_legged
            else "DOJI"
        )

        description = (
            "Small real body with substantial upper and lower wicks."
            if is_long_legged
            else "Very small real body relative to the candle range."
        )

        events.append(
            _make_event(
                candles=candles,
                pattern=pattern,
                category="SINGLE_CANDLE",
                direction=direction,
                start_index=index,
                end_index=index,
                description=description,
                metrics={
                    "body_ratio": round(body_ratio, 6),
                    "upper_wick_ratio": round(upper_ratio, 6),
                    "lower_wick_ratio": round(lower_ratio, 6),
                },
            )
        )

        return events

    # SPINNING TOP
    if (
        body_ratio <= small_body_max_ratio
        and upper_ratio >= 0.20
        and lower_ratio >= 0.20
    ):
        events.append(
            _make_event(
                candles=candles,
                pattern="SPINNING_TOP",
                category="SINGLE_CANDLE",
                direction=direction,
                start_index=index,
                end_index=index,
                description=(
                    "Small real body with noticeable wicks on both sides."
                ),
                metrics={
                    "body_ratio": round(body_ratio, 6),
                    "upper_wick_ratio": round(upper_ratio, 6),
                    "lower_wick_ratio": round(lower_ratio, 6),
                },
            )
        )

    # HAMMER SHAPE
    # This is a candle-shape classification only.
    # Market context is required before interpreting it.
    hammer_shape = (
        body_ratio <= small_body_max_ratio
        and body > 0
        and m["lower_wick"] >= long_wick_to_body * body
        and lower_ratio >= 0.45
        and upper_ratio <= 0.15
        and m["body_bottom"] >= (
            m["low"] + (0.55 * candle_range)
        )
    )

    if hammer_shape:
        events.append(
            _make_event(
                candles=candles,
                pattern="HAMMER_SHAPE",
                category="SINGLE_CANDLE",
                direction=direction,
                start_index=index,
                end_index=index,
                description=(
                    "Long lower wick and relatively small real body "
                    "positioned near the upper part of the candle."
                ),
                metrics={
                    "body_ratio": round(body_ratio, 6),
                    "lower_wick_ratio": round(lower_ratio, 6),
                    "upper_wick_ratio": round(upper_ratio, 6),
                },
            )
        )

    # INVERTED HAMMER SHAPE
    inverted_hammer_shape = (
        body_ratio <= small_body_max_ratio
        and body > 0
        and m["upper_wick"] >= long_wick_to_body * body
        and upper_ratio >= 0.45
        and lower_ratio <= 0.15
        and m["body_top"] <= (
            m["low"] + (0.45 * candle_range)
        )
    )

    if inverted_hammer_shape:
        events.append(
            _make_event(
                candles=candles,
                pattern="INVERTED_HAMMER_SHAPE",
                category="SINGLE_CANDLE",
                direction=direction,
                start_index=index,
                end_index=index,
                description=(
                    "Long upper wick and relatively small real body "
                    "positioned near the lower part of the candle."
                ),
                metrics={
                    "body_ratio": round(body_ratio, 6),
                    "upper_wick_ratio": round(upper_ratio, 6),
                    "lower_wick_ratio": round(lower_ratio, 6),
                },
            )
        )

    # MARUBOZU
    if (
        body_ratio >= 0.90
        and m["wick_ratio"] <= 0.10
    ):
        events.append(
            _make_event(
                candles=candles,
                pattern="MARUBOZU",
                category="SINGLE_CANDLE",
                direction=(
                    "BULLISH_FORMATION"
                    if m["direction"] == "BULLISH"
                    else "BEARISH_FORMATION"
                ),
                start_index=index,
                end_index=index,
                description=(
                    "Large real body with very small combined upper "
                    "and lower wicks."
                ),
                metrics={
                    "body_ratio": round(body_ratio, 6),
                    "total_wick_ratio": round(m["wick_ratio"], 6),
                    "candle_direction": m["direction"],
                },
            )
        )

    return events


# ---------------------------------------------------------------------
# TWO-CANDLE PATTERNS
# ---------------------------------------------------------------------

def _detect_two_candle_patterns(
    previous: Candle,
    current: Candle,
    previous_index: int,
    candles: Sequence[Candle],
) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []

    p = _candle_metrics(previous)
    c = _candle_metrics(current)

    previous_bullish = p["direction"] == "BULLISH"
    previous_bearish = p["direction"] == "BEARISH"

    current_bullish = c["direction"] == "BULLISH"
    current_bearish = c["direction"] == "BEARISH"

    # BULLISH ENGULFING
    bullish_engulfing = (
        previous_bearish
        and current_bullish
        and c["body_bottom"] <= p["body_bottom"]
        and c["body_top"] >= p["body_top"]
    )

    if bullish_engulfing:
        events.append(
            _make_event(
                candles=candles,
                pattern="BULLISH_ENGULFING",
                category="TWO_CANDLE",
                direction="BULLISH_FORMATION",
                start_index=previous_index,
                end_index=previous_index + 1,
                description=(
                    "The current bullish real body fully contains "
                    "the previous bearish real body."
                ),
                metrics={
                    "previous_body": round(p["body"], 8),
                    "current_body": round(c["body"], 8),
                    "body_expansion": round(
                        c["body"] / p["body"], 6
                    ) if p["body"] > 0 else None,
                },
            )
        )

    # BEARISH ENGULFING
    bearish_engulfing = (
        previous_bullish
        and current_bearish
        and c["body_bottom"] <= p["body_bottom"]
        and c["body_top"] >= p["body_top"]
    )

    if bearish_engulfing:
        events.append(
            _make_event(
                candles=candles,
                pattern="BEARISH_ENGULFING",
                category="TWO_CANDLE",
                direction="BEARISH_FORMATION",
                start_index=previous_index,
                end_index=previous_index + 1,
                description=(
                    "The current bearish real body fully contains "
                    "the previous bullish real body."
                ),
                metrics={
                    "previous_body": round(p["body"], 8),
                    "current_body": round(c["body"], 8),
                    "body_expansion": round(
                        c["body"] / p["body"], 6
                    ) if p["body"] > 0 else None,
                },
            )
        )

    # INSIDE BAR
    inside_bar = (
        c["high"] < p["high"]
        and c["low"] > p["low"]
    )

    if inside_bar:
        events.append(
            _make_event(
                candles=candles,
                pattern="INSIDE_BAR",
                category="TWO_CANDLE",
                direction="NEUTRAL_FORMATION",
                start_index=previous_index,
                end_index=previous_index + 1,
                description=(
                    "The current candle's full range is contained "
                    "inside the previous candle's range."
                ),
                metrics={
                    "previous_range": round(p["range"], 8),
                    "current_range": round(c["range"], 8),
                    "range_ratio": round(
                        c["range"] / p["range"], 6
                    ),
                },
            )
        )

    # OUTSIDE BAR
    outside_bar = (
        c["high"] > p["high"]
        and c["low"] < p["low"]
    )

    if outside_bar:
        events.append(
            _make_event(
                candles=candles,
                pattern="OUTSIDE_BAR",
                category="TWO_CANDLE",
                direction="NEUTRAL_FORMATION",
                start_index=previous_index,
                end_index=previous_index + 1,
                description=(
                    "The current candle's range extends beyond "
                    "both extremes of the previous candle."
                ),
                metrics={
                    "previous_range": round(p["range"], 8),
                    "current_range": round(c["range"], 8),
                    "range_expansion": round(
                        c["range"] / p["range"], 6
                    ),
                    "candle_direction": c["direction"],
                },
            )
        )

    return events


# ---------------------------------------------------------------------
# THREE-CANDLE PATTERNS
# ---------------------------------------------------------------------

def _detect_three_candle_patterns(
    first: Candle,
    middle: Candle,
    final: Candle,
    first_index: int,
    candles: Sequence[Candle],
    small_body_max_ratio: float,
    long_body_min_ratio: float,
) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []

    a = _candle_metrics(first)
    b = _candle_metrics(middle)
    c = _candle_metrics(final)

    first_is_long = (
        a["body_ratio"] >= long_body_min_ratio
    )

    final_is_long = (
        c["body_ratio"] >= long_body_min_ratio
    )

    middle_is_small = (
        b["body_ratio"] <= small_body_max_ratio
    )

    # MORNING STAR
    # No gap requirement is imposed, because price gaps are not
    # consistently present in every market or timeframe.
    morning_star = (
        first_is_long
        and a["direction"] == "BEARISH"
        and middle_is_small
        and final_is_long
        and c["direction"] == "BULLISH"
        and c["close"] > (
            (a["open"] + a["close"]) / 2
        )
    )

    if morning_star:
        events.append(
            _make_event(
                candles=candles,
                pattern="MORNING_STAR",
                category="THREE_CANDLE",
                direction="BULLISH_FORMATION",
                start_index=first_index,
                end_index=first_index + 2,
                description=(
                    "A large bearish candle, a small-bodied middle "
                    "candle, and a bullish candle closing above "
                    "the first candle's real-body midpoint."
                ),
                metrics={
                    "first_body_ratio": round(a["body_ratio"], 6),
                    "middle_body_ratio": round(b["body_ratio"], 6),
                    "final_body_ratio": round(c["body_ratio"], 6),
                    "first_body_midpoint": round(
                        (a["open"] + a["close"]) / 2,
                        8,
                    ),
                    "final_close": c["close"],
                },
            )
        )

    # EVENING STAR
    evening_star = (
        first_is_long
        and a["direction"] == "BULLISH"
        and middle_is_small
        and final_is_long
        and c["direction"] == "BEARISH"
        and c["close"] < (
            (a["open"] + a["close"]) / 2
        )
    )

    if evening_star:
        events.append(
            _make_event(
                candles=candles,
                pattern="EVENING_STAR",
                category="THREE_CANDLE",
                direction="BEARISH_FORMATION",
                start_index=first_index,
                end_index=first_index + 2,
                description=(
                    "A large bullish candle, a small-bodied middle "
                    "candle, and a bearish candle closing below "
                    "the first candle's real-body midpoint."
                ),
                metrics={
                    "first_body_ratio": round(a["body_ratio"], 6),
                    "middle_body_ratio": round(b["body_ratio"], 6),
                    "final_body_ratio": round(c["body_ratio"], 6),
                    "first_body_midpoint": round(
                        (a["open"] + a["close"]) / 2,
                        8,
                    ),
                    "final_close": c["close"],
                },
            )
        )

    return events


# ---------------------------------------------------------------------
# MAIN ENGINE
# ---------------------------------------------------------------------

def analyse_candlestick_patterns(
    candles: Sequence[Candle],
    doji_max_body_ratio: float = 0.10,
    small_body_max_ratio: float = 0.30,
    long_body_min_ratio: float = 0.55,
    long_wick_to_body: float = 2.0,
    event_limit: int = 250,
) -> Dict[str, Any]:
    """
    Analyse a chronological candle series for historical formations.

    Parameters:
        candles:
            Validated Candle objects for one instrument and timeframe.

        doji_max_body_ratio:
            Maximum real-body/range ratio for a doji.

        small_body_max_ratio:
            Maximum real-body/range ratio for small-bodied formations.

        long_body_min_ratio:
            Minimum real-body/range ratio for long-bodied star candles.

        long_wick_to_body:
            Minimum wick-to-body ratio for hammer-shaped candles.

        event_limit:
            Maximum number of events returned. Summary counts are
            calculated before this output limit is applied.

    Returns:
        A structured dictionary containing pattern events,
        counts, data-window information, and limitations.
    """

    _validate_ratio(
        doji_max_body_ratio,
        "doji_max_body_ratio",
        0.0,
        0.25,
    )

    _validate_ratio(
        small_body_max_ratio,
        "small_body_max_ratio",
        0.05,
        0.50,
    )

    _validate_ratio(
        long_body_min_ratio,
        "long_body_min_ratio",
        0.30,
        0.95,
    )

    if doji_max_body_ratio > small_body_max_ratio:
        raise ValueError(
            "doji_max_body_ratio cannot exceed small_body_max_ratio."
        )

    _validate_positive_number(
        long_wick_to_body,
        "long_wick_to_body",
    )

    _validate_integer(
        event_limit,
        "event_limit",
    )

    data = _normalise_candles(candles)

    all_events: List[Dict[str, Any]] = []

    # Single-candle formations
    for index, candle in enumerate(data):
        all_events.extend(
            _detect_single_candle_patterns(
                candle=candle,
                index=index,
                candles=data,
                doji_max_body_ratio=doji_max_body_ratio,
                small_body_max_ratio=small_body_max_ratio,
                long_wick_to_body=long_wick_to_body,
            )
        )

    # Two-candle formations
    for index in range(1, len(data)):
        all_events.extend(
            _detect_two_candle_patterns(
                previous=data[index - 1],
                current=data[index],
                previous_index=index - 1,
                candles=data,
            )
        )

    # Three-candle formations
    for index in range(2, len(data)):
        all_events.extend(
            _detect_three_candle_patterns(
                first=data[index - 2],
                middle=data[index - 1],
                final=data[index],
                first_index=index - 2,
                candles=data,
                small_body_max_ratio=small_body_max_ratio,
                long_body_min_ratio=long_body_min_ratio,
            )
        )

    # Maintain chronological event order.
    all_events.sort(
        key=lambda event: (
            event["end_index"],
            event["start_index"],
            event["pattern"],
        )
    )

    # Calculate counts before truncating the event list.
    counts = Counter(
        event["pattern"] for event in all_events
    )

    category_counts = Counter(
        event["category"] for event in all_events
    )

    total_detected = len(all_events)

    returned_events = all_events[-event_limit:]

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "status": "READY",
        "instrument": data[0].symbol,
        "timeframe": data[0].timeframe,
        "data_window": {
            "candles_analyzed": len(data),
            "first_timestamp": _timestamp_string(data[0]),
            "last_timestamp": _timestamp_string(data[-1]),
        },
        "summary": {
            "total_patterns_detected": total_detected,
            "events_returned": len(returned_events),
            "events_omitted": (
                total_detected - len(returned_events)
            ),
            "pattern_counts": dict(sorted(counts.items())),
            "category_counts": dict(
                sorted(category_counts.items())
            ),
        },
        "events": returned_events,
        "configuration": {
            "doji_max_body_ratio": doji_max_body_ratio,
            "small_body_max_ratio": small_body_max_ratio,
            "long_body_min_ratio": long_body_min_ratio,
            "long_wick_to_body": long_wick_to_body,
            "event_limit": event_limit,
        },
        "limitations": [
            "Patterns describe candle geometry, not guaranteed outcomes.",
            "Hammer-shaped candles require wider market context.",
            "Star patterns do not require price gaps.",
            "No future candles are used to detect a pattern.",
            "The final candle must be complete before its formation is assessed.",
            "Historical detection does not establish predictive accuracy.",
            "This engine does not generate trade instructions or execute trades.",
        ],
    }


# American spelling compatibility
def analyze_candlestick_patterns(
    candles: Sequence[Candle],
    **kwargs: Any,
) -> Dict[str, Any]:
    return analyse_candlestick_patterns(
        candles,
        **kwargs,
    )