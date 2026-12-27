"""
PLAYBOY EA - Momentum Divergence Engine
Version: 1.0.0

Purpose:
    Detect historical RSI divergence between confirmed price pivots.

Patterns:
    - Regular bullish divergence
    - Regular bearish divergence
    - Hidden bullish divergence
    - Hidden bearish divergence

Engineering:
    - Wilder RSI calculation.
    - Confirmed swing pivots only.
    - No future-candle look-ahead.
    - Explicit confirmation timestamps.
    - Configurable sensitivity and event limits.
    - No live execution or trade recommendations.

Important:
    Divergence is a historical analytical observation.
    It is not a prediction or a guarantee of future price movement.
"""

from __future__ import annotations

import math

from collections import Counter
from typing import Any, Dict, List, Sequence

from backend.core.market_data import Candle, validate_candles


ENGINE_NAME = "PLAYBOY EA Momentum Divergence Engine"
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


def _validate_number(
    value: float,
    name: str,
    minimum: float = 0.0,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric.")

    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric.") from None

    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")

    if number < minimum:
        raise ValueError(
            f"{name} must be at least {minimum}."
        )

    if maximum is not None and number > maximum:
        raise ValueError(
            f"{name} must not exceed {maximum}."
        )

    return number


def _normalise_candles(
    candles: Sequence[Candle],
) -> List[Candle]:
    if isinstance(candles, (str, bytes)):
        raise ValueError(
            "Candles must be a sequence of Candle objects."
        )

    if not isinstance(candles, Sequence):
        raise ValueError(
            "Candles must be a sequence."
        )

    data = list(candles)

    if not data:
        raise ValueError(
            "At least one candle is required."
        )

    validate_candles(data)

    return data


def _timestamp_string(candle: Candle) -> str:
    timestamp = candle.timestamp

    if hasattr(timestamp, "isoformat"):
        return timestamp.isoformat()

    return str(timestamp)


# ---------------------------------------------------------------------
# WILDER RSI
# ---------------------------------------------------------------------

def calculate_wilder_rsi(
    candles: Sequence[Candle],
    period: int = 14,
) -> List[float | None]:
    """
    Calculate Wilder's Relative Strength Index.

    Returns a list aligned with the original candles.

    Values before the first valid RSI observation are None.
    """

    _validate_integer(period, "period")

    data = _normalise_candles(candles)

    count = len(data)
    result: List[float | None] = [None] * count

    if count <= period:
        return result

    closes = [
        float(candle.close)
        for candle in data
    ]

    gains: List[float] = []
    losses: List[float] = []

    for index in range(1, count):
        change = closes[index] - closes[index - 1]

        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))

    average_gain = sum(gains[:period]) / period
    average_loss = sum(losses[:period]) / period

    def calculate_rsi(
        gain: float,
        loss: float,
    ) -> float:
        if gain == 0 and loss == 0:
            return 50.0

        if loss == 0:
            return 100.0

        if gain == 0:
            return 0.0

        relative_strength = gain / loss

        value = 100.0 - (
            100.0 / (1.0 + relative_strength)
        )

        return max(0.0, min(100.0, value))

    result[period] = calculate_rsi(
        average_gain,
        average_loss,
    )

    for index in range(period + 1, count):
        change_index = index - 1

        average_gain = (
            (average_gain * (period - 1))
            + gains[change_index]
        ) / period

        average_loss = (
            (average_loss * (period - 1))
            + losses[change_index]
        ) / period

        result[index] = calculate_rsi(
            average_gain,
            average_loss,
        )

    return result


# ---------------------------------------------------------------------
# CONFIRMED PRICE PIVOTS
# ---------------------------------------------------------------------

def _find_confirmed_pivots(
    candles: Sequence[Candle],
    left_bars: int = 3,
    right_bars: int = 3,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Identify unique local swing highs and lows.

    A pivot at index i is not confirmed until candle
    i + right_bars has closed.

    Equal-price plateaus are excluded to avoid ambiguous pivots.
    """

    _validate_integer(left_bars, "left_bars")
    _validate_integer(right_bars, "right_bars")

    data = list(candles)

    highs: List[Dict[str, Any]] = []
    lows: List[Dict[str, Any]] = []

    for index in range(
        left_bars,
        len(data) - right_bars,
    ):
        start = index - left_bars
        end = index + right_bars + 1

        window = data[start:end]

        current_high = float(data[index].high)
        current_low = float(data[index].low)

        window_highs = [
            float(candle.high)
            for candle in window
        ]

        window_lows = [
            float(candle.low)
            for candle in window
        ]

        # Require a unique high within the complete pivot window.
        if (
            current_high == max(window_highs)
            and window_highs.count(current_high) == 1
        ):
            highs.append(
                {
                    "index": index,
                    "price": current_high,
                    "confirmation_index": index + right_bars,
                    "pivot_timestamp": _timestamp_string(
                        data[index]
                    ),
                    "confirmation_timestamp": _timestamp_string(
                        data[index + right_bars]
                    ),
                }
            )

        # Require a unique low within the complete pivot window.
        if (
            current_low == min(window_lows)
            and window_lows.count(current_low) == 1
        ):
            lows.append(
                {
                    "index": index,
                    "price": current_low,
                    "confirmation_index": index + right_bars,
                    "pivot_timestamp": _timestamp_string(
                        data[index]
                    ),
                    "confirmation_timestamp": _timestamp_string(
                        data[index + right_bars]
                    ),
                }
            )

    return {
        "highs": highs,
        "lows": lows,
    }


# ---------------------------------------------------------------------
# DIVERGENCE COMPARISON
# ---------------------------------------------------------------------

def _compare_pivots(
    first: Dict[str, Any],
    second: Dict[str, Any],
    rsi_values: Sequence[float | None],
    pivot_type: str,
    minimum_price_change_pct: float,
    minimum_rsi_change: float,
    max_bars_between_pivots: int,
) -> Dict[str, Any] | None:
    """
    Compare two consecutive confirmed pivots of the same type.
    """

    first_index = first["index"]
    second_index = second["index"]

    separation = second_index - first_index

    if separation <= 0:
        return None

    if separation > max_bars_between_pivots:
        return None

    first_rsi = rsi_values[first_index]
    second_rsi = rsi_values[second_index]

    if first_rsi is None or second_rsi is None:
        return None

    first_price = float(first["price"])
    second_price = float(second["price"])

    if first_price <= 0:
        return None

    price_change_pct = (
        (second_price - first_price)
        / abs(first_price)
    ) * 100.0

    rsi_change = second_rsi - first_rsi

    # Filter small differences to reduce insignificant comparisons.
    if abs(price_change_pct) < minimum_price_change_pct:
        return None

    if abs(rsi_change) < minimum_rsi_change:
        return None

    pattern = None
    direction = None
    divergence_type = None

    if pivot_type == "HIGH":
        # Price makes a higher high, RSI makes a lower high.
        if price_change_pct > 0 and rsi_change < 0:
            pattern = "REGULAR_BEARISH_DIVERGENCE"
            direction = "BEARISH"
            divergence_type = "REGULAR"

        # Price makes a lower high, RSI makes a higher high.
        elif price_change_pct < 0 and rsi_change > 0:
            pattern = "HIDDEN_BEARISH_DIVERGENCE"
            direction = "BEARISH"
            divergence_type = "HIDDEN"

    elif pivot_type == "LOW":
        # Price makes a lower low, RSI makes a higher low.
        if price_change_pct < 0 and rsi_change > 0:
            pattern = "REGULAR_BULLISH_DIVERGENCE"
            direction = "BULLISH"
            divergence_type = "REGULAR"

        # Price makes a higher low, RSI makes a lower low.
        elif price_change_pct > 0 and rsi_change < 0:
            pattern = "HIDDEN_BULLISH_DIVERGENCE"
            direction = "BULLISH"
            divergence_type = "HIDDEN"

    if pattern is None:
        return None

    return {
        "pattern": pattern,
        "direction": direction,
        "divergence_type": divergence_type,
        "pivot_type": pivot_type,
        "first_pivot": {
            "index": first_index,
            "price": first_price,
            "rsi": round(first_rsi, 6),
            "timestamp": first["pivot_timestamp"],
        },
        "second_pivot": {
            "index": second_index,
            "price": second_price,
            "rsi": round(second_rsi, 6),
            "timestamp": second["pivot_timestamp"],
        },
        "price_change_percent": round(
            price_change_pct,
            6,
        ),
        "rsi_change": round(
            rsi_change,
            6,
        ),
        "bars_between_pivots": separation,
        "confirmation_index": second[
            "confirmation_index"
        ],
        "confirmation_timestamp": second[
            "confirmation_timestamp"
        ],
    }


# ---------------------------------------------------------------------
# EVENT DETECTION
# ---------------------------------------------------------------------

def _detect_divergences(
    pivots: Sequence[Dict[str, Any]],
    rsi_values: Sequence[float | None],
    pivot_type: str,
    minimum_price_change_pct: float,
    minimum_rsi_change: float,
    max_bars_between_pivots: int,
) -> List[Dict[str, Any]]:
    """
    Compare consecutive pivots chronologically.
    """

    events: List[Dict[str, Any]] = []

    for index in range(1, len(pivots)):
        previous = pivots[index - 1]
        current = pivots[index]

        event = _compare_pivots(
            first=previous,
            second=current,
            rsi_values=rsi_values,
            pivot_type=pivot_type,
            minimum_price_change_pct=minimum_price_change_pct,
            minimum_rsi_change=minimum_rsi_change,
            max_bars_between_pivots=max_bars_between_pivots,
        )

        if event is not None:
            events.append(event)

    return events


# ---------------------------------------------------------------------
# MAIN ENGINE
# ---------------------------------------------------------------------

def analyse_momentum_divergence(
    candles: Sequence[Candle],
    rsi_period: int = 14,
    left_bars: int = 3,
    right_bars: int = 3,
    minimum_price_change_pct: float = 0.01,
    minimum_rsi_change: float = 1.0,
    max_bars_between_pivots: int = 100,
    event_limit: int = 250,
) -> Dict[str, Any]:
    """
    Analyse a candle series for historical RSI divergence.

    The confirmation timestamp is the close of the candle
    that confirms the second pivot.

    Events must not be treated as available before that time.
    """

    _validate_integer(rsi_period, "rsi_period")
    _validate_integer(left_bars, "left_bars")
    _validate_integer(right_bars, "right_bars")
    _validate_integer(
        max_bars_between_pivots,
        "max_bars_between_pivots",
    )
    _validate_integer(event_limit, "event_limit")

    minimum_price_change_pct = _validate_number(
        minimum_price_change_pct,
        "minimum_price_change_pct",
        minimum=0.0,
        maximum=100.0,
    )

    minimum_rsi_change = _validate_number(
        minimum_rsi_change,
        "minimum_rsi_change",
        minimum=0.0,
        maximum=100.0,
    )

    data = _normalise_candles(candles)

    rsi_values = calculate_wilder_rsi(
        data,
        period=rsi_period,
    )

    pivots = _find_confirmed_pivots(
        data,
        left_bars=left_bars,
        right_bars=right_bars,
    )

    bearish_events = _detect_divergences(
        pivots=pivots["highs"],
        rsi_values=rsi_values,
        pivot_type="HIGH",
        minimum_price_change_pct=minimum_price_change_pct,
        minimum_rsi_change=minimum_rsi_change,
        max_bars_between_pivots=max_bars_between_pivots,
    )

    bullish_events = _detect_divergences(
        pivots=pivots["lows"],
        rsi_values=rsi_values,
        pivot_type="LOW",
        minimum_price_change_pct=minimum_price_change_pct,
        minimum_rsi_change=minimum_rsi_change,
        max_bars_between_pivots=max_bars_between_pivots,
    )

    all_events = bullish_events + bearish_events

    all_events.sort(
        key=lambda event: (
            event["confirmation_index"],
            event["second_pivot"]["index"],
            event["pattern"],
        )
    )

    pattern_counts = Counter(
        event["pattern"]
        for event in all_events
    )

    direction_counts = Counter(
        event["direction"]
        for event in all_events
    )

    total_detected = len(all_events)

    returned_events = all_events[-event_limit:]

    latest_rsi = (
        rsi_values[-1]
        if rsi_values
        else None
    )

    if len(data) <= rsi_period:
        readiness = "INSUFFICIENT_RSI_HISTORY"
    elif not pivots["highs"] and not pivots["lows"]:
        readiness = "NO_CONFIRMED_PIVOTS"
    else:
        readiness = "READY"

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "status": readiness,
        "instrument": data[0].symbol,
        "timeframe": data[0].timeframe,

        "data_window": {
            "candles_analyzed": len(data),
            "first_timestamp": _timestamp_string(data[0]),
            "last_timestamp": _timestamp_string(data[-1]),
        },

        "momentum": {
            "indicator": "WILDER_RSI",
            "period": rsi_period,
            "latest_value": (
                round(latest_rsi, 6)
                if latest_rsi is not None
                else None
            ),
            "valid_observations": sum(
                value is not None
                for value in rsi_values
            ),
        },

        "pivot_summary": {
            "confirmed_highs": len(pivots["highs"]),
            "confirmed_lows": len(pivots["lows"]),
            "left_bars": left_bars,
            "right_bars": right_bars,
        },

        "summary": {
            "total_divergences_detected": total_detected,
            "events_returned": len(returned_events),
            "events_omitted": (
                total_detected - len(returned_events)
            ),
            "pattern_counts": dict(
                sorted(pattern_counts.items())
            ),
            "direction_counts": dict(
                sorted(direction_counts.items())
            ),
        },

        "events": returned_events,

        "configuration": {
            "rsi_period": rsi_period,
            "left_bars": left_bars,
            "right_bars": right_bars,
            "minimum_price_change_pct": (
                minimum_price_change_pct
            ),
            "minimum_rsi_change": minimum_rsi_change,
            "max_bars_between_pivots": (
                max_bars_between_pivots
            ),
            "event_limit": event_limit,
        },

        "limitations": [
            "Divergence is a historical observation, not a forecast.",
            "A pivot becomes usable only after right_bars have closed.",
            "Confirmation timestamps must be respected in backtesting.",
            "RSI divergence can persist without a price reversal.",
            "This engine does not calculate calibrated probabilities.",
            "This engine does not generate trade instructions.",
            "No live trading or order execution is supported.",
        ],
    }


# American spelling compatibility
def analyze_momentum_divergence(
    candles: Sequence[Candle],
    **kwargs: Any,
) -> Dict[str, Any]:
    return analyse_momentum_divergence(
        candles,
        **kwargs,
    )