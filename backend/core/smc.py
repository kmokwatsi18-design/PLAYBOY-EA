
"""
PLAYBOY EA - Smart Money Concepts Engine
Version: 1.0.0

Historical price-action analysis:
- Confirmed swing highs and lows
- Break of Structure (BOS)
- Change of Character (CHoCH)
- Bullish and bearish order blocks
- Bullish and bearish Fair Value Gaps (FVG)
- FVG mitigation, filling and invalidation
- Order block mitigation and invalidation
- Premium, equilibrium and discount zones

All events are evaluated using supplied historical candles.
No automatic execution, trade instructions or future-candle
data are used to identify an event.
"""

from collections.abc import Sequence
from math import isfinite
from numbers import Real
from typing import Optional

from .market_data import Candle, validate_candles
from .indicators import calculate_indicators
from .market_structure import (
    find_confirmed_swings,
    find_structure_breaks,
)


ENGINE_NAME = "PLAYBOY EA SMART MONEY CONCEPTS ENGINE"
ENGINE_VERSION = "1.0.0"

DEFAULT_LEFT_BARS = 2
DEFAULT_RIGHT_BARS = 2
DEFAULT_ORDER_BLOCK_LOOKBACK = 20
DEFAULT_MINIMUM_DISPLACEMENT_ATR = 0.5

VALID_DIRECTIONS = {"BULLISH", "BEARISH"}
VALID_SWING_TYPES = {"HIGH", "LOW"}


# =========================================================
# VALIDATION
# =========================================================

def _validate_positive_integer(name: str, value: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 1
    ):
        raise ValueError(
            f"{name} must be a positive integer"
        )

    return value


def _validate_nonnegative_number(
    name: str,
    value: Real,
) -> float:

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(float(value))
        or float(value) < 0
    ):
        raise ValueError(
            f"{name} must be a finite non-negative number"
        )

    return float(value)


def _validate_candles(candles: Sequence[Candle]) -> list[Candle]:

    if (
        isinstance(candles, (str, bytes))
        or not isinstance(candles, Sequence)
    ):
        raise ValueError(
            "Candles must be a sequence of Candle objects"
        )

    data = list(candles)

    if not data:
        raise ValueError("At least one candle is required")

    if not all(isinstance(item, Candle) for item in data):
        raise ValueError(
            "Every item must be a Candle object"
        )

    validate_candles(data)

    return data


def _latest_valid(values) -> Optional[float]:

    for value in reversed(values):

        if value is None:
            continue

        number = float(value)

        if isfinite(number):
            return number

    return None


# =========================================================
# SWING SERIALIZATION
# =========================================================

def _serialize_swing(swing, right_bars: int) -> dict:

    confirmation_index = swing.index + right_bars

    return {
        "type": swing.kind,
        "price": float(swing.price),
        "pivot_index": int(swing.index),
        "confirmation_index": int(confirmation_index),
        "confirmed": True,
        "timestamp": None,
    }


def _build_swing_events(candles, swings, right_bars):

    events = []

    for swing in swings:

        confirmation_index = swing.index + right_bars

        if confirmation_index >= len(candles):
            continue

        event = _serialize_swing(swing, right_bars)

        event["timestamp"] = (
            candles[confirmation_index].timestamp
        )

        events.append(event)

    return sorted(
        events,
        key=lambda item: item["confirmation_index"],
    )


# =========================================================
# BREAK OF STRUCTURE AND CHANGE OF CHARACTER
# =========================================================

def _classify_structure_breaks(
    candles,
    left_bars,
    right_bars,
):
    """
    Classify confirmed structural breaks.

    Initial break:
        First established directional break.

    BOS:
        Break in the direction of the existing structure trend.

    CHoCH:
        Break against the existing structure trend.
    """

    raw_breaks = find_structure_breaks(
        candles,
        left=left_bars,
        right=right_bars,
    )

    previous_trend = None
    events = []

    for event in raw_breaks:

        direction = event.direction

        if direction not in VALID_DIRECTIONS:
            raise ValueError(
                f"Unexpected structure direction: {direction}"
            )

        if previous_trend is None:

            event_type = "INITIAL_BREAK"

        elif direction == previous_trend:

            event_type = "BOS"

        else:

            event_type = "CHoCH"

        confirmation_index = (
            event.pivot_index + right_bars
        )

        events.append({
            "event": event_type,
            "direction": direction,
            "previous_trend": previous_trend,
            "new_trend": direction,
            "level": float(event.level),
            "pivot_index": int(event.pivot_index),
            "confirmation_index": int(confirmation_index),
            "break_index": int(event.break_index),
            "break_timestamp": (
                candles[event.break_index].timestamp
            ),
            "confirmation_timestamp": (
                candles[confirmation_index].timestamp
            ),
        })

        previous_trend = direction

    return events, previous_trend


# =========================================================
# FAIR VALUE GAP DETECTION
# =========================================================

def _detect_fair_value_gaps(
    candles,
    atr_values,
    minimum_fvg_atr,
):
    """
    Detect three-candle Fair Value Gaps.

    Bullish:
        Current candle low > candle two bars earlier high.

    Bearish:
        Current candle high < candle two bars earlier low.

    A gap is only created at the close of its third candle.
    """

    gaps = []

    for i in range(2, len(candles)):

        first = candles[i - 2]
        middle = candles[i - 1]
        third = candles[i]

        atr_value = atr_values[i]

        # ---------------------------------------------
        # Bullish FVG
        # ---------------------------------------------

        if third.low > first.high:

            lower = float(first.high)
            upper = float(third.low)

            gap_size = upper - lower

            gap_atr = (
                gap_size / atr_value
                if atr_value is not None and atr_value > 0
                else None
            )

            if minimum_fvg_atr > 0:

                if gap_atr is None or gap_atr < minimum_fvg_atr:
                    continue

            gaps.append({
                "direction": "BULLISH",
                "lower": lower,
                "upper": upper,
                "gap_size": gap_size,
                "gap_atr": gap_atr,
                "first_candle_index": i - 2,
                "middle_candle_index": i - 1,
                "confirmation_index": i,
                "formed_at": third.timestamp,
                "mitigation_index": None,
                "fill_index": None,
                "invalidation_index": None,
            })

        # ---------------------------------------------
        # Bearish FVG
        # ---------------------------------------------

        elif third.high < first.low:

            lower = float(third.high)
            upper = float(first.low)

            gap_size = upper - lower

            gap_atr = (
                gap_size / atr_value
                if atr_value is not None and atr_value > 0
                else None
            )

            if minimum_fvg_atr > 0:

                if gap_atr is None or gap_atr < minimum_fvg_atr:
                    continue

            gaps.append({
                "direction": "BEARISH",
                "lower": lower,
                "upper": upper,
                "gap_size": gap_size,
                "gap_atr": gap_atr,
                "first_candle_index": i - 2,
                "middle_candle_index": i - 1,
                "confirmation_index": i,
                "formed_at": third.timestamp,
                "mitigation_index": None,
                "fill_index": None,
                "invalidation_index": None,
            })

    return gaps


def _evaluate_fvg_history(candles, gaps):
    """
    Evaluate FVG states using candles after formation.

    Status:
        UNTOUCHED
        PARTIALLY_MITIGATED
        FULLY_FILLED
        INVALIDATED

    Status is calculated as of the final supplied candle.
    """

    evaluated = []

    for original in gaps:

        gap = dict(original)

        lower = gap["lower"]
        upper = gap["upper"]

        for i in range(gap["confirmation_index"] + 1, len(candles)):

            candle = candles[i]

            if gap["direction"] == "BULLISH":

                touched = (
                    candle.low <= upper
                    and candle.high >= lower
                )

                filled = candle.low <= lower
                invalidated = candle.close < lower

            else:

                touched = (
                    candle.high >= lower
                    and candle.low <= upper
                )

                filled = candle.high >= upper
                invalidated = candle.close > upper

            if touched and gap["mitigation_index"] is None:
                gap["mitigation_index"] = i

            if filled and gap["fill_index"] is None:
                gap["fill_index"] = i

            if invalidated:
                gap["invalidation_index"] = i
                break

        if gap["invalidation_index"] is not None:

            status = "INVALIDATED"

        elif gap["fill_index"] is not None:

            status = "FULLY_FILLED"

        elif gap["mitigation_index"] is not None:

            status = "PARTIALLY_MITIGATED"

        else:

            status = "UNTOUCHED"

        gap["status"] = status
        gap["evaluated_through_index"] = len(candles) - 1

        evaluated.append(gap)

    return evaluated


# =========================================================
# ORDER BLOCK DETECTION
# =========================================================

def _find_order_block_origin(
    candles,
    structure_event,
    right_bars,
    lookback,
):
    """
    Find the last opposing candle before a structural break.

    Bullish structural break:
        Search for the last bearish candle.

    Bearish structural break:
        Search for the last bullish candle.

    Only candles preceding the break are considered.
    """

    direction = structure_event["direction"]

    confirmation_start = (
        structure_event["pivot_index"] + right_bars
    )

    break_index = structure_event["break_index"]

    search_start = max(
        confirmation_start,
        break_index - lookback,
        0,
    )

    for i in range(break_index - 1, search_start - 1, -1):

        candle = candles[i]

        bearish_candle = candle.close < candle.open
        bullish_candle = candle.close > candle.open

        if direction == "BULLISH" and bearish_candle:
            return i

        if direction == "BEARISH" and bullish_candle:
            return i

    return None


def _detect_order_blocks(
    candles,
    structure_events,
    atr_values,
    right_bars,
    lookback,
    minimum_displacement_atr,
):
    """
    Detect candidate order blocks associated with
    structurally confirmed breaks.

    The block uses the full high-low range of its origin candle.
    """

    blocks = []
    rejected = 0

    for event in structure_events:

        break_index = event["break_index"]

        origin_index = _find_order_block_origin(
            candles,
            event,
            right_bars,
            lookback,
        )

        if origin_index is None:
            rejected += 1
            continue

        origin = candles[origin_index]
        displacement = candles[break_index]

        atr_value = atr_values[break_index]

        body_size = abs(
            displacement.close - displacement.open
        )

        displacement_ratio = (
            body_size / atr_value
            if atr_value is not None and atr_value > 0
            else None
        )

        if minimum_displacement_atr > 0:

            if (
                displacement_ratio is None
                or displacement_ratio < minimum_displacement_atr
            ):
                rejected += 1
                continue

        blocks.append({
            "direction": event["direction"],
            "event_type": event["event"],
            "lower": float(origin.low),
            "upper": float(origin.high),
            "zone_basis": "FULL_CANDLE_RANGE",
            "origin_index": int(origin_index),
            "origin_timestamp": origin.timestamp,
            "structure_break_index": int(break_index),
            "formed_at": displacement.timestamp,
            "displacement_body": float(body_size),
            "displacement_atr": displacement_ratio,
            "mitigation_index": None,
            "invalidation_index": None,
        })

    return blocks, rejected


def _evaluate_order_block_history(candles, blocks):
    """
    Evaluate order block interaction after confirmation.

    Mitigation:
        A subsequent candle range overlaps the block.

    Invalidation:
        A subsequent candle closes beyond the far edge
        of the block in the invalidating direction.
    """

    evaluated = []

    for original in blocks:

        block = dict(original)

        lower = block["lower"]
        upper = block["upper"]

        for i in range(
            block["structure_break_index"] + 1,
            len(candles),
        ):

            candle = candles[i]

            if block["direction"] == "BULLISH":

                invalidated = candle.close < lower

            else:

                invalidated = candle.close > upper

            touched = (
                candle.high >= lower
                and candle.low <= upper
            )

            if touched and block["mitigation_index"] is None:
                block["mitigation_index"] = i

            if invalidated:
                block["invalidation_index"] = i
                break

        if block["invalidation_index"] is not None:

            status = "INVALIDATED"

        elif block["mitigation_index"] is not None:

            status = "MITIGATED"

        else:

            status = "UNTOUCHED"

        block["status"] = status
        block["evaluated_through_index"] = len(candles) - 1

        evaluated.append(block)

    return evaluated


# =========================================================
# PREMIUM AND DISCOUNT
# =========================================================

def _calculate_premium_discount(
    candles,
    swings,
):
    """
    Calculate price location inside the latest confirmed
    swing-high/swing-low range.

    Midpoint:
        50 percent of the dealing range.

    Above midpoint:
        PREMIUM.

    Below midpoint:
        DISCOUNT.

    At midpoint:
        EQUILIBRIUM.
    """

    highs = [
        swing for swing in swings
        if swing.kind == "HIGH"
    ]

    lows = [
        swing for swing in swings
        if swing.kind == "LOW"
    ]

    if not highs or not lows:

        return {
            "status": "INSUFFICIENT_SWINGS",
            "range_high": None,
            "range_low": None,
            "equilibrium": None,
            "current_price": float(candles[-1].close),
            "position": "UNAVAILABLE",
            "range_percentage": None,
        }

    latest_high = max(highs, key=lambda item: item.index)
    latest_low = max(lows, key=lambda item: item.index)

    range_high = float(latest_high.price)
    range_low = float(latest_low.price)

    if range_high <= range_low:

        return {
            "status": "INVALID_DEALING_RANGE",
            "range_high": range_high,
            "range_low": range_low,
            "equilibrium": None,
            "current_price": float(candles[-1].close),
            "position": "UNAVAILABLE",
            "range_percentage": None,
        }

    midpoint = (range_high + range_low) / 2
    current_price = float(candles[-1].close)

    if current_price > midpoint:

        position = "PREMIUM"

    elif current_price < midpoint:

        position = "DISCOUNT"

    else:

        position = "EQUILIBRIUM"

    range_percentage = (
        (current_price - range_low)
        / (range_high - range_low)
    ) * 100

    return {
        "status": "AVAILABLE",
        "range_high": range_high,
        "range_low": range_low,
        "equilibrium": midpoint,
        "current_price": current_price,
        "position": position,
        "range_percentage": round(range_percentage, 4),
        "high_pivot_index": latest_high.index,
        "low_pivot_index": latest_low.index,
    }


# =========================================================
# SUMMARY
# =========================================================

def _summarize(events, event_limit):

    return {
        "total": len(events),
        "returned": min(len(events), event_limit),
        "truncated": len(events) > event_limit,
        "events": events[-event_limit:],
    }


# =========================================================
# MAIN SMC ENGINE
# =========================================================

def analyse_smc(
    candles: Sequence[Candle],
    left_bars: int = DEFAULT_LEFT_BARS,
    right_bars: int = DEFAULT_RIGHT_BARS,
    order_block_lookback: int = DEFAULT_ORDER_BLOCK_LOOKBACK,
    minimum_displacement_atr: float = (
        DEFAULT_MINIMUM_DISPLACEMENT_ATR
    ),
    minimum_fvg_atr: float = 0.0,
    event_limit: int = 100,
) -> dict:
    """
    Run the Smart Money Concepts historical analysis engine.

    All structure and pattern events are based on the supplied
    chronological candle history.

    The final returned zone states are retrospective states
    evaluated through the final supplied candle.

    For point-in-time historical simulation, run this function
    on a candle prefix ending at each simulation timestamp.
    """

    # Validate settings.
    left_bars = _validate_positive_integer(
        "left_bars",
        left_bars,
    )

    right_bars = _validate_positive_integer(
        "right_bars",
        right_bars,
    )

    order_block_lookback = _validate_positive_integer(
        "order_block_lookback",
        order_block_lookback,
    )

    event_limit = _validate_positive_integer(
        "event_limit",
        event_limit,
    )

    minimum_displacement_atr = _validate_nonnegative_number(
        "minimum_displacement_atr",
        minimum_displacement_atr,
    )

    minimum_fvg_atr = _validate_nonnegative_number(
        "minimum_fvg_atr",
        minimum_fvg_atr,
    )

    # Validate historical data.
    data = _validate_candles(candles)

    latest = data[-1]

    # Calculate ATR once for historical displacement filtering.
    indicators = calculate_indicators(data)

    atr_values = indicators["atr_14"]

    # 1. Confirmed swings.
    swings = find_confirmed_swings(
        data,
        left=left_bars,
        right=right_bars,
    )

    swing_events = _build_swing_events(
        data,
        swings,
        right_bars,
    )

    # 2. BOS and CHoCH.
    structure_events, final_structure_trend = (
        _classify_structure_breaks(
            data,
            left_bars,
            right_bars,
        )
    )

    # 3. Fair Value Gaps.
    raw_gaps = _detect_fair_value_gaps(
        data,
        atr_values,
        minimum_fvg_atr,
    )

    fair_value_gaps = _evaluate_fvg_history(
        data,
        raw_gaps,
    )

    bullish_fvgs = [
        gap for gap in fair_value_gaps
        if gap["direction"] == "BULLISH"
    ]

    bearish_fvgs = [
        gap for gap in fair_value_gaps
        if gap["direction"] == "BEARISH"
    ]

    # 4. Order blocks.
    raw_blocks, rejected_blocks = _detect_order_blocks(
        data,
        structure_events,
        atr_values,
        right_bars,
        order_block_lookback,
        minimum_displacement_atr,
    )

    order_blocks = _evaluate_order_block_history(
        data,
        raw_blocks,
    )

    bullish_blocks = [
        block for block in order_blocks
        if block["direction"] == "BULLISH"
    ]

    bearish_blocks = [
        block for block in order_blocks
        if block["direction"] == "BEARISH"
    ]

    # 5. Premium and discount range.
    premium_discount = _calculate_premium_discount(
        data,
        swings,
    )

    # 6. Overall structural summary.
    bos_events = [
        event for event in structure_events
        if event["event"] == "BOS"
    ]

    choch_events = [
        event for event in structure_events
        if event["event"] == "CHoCH"
    ]

    initial_breaks = [
        event for event in structure_events
        if event["event"] == "INITIAL_BREAK"
    ]

    latest_structure_event = (
        structure_events[-1]
        if structure_events
        else None
    )

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,

        "analysis_type": "HISTORICAL_SMC_ANALYSIS",

        "instrument": {
            "symbol": latest.symbol.strip().upper(),
            "timeframe": latest.timeframe.strip().upper(),
            "candle_count": len(data),
            "first_timestamp": data[0].timestamp,
            "latest_timestamp": latest.timestamp,
            "latest_close": float(latest.close),
        },

        "structure": {
            "final_structural_trend": final_structure_trend,
            "total_break_events": len(structure_events),
            "initial_breaks": len(initial_breaks),
            "bos_count": len(bos_events),
            "choch_count": len(choch_events),

            "latest_event": latest_structure_event,

            "recent_events": _summarize(
                structure_events,
                event_limit,
            ),
        },

        "swing_points": {
            "total": len(swing_events),

            "highs": sum(
                1 for item in swing_events
                if item["type"] == "HIGH"
            ),

            "lows": sum(
                1 for item in swing_events
                if item["type"] == "LOW"
            ),

            "recent_events": _summarize(
                swing_events,
                event_limit,
            ),
        },

        "order_blocks": {
            "total": len(order_blocks),
            "bullish_count": len(bullish_blocks),
            "bearish_count": len(bearish_blocks),
            "rejected_without_valid_origin_or_displacement": (
                rejected_blocks
            ),

            "bullish": _summarize(
                bullish_blocks,
                event_limit,
            ),

            "bearish": _summarize(
                bearish_blocks,
                event_limit,
            ),
        },

        "fair_value_gaps": {
            "total": len(fair_value_gaps),
            "bullish_count": len(bullish_fvgs),
            "bearish_count": len(bearish_fvgs),

            "bullish": _summarize(
                bullish_fvgs,
                event_limit,
            ),

            "bearish": _summarize(
                bearish_fvgs,
                event_limit,
            ),
        },

        "premium_discount": premium_discount,

        "configuration": {
            "left_bars": left_bars,
            "right_bars": right_bars,
            "order_block_lookback": order_block_lookback,
            "minimum_displacement_atr": (
                minimum_displacement_atr
            ),
            "minimum_fvg_atr": minimum_fvg_atr,
            "event_limit": event_limit,
        },

        "data_quality": {
            "validation": "PASSED",
            "chronological_order": "VALIDATED",
            "swing_confirmation": "RIGHT_BAR_CONFIRMED",
            "fvg_confirmation": "THIRD_CANDLE_CLOSED",
            "order_block_confirmation": "STRUCTURE_BREAK_CLOSED",
            "zone_status_as_of": latest.timestamp,
            "minimum_atr_history": 14,
            "atr_available": any(
                value is not None
                for value in atr_values
            ),
        },

        "methodology": {
            "structure": (
                "A confirmed swing level must be crossed by "
                "a candle close."
            ),
            "bos": (
                "A structural break in the previously established "
                "direction."
            ),
            "choch": (
                "A structural break opposite to the previously "
                "established direction."
            ),
            "initial_break": (
                "The first directional structural break where "
                "no previous structural trend has been established."
            ),
            "fair_value_gap": (
                "A three-candle imbalance using the non-overlap "
                "between the first and third candle ranges."
            ),
            "order_block": (
                "The last opposing candle between pivot confirmation "
                "and a confirmed structural break, subject to the "
                "configured displacement filter."
            ),
            "premium_discount": (
                "Price location relative to the midpoint of the "
                "latest confirmed swing-high and swing-low range."
            ),
        },

        "interpretation": (
            "Historical price-action classification only. "
            "SMC labels are rule-based observations and do not "
            "represent guaranteed institutional activity, "
            "future price direction, calibrated probabilities, "
            "or trade instructions."
        ),
    }


# American spelling alias for external integrations.
analyze_smc = analyse_smc
