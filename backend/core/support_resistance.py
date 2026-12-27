"""
PLAYBOY EA - Support and Resistance Analysis Engine
Version: 1.0.0

Features:
- Confirmed historical support and resistance pivots
- Price-level clustering
- Historical touch and reaction tracking
- Consecutive-close break confirmation
- Level status and nearest-level context
- Explicit event and data-quality diagnostics

This engine performs historical analysis only.
It does not execute trades or provide trade instructions.
"""

from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Real
from statistics import median

from .market_data import Candle, validate_candles
from .liquidity import find_confirmed_pivots


ENGINE_NAME = "PLAYBOY EA SUPPORT AND RESISTANCE ENGINE"
ENGINE_VERSION = "1.0.0"


# =========================================================
# VALIDATION
# =========================================================

def _positive_integer(name: str, value: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 1
    ):
        raise ValueError(
            f"{name} must be a positive integer"
        )

    return value


def _finite_number(
    name: str,
    value: Real,
    minimum: float = 0.0,
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(float(value))
        or float(value) < minimum
    ):
        raise ValueError(
            f"{name} must be a finite number "
            f"greater than or equal to {minimum}"
        )

    return float(value)


def _validate_candles(
    candles: Sequence[Candle],
) -> list[Candle]:
    if (
        isinstance(candles, (str, bytes))
        or not isinstance(candles, Sequence)
    ):
        raise ValueError(
            "candles must be a sequence of Candle objects"
        )

    data = list(candles)

    if not data:
        raise ValueError(
            "At least one candle is required"
        )

    if not all(
        isinstance(candle, Candle)
        for candle in data
    ):
        raise ValueError(
            "Every item must be a Candle object"
        )

    validate_candles(data)

    return data


# =========================================================
# PRICE LEVEL CLUSTERING
# =========================================================

def _cluster_pivots(
    points,
    kind: str,
    tolerance: float,
    right: int,
    minimum_touches: int,
    candle_count: int,
) -> list[dict]:
    """
    Group confirmed pivot prices into historical levels.

    Clustering is anchored to the first price in each
    sorted group. This avoids unlimited chained clustering.

    A level becomes available only after every pivot used
    to establish that cluster has been confirmed.
    """

    selected = sorted(
        (
            point
            for point in points
            if point.kind == kind
        ),
        key=lambda point: (
            point.price,
            point.index,
        ),
    )

    clusters = []
    position = 0

    while position < len(selected):

        anchor_price = float(
            selected[position].price
        )

        group = []

        while position < len(selected):

            point = selected[position]

            if (
                float(point.price) - anchor_price
                > tolerance
            ):
                break

            group.append(point)
            position += 1

        if len(group) < minimum_touches:
            continue

        pivot_indices = sorted(
            int(point.index)
            for point in group
        )

        confirmation_indices = [
            int(point.index) + right
            for point in group
        ]

        confirmed_at = max(
            confirmation_indices
        )

        if confirmed_at >= candle_count:
            continue

        prices = [
            float(point.price)
            for point in group
        ]

        level_price = float(
            median(prices)
        )

        clusters.append({
            "kind": kind,
            "price": level_price,
            "lower_bound": level_price - tolerance,
            "upper_bound": level_price + tolerance,
            "pivot_indices": pivot_indices,
            "pivot_prices": prices,
            "pivot_count": len(group),
            "confirmed_at": confirmed_at,
        })

    return clusters


def _build_levels(
    candles: Sequence[Candle],
    tolerance: float,
    left: int,
    right: int,
    minimum_touches: int,
) -> list[dict]:
    """Build independent support and resistance levels."""

    points = find_confirmed_pivots(
        candles,
        left=left,
        right=right,
    )

    resistance_clusters = _cluster_pivots(
        points=points,
        kind="HIGH",
        tolerance=tolerance,
        right=right,
        minimum_touches=minimum_touches,
        candle_count=len(candles),
    )

    support_clusters = _cluster_pivots(
        points=points,
        kind="LOW",
        tolerance=tolerance,
        right=right,
        minimum_touches=minimum_touches,
        candle_count=len(candles),
    )

    # Assign stable identifiers after chronological sorting.
    combined = []

    for item in support_clusters:
        combined.append({
            **item,
            "role": "SUPPORT",
        })

    for item in resistance_clusters:
        combined.append({
            **item,
            "role": "RESISTANCE",
        })

    combined.sort(
        key=lambda item: (
            item["confirmed_at"],
            item["price"],
            item["role"],
        )
    )

    counters = {
        "SUPPORT": 0,
        "RESISTANCE": 0,
    }

    for item in combined:

        counters[item["role"]] += 1

        item["level_id"] = (
            f"SR-{item['role']}-"
            f"{counters[item['role']]:04d}"
        )

    return combined


# =========================================================
# LEVEL INTERACTION ANALYSIS
# =========================================================

def _intersects_zone(
    candle: Candle,
    lower_bound: float,
    upper_bound: float,
) -> bool:
    """Check whether a candle's price range intersects a zone."""

    return (
        candle.high >= lower_bound
        and candle.low <= upper_bound
    )


def _is_close_beyond_level(
    candle: Candle,
    level: Mapping,
) -> bool:
    """Check for a close beyond the outer edge of a level."""

    if level["role"] == "SUPPORT":
        return candle.close < level["lower_bound"]

    return candle.close > level["upper_bound"]


def _classify_touch(
    candle: Candle,
    level: Mapping,
) -> str:
    """
    Describe where the candle closed relative to the
    central historical level.

    These labels describe candle behaviour only.
    They do not establish future support or resistance.
    """

    price = level["price"]

    if level["role"] == "SUPPORT":

        if candle.close >= price:
            return "HELD_AT_CLOSE"

        return "CLOSED_BELOW_LEVEL_WITHIN_ZONE"

    if candle.close <= price:
        return "HELD_AT_CLOSE"

    return "CLOSED_ABOVE_LEVEL_WITHIN_ZONE"


def _analyse_level_history(
    candles: Sequence[Candle],
    level: Mapping,
    break_confirmation_bars: int,
    minimum_bars_between_touches: int,
) -> dict:
    """
    Track touches and confirmed breaks after level confirmation.

    Consecutive closes beyond the outer zone boundary are
    required before a level is marked as broken.
    """

    confirmation_index = level["confirmed_at"]

    touches = []
    pending_break = None
    confirmed_break = None

    pending_start = None
    pending_count = 0

    last_touch_index = None

    for index in range(
        confirmation_index + 1,
        len(candles),
    ):

        candle = candles[index]

        # ---------------------------------------------
        # 1. Check consecutive closes beyond the zone.
        # ---------------------------------------------

        beyond = _is_close_beyond_level(
            candle,
            level,
        )

        if beyond:

            if pending_start is None:
                pending_start = index
                pending_count = 1
            else:
                pending_count += 1

            if pending_count >= break_confirmation_bars:

                confirmed_break = {
                    "level_id": level["level_id"],
                    "role": level["role"],
                    "level_price": level["price"],
                    "first_close_beyond_index": pending_start,
                    "first_close_beyond_timestamp": (
                        candles[pending_start].timestamp
                    ),
                    "confirmation_index": index,
                    "confirmation_timestamp": (
                        candle.timestamp
                    ),
                    "confirmation_bars": (
                        break_confirmation_bars
                    ),
                    "closing_price": float(candle.close),
                    "direction": (
                        "DOWN"
                        if level["role"] == "SUPPORT"
                        else "UP"
                    ),
                }

                break

            continue

        # A close back inside the boundary resets the
        # consecutive-close confirmation sequence.
        pending_start = None
        pending_count = 0

        # ---------------------------------------------
        # 2. Detect a touch or retest of the level.
        # ---------------------------------------------

        if not _intersects_zone(
            candle,
            level["lower_bound"],
            level["upper_bound"],
        ):
            continue

        if last_touch_index is not None:

            bars_since_touch = (
                index - last_touch_index
            )

            if (
                bars_since_touch
                < minimum_bars_between_touches
            ):
                continue

        outcome = _classify_touch(
            candle,
            level,
        )

        touches.append({
            "level_id": level["level_id"],
            "candle_index": index,
            "timestamp": candle.timestamp,
            "open": float(candle.open),
            "high": float(candle.high),
            "low": float(candle.low),
            "close": float(candle.close),
            "outcome": outcome,
        })

        last_touch_index = index

    # ---------------------------------------------
    # 3. Determine the current historical level state.
    # ---------------------------------------------

    has_post_confirmation_data = (
        confirmation_index < len(candles) - 1
    )

    if confirmed_break is not None:

        status = "BROKEN"

    elif not has_post_confirmation_data:

        status = "AWAITING_POST_CONFIRMATION_DATA"

    elif not touches:

        status = "UNTESTED"

    else:

        status = "ACTIVE"

    if (
        pending_start is not None
        and confirmed_break is None
    ):

        pending_break = {
            "first_close_beyond_index": pending_start,
            "first_close_beyond_timestamp": (
                candles[pending_start].timestamp
            ),
            "consecutive_closes": pending_count,
            "required_closes": break_confirmation_bars,
        }

    return {
        "status": status,
        "touch_count": len(touches),
        "touches": touches,
        "confirmed_break": confirmed_break,
        "pending_break": pending_break,
        "last_touch_index": last_touch_index,
    }


# =========================================================
# SERIALIZATION
# =========================================================

def _serialize_level(
    level: Mapping,
    history: Mapping,
    event_limit: int,
) -> dict:
    """Convert one level into a JSON-compatible dictionary."""

    all_touches = history["touches"]

    return {
        "level_id": level["level_id"],
        "role": level["role"],
        "price": float(level["price"]),

        "zone": {
            "lower": float(level["lower_bound"]),
            "upper": float(level["upper_bound"]),
            "absolute_tolerance": (
                float(level["upper_bound"])
                - float(level["price"])
            ),
        },

        "formation": {
            "pivot_count": int(level["pivot_count"]),
            "pivot_indices": list(
                level["pivot_indices"]
            ),
            "pivot_prices": list(
                level["pivot_prices"]
            ),
            "confirmed_at_index": int(
                level["confirmed_at"]
            ),
        },

        "historical_interaction": {
            "touch_count": int(
                history["touch_count"]
            ),
            "recent_touches": all_touches[-event_limit:],
            "touches_truncated": (
                len(all_touches) > event_limit
            ),
            "last_touch_index": (
                history["last_touch_index"]
            ),
        },

        "status": history["status"],

        "confirmed_break": history[
            "confirmed_break"
        ],

        "pending_break": history[
            "pending_break"
        ],
    }


# =========================================================
# NEAREST LEVEL CONTEXT
# =========================================================

def _nearest_levels(
    levels: Sequence[dict],
    latest_close: float,
) -> dict:
    """
    Find the nearest unbroken historical support below
    and resistance above the latest closing price.
    """

    eligible = [
        item
        for item in levels
        if item["status"] in {
            "ACTIVE",
            "UNTESTED",
            "AWAITING_POST_CONFIRMATION_DATA",
        }
    ]

    supports = [
        item
        for item in eligible
        if (
            item["role"] == "SUPPORT"
            and item["price"] <= latest_close
        )
    ]

    resistances = [
        item
        for item in eligible
        if (
            item["role"] == "RESISTANCE"
            and item["price"] >= latest_close
        )
    ]

    nearest_support = (
        max(
            supports,
            key=lambda item: item["price"],
        )
        if supports
        else None
    )

    nearest_resistance = (
        min(
            resistances,
            key=lambda item: item["price"],
        )
        if resistances
        else None
    )

    def summary(item):
        if item is None:
            return None

        return {
            "level_id": item["level_id"],
            "price": item["price"],
            "distance_from_latest_close": round(
                abs(latest_close - item["price"]),
                8,
            ),
            "status": item["status"],
        }

    return {
        "latest_close": float(latest_close),
        "nearest_support": summary(
            nearest_support
        ),
        "nearest_resistance": summary(
            nearest_resistance
        ),
    }


# =========================================================
# MAIN SUPPORT AND RESISTANCE ENGINE
# =========================================================

def analyse_support_resistance(
    candles: Sequence[Candle],
    tolerance: float,
    left: int = 2,
    right: int = 2,
    minimum_touches: int = 2,
    break_confirmation_bars: int = 2,
    minimum_bars_between_touches: int = 3,
    event_limit: int = 100,
) -> dict:
    """
    Run historical support and resistance analysis.

    Args:
        candles:
            Chronological OHLCV candles for one instrument
            and timeframe.

        tolerance:
            Absolute price tolerance used both for pivot
            clustering and the level's surrounding zone.
            Configure this for the instrument and timeframe.

        left:
            Candles required to the left of each pivot.

        right:
            Candles required to confirm each pivot.

        minimum_touches:
            Minimum confirmed pivots required to establish
            a level.

        break_confirmation_bars:
            Consecutive closes beyond the outer zone boundary
            required to classify a historical level as broken.

        minimum_bars_between_touches:
            Minimum separation between recorded touch events.

        event_limit:
            Maximum recent touch events returned per level.

    Returns:
        A JSON-compatible historical analysis report.
    """

    # -----------------------------------------------------
    # 1. Validate input data
    # -----------------------------------------------------

    data = _validate_candles(candles)

    tolerance = _finite_number(
        "tolerance",
        tolerance,
    )

    left = _positive_integer(
        "left",
        left,
    )

    right = _positive_integer(
        "right",
        right,
    )

    minimum_touches = _positive_integer(
        "minimum_touches",
        minimum_touches,
    )

    break_confirmation_bars = _positive_integer(
        "break_confirmation_bars",
        break_confirmation_bars,
    )

    minimum_bars_between_touches = _positive_integer(
        "minimum_bars_between_touches",
        minimum_bars_between_touches,
    )

    event_limit = _positive_integer(
        "event_limit",
        event_limit,
    )

    if minimum_touches < 2:
        raise ValueError(
            "minimum_touches must be at least 2"
        )

    # -----------------------------------------------------
    # 2. Identify confirmed pivot clusters
    # -----------------------------------------------------

    levels = _build_levels(
        candles=data,
        tolerance=tolerance,
        left=left,
        right=right,
        minimum_touches=minimum_touches,
    )

    # -----------------------------------------------------
    # 3. Track each level's historical interactions
    # -----------------------------------------------------

    analysed_levels = []

    all_breaks = []

    for level in levels:

        history = _analyse_level_history(
            candles=data,
            level=level,
            break_confirmation_bars=(
                break_confirmation_bars
            ),
            minimum_bars_between_touches=(
                minimum_bars_between_touches
            ),
        )

        serialised = _serialize_level(
            level=level,
            history=history,
            event_limit=event_limit,
        )

        analysed_levels.append(serialised)

        if history["confirmed_break"] is not None:
            all_breaks.append(
                history["confirmed_break"]
            )

    # -----------------------------------------------------
    # 4. Separate support and resistance levels
    # -----------------------------------------------------

    support_levels = [
        level
        for level in analysed_levels
        if level["role"] == "SUPPORT"
    ]

    resistance_levels = [
        level
        for level in analysed_levels
        if level["role"] == "RESISTANCE"
    ]

    # -----------------------------------------------------
    # 5. Summarise level states
    # -----------------------------------------------------

    status_counts = {
        "ACTIVE": 0,
        "UNTESTED": 0,
        "BROKEN": 0,
        "AWAITING_POST_CONFIRMATION_DATA": 0,
    }

    for level in analysed_levels:

        status = level["status"]

        status_counts[status] = (
            status_counts.get(status, 0) + 1
        )

    total_touch_events = sum(
        level["historical_interaction"]["touch_count"]
        for level in analysed_levels
    )

    # -----------------------------------------------------
    # 6. Determine nearest historical levels
    # -----------------------------------------------------

    latest = data[-1]

    nearest = _nearest_levels(
        levels=analysed_levels,
        latest_close=float(latest.close),
    )

    # -----------------------------------------------------
    # 7. Sort historical break events
    # -----------------------------------------------------

    all_breaks.sort(
        key=lambda event: event["confirmation_index"]
    )

    # -----------------------------------------------------
    # 8. Construct diagnostics
    # -----------------------------------------------------

    warnings = []

    if not support_levels:
        warnings.append(
            "No qualifying historical support clusters detected."
        )

    if not resistance_levels:
        warnings.append(
            "No qualifying historical resistance clusters detected."
        )

    if not all_breaks:
        warnings.append(
            "No confirmed historical level breaks detected."
        )

    if tolerance == 0:
        warnings.append(
            "Zero tolerance requires exact pivot-price clustering "
            "and produces zero-width level zones."
        )

    if len(data) <= left + right:
        warnings.append(
            "The supplied history is too short to establish "
            "many confirmed pivots."
        )

    # -----------------------------------------------------
    # 9. Return complete report
    # -----------------------------------------------------

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,

        "scope": "HISTORICAL_ANALYSIS_ONLY",
        "live_execution": False,

        "instrument": {
            "symbol": latest.symbol.strip().upper(),
            "timeframe": latest.timeframe.strip().upper(),
            "candle_count": len(data),
            "first_timestamp": data[0].timestamp,
            "latest_timestamp": latest.timestamp,
            "latest_close": float(latest.close),
        },

        "summary": {
            "total_levels": len(analysed_levels),
            "support_levels": len(support_levels),
            "resistance_levels": len(resistance_levels),
            "total_touch_events": total_touch_events,
            "total_confirmed_breaks": len(all_breaks),
            "status_counts": status_counts,
        },

        "nearest_levels": nearest,

        "support_levels": support_levels,

        "resistance_levels": resistance_levels,

        "historical_breaks": {
            "total": len(all_breaks),
            "recent": all_breaks[-event_limit:],
            "events_truncated": (
                len(all_breaks) > event_limit
            ),
        },

        "configuration": {
            "tolerance": tolerance,
            "left": left,
            "right": right,
            "minimum_touches": minimum_touches,
            "break_confirmation_bars": (
                break_confirmation_bars
            ),
            "minimum_bars_between_touches": (
                minimum_bars_between_touches
            ),
            "event_limit": event_limit,
        },

        "diagnostics": {
            "status": (
                "READY"
                if analysed_levels
                else "NO_QUALIFYING_LEVELS"
            ),
            "input_validation": "PASSED",
            "confirmed_pivot_clusters": len(
                analysed_levels
            ),
            "warnings": warnings,
            "limitations": [
                (
                    "Level formation uses confirmed pivots. "
                    "A pivot is unavailable until its right-side "
                    "confirmation candles have passed."
                ),
                (
                    "The tolerance is an absolute price distance "
                    "and must be configured for the instrument."
                ),
                (
                    "Consecutive closes beyond a zone are a "
                    "historical classification, not proof that "
                    "a market regime has permanently changed."
                ),
                (
                    "The final supplied candle is not independently "
                    "verified as closed."
                ),
                (
                    "Historical level states are evaluated through "
                    "the final supplied candle. For point-in-time "
                    "simulation, analyse successive candle prefixes."
                ),
                (
                    "A historical support or resistance level "
                    "does not imply a future price reaction."
                ),
            ],
            "no_trade_instruction": True,
        },

        "methodology": {
            "pivot_source": (
                "Confirmed swing highs and lows"
            ),
            "clustering": (
                "Price-sorted, anchored absolute-tolerance clusters"
            ),
            "level_price": (
                "Median price of the qualifying pivot cluster"
            ),
            "support_source": (
                "Clusters of confirmed swing lows"
            ),
            "resistance_source": (
                "Clusters of confirmed swing highs"
            ),
            "break_definition": (
                "Required consecutive candle closes beyond "
                "the outer boundary of the historical level zone"
            ),
            "touch_definition": (
                "Candle high-low range intersects the historical zone, "
                "subject to the configured touch-separation interval"
            ),
        },

        "interpretation": (
            "This report describes historical support and resistance "
            "structures, price interactions and confirmed closes "
            "beyond identified zones. It does not forecast prices, "
            "estimate probabilities or provide trading instructions."
        ),
    }


# American-English alias.
analyze_support_resistance = analyse_support_resistance