"""PLAYBOY EA - Fibonacci Historical Structure Engine.

This module calculates Fibonacci retracement and measured-move extension
levels from confirmed historical swing pivots. It is an analytical component
only: it does not generate trade instructions, connect to brokers, or execute
orders.

All pivot information is reported with the candle index at which the pivot
became confirmable. A pivot at index ``p`` using ``right`` confirmation bars
is only known at index ``p + right``. This distinction is essential when
replaying historical data without look-ahead bias.
"""

from math import isfinite
from typing import Mapping, Sequence

from .liquidity import find_confirmed_pivots
from .market_data import Candle, validate_candles


ENGINE_VERSION = "1.0.0"

DEFAULT_RETRACEMENT_RATIOS = (
    0.0,
    0.236,
    0.382,
    0.5,
    0.618,
    0.705,
    0.786,
    1.0,
)

DEFAULT_EXTENSION_RATIOS = (
    1.272,
    1.618,
    2.0,
    2.618,
)


_RATIO_LABELS = {
    0.0: "0.0%",
    0.236: "23.6%",
    0.382: "38.2%",
    0.5: "50.0%",
    0.618: "61.8%",
    0.705: "70.5%",
    0.786: "78.6%",
    1.0: "100.0%",
    1.272: "127.2%",
    1.618: "161.8%",
    2.0: "200.0%",
    2.618: "261.8%",
}


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonnegative_number(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite non-negative number")
    return float(value)


def _normalise_ratios(
    ratios: Sequence[float],
    name: str,
    minimum: float,
    maximum: float | None = None,
) -> list[float]:
    if isinstance(ratios, (str, bytes)) or not isinstance(ratios, Sequence):
        raise ValueError(f"{name} must be a sequence of numeric ratios")

    if not ratios:
        raise ValueError(f"{name} cannot be empty")

    normalised = []

    for value in ratios:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
        ):
            raise ValueError(f"Every {name} value must be finite")

        ratio = float(value)

        if ratio < minimum:
            raise ValueError(f"Every {name} value must be >= {minimum}")

        if maximum is not None and ratio > maximum:
            raise ValueError(f"Every {name} value must be <= {maximum}")

        normalised.append(ratio)

    if len(normalised) != len(set(normalised)):
        raise ValueError(f"{name} cannot contain duplicate ratios")

    return sorted(normalised)


def _normalise_reference_levels(
    reference_levels: Mapping[str, float] | None,
) -> dict[str, float]:
    if reference_levels is None:
        return {}

    if not isinstance(reference_levels, Mapping):
        raise ValueError("reference_levels must be a mapping")

    result = {}

    for name, price in reference_levels.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Every reference level needs a non-empty name")

        if (
            isinstance(price, bool)
            or not isinstance(price, (int, float))
            or not isfinite(price)
            or price <= 0
        ):
            raise ValueError(
                f"Reference level {name!r} must be a finite positive price"
            )

        normalised_name = name.strip()

        if normalised_name in result:
            raise ValueError(
                f"Duplicate reference level name: {normalised_name}"
            )

        result[normalised_name] = float(price)

    return result


def _pivot_confirmation_index(pivot_index: int, right: int) -> int:
    return pivot_index + right


def _compress_confirmed_pivots(pivots, right: int, last_index: int) -> list[dict]:
    """Remove ambiguous same-candle pivots and compress repeated directions."""
    by_index = {}

    for pivot in pivots:
        confirmation_index = _pivot_confirmation_index(pivot.index, right)

        if confirmation_index > last_index:
            continue

        by_index.setdefault(pivot.index, []).append(pivot)

    ordered = []

    for pivot_index in sorted(by_index):
        same_bar = by_index[pivot_index]

        # A candle that is simultaneously classified as a strict swing high
        # and swing low is ambiguous for chronological leg construction.
        if len(same_bar) != 1:
            continue

        pivot = same_bar[0]
        ordered.append({
            "index": pivot.index,
            "kind": pivot.kind,
            "price": float(pivot.price),
            "confirmation_index": pivot_index + right,
        })

    compressed = []

    for pivot in ordered:
        if compressed and compressed[-1]["kind"] == pivot["kind"]:
            previous = compressed[-1]
            more_extreme = (
                pivot["price"] > previous["price"]
                if pivot["kind"] == "HIGH"
                else pivot["price"] < previous["price"]
            )

            if more_extreme:
                compressed[-1] = pivot
        else:
            compressed.append(pivot)

    return compressed


def _build_leg(first: dict, second: dict, candles: Sequence[Candle]) -> dict | None:
    """Build a chronological low-to-high or high-to-low impulse leg."""
    if first["kind"] == "LOW" and second["kind"] == "HIGH":
        direction = "BULLISH"
        low_pivot = first
        high_pivot = second
    elif first["kind"] == "HIGH" and second["kind"] == "LOW":
        direction = "BEARISH"
        high_pivot = first
        low_pivot = second
    else:
        return None

    low_price = low_pivot["price"]
    high_price = high_pivot["price"]
    price_range = high_price - low_price

    if price_range <= 0:
        return None

    first_index = first["index"]
    second_index = second["index"]

    return {
        "direction": direction,
        "start_index": first_index,
        "end_index": second_index,
        "start_type": first["kind"],
        "end_type": second["kind"],
        "start_price": first["price"],
        "end_price": second["price"],
        "start_timestamp": candles[first_index].timestamp,
        "end_timestamp": candles[second_index].timestamp,
        "start_confirmation_index": first["confirmation_index"],
        "end_confirmation_index": second["confirmation_index"],
        "start_confirmation_timestamp": candles[
            first["confirmation_index"]
        ].timestamp,
        "end_confirmation_timestamp": candles[
            second["confirmation_index"]
        ].timestamp,
        "low": low_price,
        "high": high_price,
        "range": price_range,
    }


def _ratio_label(ratio: float) -> str:
    known = _RATIO_LABELS.get(ratio)
    if known is not None:
        return known
    return f"{ratio * 100:.3f}%"


def _build_retracement_levels(leg: dict, ratios: Sequence[float]) -> list[dict]:
    levels = []

    for ratio in ratios:
        if leg["direction"] == "BULLISH":
            price = leg["high"] - leg["range"] * ratio
        else:
            price = leg["low"] + leg["range"] * ratio

        levels.append({
            "ratio": ratio,
            "label": _ratio_label(ratio),
            "price": price,
            "formula": (
                "high_minus_range_times_ratio"
                if leg["direction"] == "BULLISH"
                else "low_plus_range_times_ratio"
            ),
        })

    return levels


def _build_extension_levels(leg: dict, ratios: Sequence[float]) -> list[dict]:
    """Calculate measured-move extensions projected from impulse origin."""
    levels = []

    for ratio in ratios:
        if leg["direction"] == "BULLISH":
            price = leg["low"] + leg["range"] * ratio
        else:
            price = leg["high"] - leg["range"] * ratio

        levels.append({
            "ratio": ratio,
            "label": _ratio_label(ratio),
            "price": price,
            "formula": (
                "low_plus_range_times_ratio"
                if leg["direction"] == "BULLISH"
                else "high_minus_range_times_ratio"
            ),
            "extension_basis": "IMPULSE_ORIGIN",
        })

    return levels


def _current_price_context(leg: dict, latest_close: float) -> dict:
    position_percent = (
        (latest_close - leg["low"]) / leg["range"]
    ) * 100.0

    if latest_close > leg["high"]:
        location = "ABOVE_IMPULSE_RANGE"
    elif latest_close < leg["low"]:
        location = "BELOW_IMPULSE_RANGE"
    else:
        location = "WITHIN_IMPULSE_RANGE"

    return {
        "latest_close": latest_close,
        "location": location,
        "position_percent_from_low": position_percent,
        "distance_from_low": latest_close - leg["low"],
        "distance_from_high": latest_close - leg["high"],
        "interpretation": (
            "Descriptive location relative to the selected historical swing; "
            "not a directional forecast."
        ),
    }


def _pivot_confluence(
    level_price: float,
    pivots: Sequence[dict],
    excluded_indices: set[int],
    tolerance: float,
    candles: Sequence[Candle],
) -> list[dict]:
    matches = []

    for pivot in pivots:
        if pivot["index"] in excluded_indices:
            continue

        distance = abs(pivot["price"] - level_price)

        if distance <= tolerance:
            matches.append({
                "pivot_index": pivot["index"],
                "pivot_timestamp": candles[pivot["index"]].timestamp,
                "confirmation_index": pivot["confirmation_index"],
                "kind": pivot["kind"],
                "price": pivot["price"],
                "distance": distance,
            })

    return matches


def _add_confluence(
    levels: Sequence[dict],
    pivots: Sequence[dict],
    excluded_indices: set[int],
    tolerance: float,
    candles: Sequence[Candle],
) -> list[dict]:
    enriched = []

    for level in levels:
        matches = _pivot_confluence(
            level_price=level["price"],
            pivots=pivots,
            excluded_indices=excluded_indices,
            tolerance=tolerance,
            candles=candles,
        )

        enriched.append({
            **level,
            "historical_pivot_confluence_count": len(matches),
            "historical_pivot_confluences": matches,
        })

    return enriched


def _reference_level_confluence(
    reference_levels: Mapping[str, float],
    fib_levels: Sequence[dict],
    tolerance: float,
) -> list[dict]:
    results = []

    for reference_name, reference_price in reference_levels.items():
        matches = []

        for fib_level in fib_levels:
            distance = abs(reference_price - fib_level["price"])

            if distance <= tolerance:
                matches.append({
                    "type": fib_level["type"],
                    "ratio": fib_level["ratio"],
                    "label": fib_level["label"],
                    "price": fib_level["price"],
                    "distance": distance,
                })

        results.append({
            "reference_name": reference_name,
            "reference_price": reference_price,
            "tolerance": tolerance,
            "confluence_count": len(matches),
            "matches": matches,
        })

    return results


def analyse_fibonacci(
    candles: Sequence[Candle],
    left: int = 2,
    right: int = 2,
    retracement_ratios: Sequence[float] = DEFAULT_RETRACEMENT_RATIOS,
    extension_ratios: Sequence[float] = DEFAULT_EXTENSION_RATIOS,
    confluence_tolerance: float = 0.0,
    reference_levels: Mapping[str, float] | None = None,
    history_limit: int = 20,
) -> dict:
    """Analyse the latest confirmed Fibonacci swing and historical confluence.

    Args:
        candles: Chronological candles for one symbol and timeframe.
        left: Number of candles required before a swing pivot.
        right: Number of candles required after a swing pivot for confirmation.
        retracement_ratios: Ratios from 0 through 1, inclusive.
        extension_ratios: Ratios strictly greater than 1. Extensions are
            measured from the impulse origin, not a third pullback point.
        confluence_tolerance: Absolute price distance for matching historical
            pivots and supplied reference levels. Set per instrument; zero
            means exact-price matches only.
        reference_levels: Optional named historical levels, such as externally
            calculated prior-session or prior-period prices.
        history_limit: Maximum number of recent alternating swing legs listed.

    Notes:
        - Only pivots confirmed by the last supplied candle are used.
        - Pivot timestamps refer to the pivot candle; confirmation timestamps
          identify when the pivot became available to an analysis process.
        - Ratios are descriptive mathematical levels, not trade instructions.
    """
    if not isinstance(candles, Sequence) or isinstance(candles, (str, bytes)):
        raise ValueError("candles must be a sequence of Candle objects")

    if not candles:
        raise ValueError("At least one candle is required")

    validate_candles(candles)

    left = _positive_integer(left, "left")
    right = _positive_integer(right, "right")
    history_limit = _positive_integer(history_limit, "history_limit")
    confluence_tolerance = _nonnegative_number(
        confluence_tolerance,
        "confluence_tolerance",
    )

    retracements = _normalise_ratios(
        retracement_ratios,
        "retracement_ratios",
        minimum=0.0,
        maximum=1.0,
    )

    extensions = _normalise_ratios(
        extension_ratios,
        "extension_ratios",
        minimum=1.000000000001,
    )

    references = _normalise_reference_levels(reference_levels)

    raw_pivots = find_confirmed_pivots(
        candles,
        left=left,
        right=right,
    )

    last_index = len(candles) - 1
    pivots = _compress_confirmed_pivots(
        raw_pivots,
        right=right,
        last_index=last_index,
    )

    legs = []

    for index in range(1, len(pivots)):
        leg = _build_leg(pivots[index - 1], pivots[index], candles)

        if leg is not None:
            legs.append(leg)

    latest_leg = legs[-1] if legs else None

    result = {
        "engine": "PLAYBOY EA Fibonacci Historical Structure Engine",
        "version": ENGINE_VERSION,
        "scope": "HISTORICAL_ANALYSIS_ONLY",
        "live_execution": False,
        "instrument": candles[0].symbol.strip().upper(),
        "timeframe": candles[0].timeframe.strip().upper(),
        "data": {
            "candle_count": len(candles),
            "first_candle_timestamp": candles[0].timestamp,
            "last_candle_timestamp": candles[-1].timestamp,
            "chronological_validation": "PASSED",
            "pivot_confirmation_rule": {
                "left_bars": left,
                "right_bars": right,
                "confirmation_index_formula": "pivot_index + right_bars",
            },
        },
        "configuration": {
            "retracement_ratios": retracements,
            "extension_ratios": extensions,
            "extension_basis": "IMPULSE_ORIGIN",
            "confluence_tolerance": confluence_tolerance,
            "history_limit": history_limit,
        },
        "confirmed_pivots": {
            "count": len(pivots),
            "items": [
                {
                    **pivot,
                    "timestamp": candles[pivot["index"]].timestamp,
                    "confirmation_timestamp": candles[
                        pivot["confirmation_index"]
                    ].timestamp,
                }
                for pivot in pivots[-history_limit:]
            ],
        },
        "historical_legs": {
            "count": len(legs),
            "items": legs[-history_limit:],
        },
        "latest_leg": None,
        "diagnostics": {
            "status": (
                "READY"
                if latest_leg is not None
                else "INSUFFICIENT_CONFIRMED_SWINGS"
            ),
            "warnings": [],
            "look_ahead_protection": (
                "Only pivots confirmed within the supplied candle history "
                "are included; each pivot exposes its confirmation index."
            ),
            "no_trade_instruction": True,
        },
        "interpretation": (
            "Fibonacci levels are mathematical references derived from "
            "historical swings. They are not predictions, probabilities, "
            "or instructions to enter a trade."
        ),
    }

    if latest_leg is None:
        result["diagnostics"]["warnings"].append(
            "No confirmed alternating swing pair is available. "
            "More historical candles or different pivot settings may be needed."
        )
        return result

    retracement_levels = _build_retracement_levels(
        latest_leg,
        retracements,
    )

    extension_levels = _build_extension_levels(
        latest_leg,
        extensions,
    )

    excluded_anchor_indices = {
        latest_leg["start_index"],
        latest_leg["end_index"],
    }

    retracement_levels = _add_confluence(
        retracement_levels,
        pivots,
        excluded_anchor_indices,
        confluence_tolerance,
        candles,
    )

    extension_levels = _add_confluence(
        extension_levels,
        pivots,
        excluded_anchor_indices,
        confluence_tolerance,
        candles,
    )

    all_fib_levels = [
        {"type": "RETRACEMENT", **level}
        for level in retracement_levels
    ] + [
        {"type": "EXTENSION", **level}
        for level in extension_levels
    ]

    latest_close = candles[-1].close
    nearest = min(
        all_fib_levels,
        key=lambda level: abs(latest_close - level["price"]),
    ) if all_fib_levels else None

    current_context = _current_price_context(
        latest_leg,
        latest_close,
    )

    current_context["nearest_fibonacci_level"] = (
        {
            "type": nearest["type"],
            "ratio": nearest["ratio"],
            "label": nearest["label"],
            "price": nearest["price"],
            "absolute_distance": abs(latest_close - nearest["price"]),
        }
        if nearest is not None
        else None
    )

    result["latest_leg"] = {
        **latest_leg,
        "retracement_levels": retracement_levels,
        "measured_move_extensions": extension_levels,
        "current_price_context": current_context,
    }

    result["reference_level_confluence"] = _reference_level_confluence(
        references,
        all_fib_levels,
        confluence_tolerance,
    )

    if len(candles) < left + right + 1:
        result["diagnostics"]["warnings"].append(
            "The supplied history is shorter than the minimum window "
            "required for the configured pivot settings."
        )

    return result


# American-English alias.
analyze_fibonacci = analyse_fibonacci