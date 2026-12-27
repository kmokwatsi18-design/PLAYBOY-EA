"""
PLAYBOY EA - Volume and Market Participation Engine
Version: 1.0.0

Historical volume analysis:
- Relative volume
- Volume moving averages
- Volume spikes
- Quiet-volume periods
- Up/down volume distribution
- Price-volume relationship
- Data quality diagnostics

Forex volume is generally tick volume, not consolidated
central-market traded volume.

Historical analysis only. No trade instructions.
"""

from collections.abc import Sequence
from math import isfinite
from numbers import Real

from .market_data import Candle, validate_candles


ENGINE_NAME = "PLAYBOY EA VOLUME ANALYSIS ENGINE"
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
            f"{name} must be finite and at least {minimum}"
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
# STATISTICAL HELPERS
# =========================================================

def _mean(values: Sequence[float]) -> float | None:

    if not values:
        return None

    return sum(values) / len(values)


def _standard_deviation(
    values: Sequence[float],
) -> float | None:

    if len(values) < 2:
        return None

    average = _mean(values)

    variance = sum(
        (value - average) ** 2
        for value in values
    ) / len(values)

    return variance ** 0.5


def _safe_ratio(
    numerator: float,
    denominator: float,
) -> float | None:

    if denominator <= 0:
        return None

    return numerator / denominator


def _round(value, decimals=6):

    if value is None:
        return None

    return round(float(value), decimals)


# =========================================================
# VOLUME MOVING AVERAGES
# =========================================================

def _calculate_volume_averages(
    volumes: Sequence[float],
    period: int,
) -> list[float | None]:

    result = [None] * len(volumes)

    for index in range(period - 1, len(volumes)):

        window = volumes[
            index - period + 1:index + 1
        ]

        result[index] = (
            sum(window) / period
        )

    return result


# =========================================================
# RELATIVE VOLUME
# =========================================================

def _calculate_relative_volume(
    volumes: Sequence[float],
    period: int,
) -> list[float | None]:

    result = [None] * len(volumes)

    for index in range(period, len(volumes)):

        baseline = volumes[
            index - period:index
        ]

        average = _mean(baseline)

        result[index] = _safe_ratio(
            volumes[index],
            average,
        )

    return result


# =========================================================
# VOLUME DISTRIBUTION
# =========================================================

def _classify_price_direction(
    previous_close: float | None,
    current_close: float,
) -> str:

    if previous_close is None:
        return "UNAVAILABLE"

    if current_close > previous_close:
        return "UP"

    if current_close < previous_close:
        return "DOWN"

    return "UNCHANGED"


def _build_volume_distribution(
    candles: Sequence[Candle],
) -> dict:

    up_volume = 0.0
    down_volume = 0.0
    unchanged_volume = 0.0

    up_count = 0
    down_count = 0
    unchanged_count = 0

    for index in range(1, len(candles)):

        candle = candles[index]
        previous = candles[index - 1]

        direction = _classify_price_direction(
            previous.close,
            candle.close,
        )

        if direction == "UP":

            up_volume += candle.volume
            up_count += 1

        elif direction == "DOWN":

            down_volume += candle.volume
            down_count += 1

        else:

            unchanged_volume += candle.volume
            unchanged_count += 1

    total = (
        up_volume
        + down_volume
        + unchanged_volume
    )

    return {
        "up_volume": up_volume,
        "down_volume": down_volume,
        "unchanged_volume": unchanged_volume,
        "total_classified_volume": total,

        "up_volume_share": _safe_ratio(
            up_volume,
            total,
        ),

        "down_volume_share": _safe_ratio(
            down_volume,
            total,
        ),

        "unchanged_volume_share": _safe_ratio(
            unchanged_volume,
            total,
        ),

        "up_candle_count": up_count,
        "down_candle_count": down_count,
        "unchanged_candle_count": unchanged_count,

        "method": (
            "Volume is classified using the change in closing "
            "price from the previous candle."
        ),
    }


# =========================================================
# VOLUME EVENT CLASSIFICATION
# =========================================================

def _classify_volume_events(
    candles: Sequence[Candle],
    relative_volume: Sequence[float | None],
    spike_threshold: float,
    quiet_threshold: float,
    event_limit: int,
) -> list[dict]:

    events = []

    for index, ratio in enumerate(relative_volume):

        if ratio is None:
            continue

        if ratio >= spike_threshold:

            classification = "VOLUME_SPIKE"

        elif ratio <= quiet_threshold:

            classification = "QUIET_VOLUME"

        else:
            continue

        candle = candles[index]

        events.append({
            "index": index,
            "timestamp": candle.timestamp,
            "classification": classification,
            "volume": float(candle.volume),
            "relative_volume": _round(ratio),
            "close": float(candle.close),
        })

    return events[-event_limit:]


# =========================================================
# PRICE-VOLUME RELATIONSHIP
# =========================================================

def _analyse_price_volume_relationship(
    candles: Sequence[Candle],
    relative_volume: Sequence[float | None],
    lookback: int,
) -> dict:

    start = max(
        1,
        len(candles) - lookback,
    )

    observations = []

    for index in range(start, len(candles)):

        current = candles[index]
        previous = candles[index - 1]

        change = (
            current.close - previous.close
        )

        ratio = relative_volume[index]

        observations.append({
            "index": index,
            "price_change": change,
            "relative_volume": ratio,
            "direction": (
                "UP"
                if change > 0
                else "DOWN"
                if change < 0
                else "UNCHANGED"
            ),
        })

    valid = [
        item
        for item in observations
        if item["relative_volume"] is not None
    ]

    positive_change = [
        item
        for item in valid
        if item["price_change"] > 0
    ]

    negative_change = [
        item
        for item in valid
        if item["price_change"] < 0
    ]

    unchanged = [
        item
        for item in valid
        if item["price_change"] == 0
    ]

    average_up_volume = _mean([
        item["relative_volume"]
        for item in positive_change
    ])

    average_down_volume = _mean([
        item["relative_volume"]
        for item in negative_change
    ])

    return {
        "lookback": lookback,
        "valid_observations": len(valid),

        "upward_price_observations": len(
            positive_change
        ),

        "downward_price_observations": len(
            negative_change
        ),

        "unchanged_price_observations": len(
            unchanged
        ),

        "average_relative_volume_on_up_closes": (
            _round(average_up_volume)
        ),

        "average_relative_volume_on_down_closes": (
            _round(average_down_volume)
        ),

        "interpretation": (
            "This compares historical volume with price direction. "
            "It does not establish buying intent, selling intent "
            "or institutional participation."
        ),
    }


# =========================================================
# MAIN VOLUME ANALYSIS ENGINE
# =========================================================

def analyse_volume(
    candles: Sequence[Candle],
    period: int = 20,
    spike_threshold: float = 2.0,
    quiet_threshold: float = 0.5,
    lookback: int = 100,
    event_limit: int = 100,
) -> dict:

    # -----------------------------------------------------
    # 1. Validate configuration
    # -----------------------------------------------------

    data = _validate_candles(candles)

    period = _positive_integer(
        "period",
        period,
    )

    lookback = _positive_integer(
        "lookback",
        lookback,
    )

    event_limit = _positive_integer(
        "event_limit",
        event_limit,
    )

    spike_threshold = _finite_number(
        "spike_threshold",
        spike_threshold,
    )

    quiet_threshold = _finite_number(
        "quiet_threshold",
        quiet_threshold,
    )

    if spike_threshold <= 1:

        raise ValueError(
            "spike_threshold must be greater than 1"
        )

    if not 0 < quiet_threshold < 1:

        raise ValueError(
            "quiet_threshold must be between 0 and 1"
        )

    if quiet_threshold >= spike_threshold:

        raise ValueError(
            "quiet_threshold must be below spike_threshold"
        )

    # -----------------------------------------------------
    # 2. Extract historical volume
    # -----------------------------------------------------

    volumes = [
        float(candle.volume)
        for candle in data
    ]

    positive_volume_count = sum(
        volume > 0
        for volume in volumes
    )

    zero_volume_count = (
        len(volumes) - positive_volume_count
    )

    # -----------------------------------------------------
    # 3. Calculate moving averages
    # -----------------------------------------------------

    volume_sma = _calculate_volume_averages(
        volumes,
        period,
    )

    relative_volume = _calculate_relative_volume(
        volumes,
        period,
    )

    latest = data[-1]

    latest_sma = (
        volume_sma[-1]
        if volume_sma
        else None
    )

    latest_relative_volume = (
        relative_volume[-1]
        if relative_volume
        else None
    )

    # -----------------------------------------------------
    # 4. Historical distribution
    # -----------------------------------------------------

    distribution = _build_volume_distribution(
        data
    )

    # -----------------------------------------------------
    # 5. Volume events
    # -----------------------------------------------------

    events = _classify_volume_events(
        candles=data,
        relative_volume=relative_volume,
        spike_threshold=spike_threshold,
        quiet_threshold=quiet_threshold,
        event_limit=event_limit,
    )

    spike_count = sum(
        event["classification"] == "VOLUME_SPIKE"
        for event in events
    )

    quiet_count = sum(
        event["classification"] == "QUIET_VOLUME"
        for event in events
    )

    # -----------------------------------------------------
    # 6. Price-volume relationship
    # -----------------------------------------------------

    relationship = _analyse_price_volume_relationship(
        candles=data,
        relative_volume=relative_volume,
        lookback=lookback,
    )

    # -----------------------------------------------------
    # 7. Historical volatility of volume
    # -----------------------------------------------------

    recent_volumes = volumes[-lookback:]

    volume_average = _mean(
        recent_volumes
    )

    volume_deviation = _standard_deviation(
        recent_volumes
    )

    volume_coefficient = (
        _safe_ratio(
            volume_deviation,
            volume_average,
        )
        if volume_average is not None
        else None
    )

    # -----------------------------------------------------
    # 8. Build diagnostics
    # -----------------------------------------------------

    warnings = []

    if positive_volume_count == 0:

        warnings.append(
            "All supplied candles have zero volume."
        )

    if zero_volume_count > 0:

        warnings.append(
            "Zero-volume candles were detected."
        )

    if len(data) <= period:

        warnings.append(
            "Insufficient history for a latest relative-volume value."
        )

    if latest_sma is None:

        warnings.append(
            "Volume moving average is unavailable."
        )

    if latest_relative_volume is None:

        warnings.append(
            "Latest relative volume is unavailable."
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

        "latest_volume": {
            "volume": float(latest.volume),
            "volume_sma": _round(latest_sma),
            "relative_volume": _round(
                latest_relative_volume
            ),
            "classification": (
                "UNAVAILABLE"
                if latest_relative_volume is None
                else "VOLUME_SPIKE"
                if latest_relative_volume >= spike_threshold
                else "QUIET_VOLUME"
                if latest_relative_volume <= quiet_threshold
                else "NORMAL_VOLUME"
            ),
        },

        "volume_distribution": distribution,

        "price_volume_relationship": relationship,

        "volume_statistics": {
            "lookback": min(
                lookback,
                len(recent_volumes),
            ),

            "average_volume": _round(
                volume_average
            ),

            "standard_deviation": _round(
                volume_deviation
            ),

            "coefficient_of_variation": _round(
                volume_coefficient
            ),

            "positive_volume_candles": (
                positive_volume_count
            ),

            "zero_volume_candles": (
                zero_volume_count
            ),
        },

        "historical_events": {
            "returned": len(events),
            "volume_spikes": spike_count,
            "quiet_volume_periods": quiet_count,
            "items": events,
        },

        "configuration": {
            "period": period,
            "spike_threshold": spike_threshold,
            "quiet_threshold": quiet_threshold,
            "lookback": lookback,
            "event_limit": event_limit,
        },

        "diagnostics": {
            "status": (
                "READY"
                if latest_relative_volume is not None
                else "LIMITED_HISTORY"
            ),

            "input_validation": "PASSED",

            "volume_data_available": (
                positive_volume_count > 0
            ),

            "warnings": warnings,

            "limitations": [
                (
                    "Forex volume is generally broker-specific "
                    "tick volume rather than consolidated traded volume."
                ),
                (
                    "Volume does not independently identify "
                    "institutional buying or selling."
                ),
                (
                    "Relative volume uses preceding candles "
                    "as its baseline."
                ),
                (
                    "The final supplied candle is not independently "
                    "verified as closed."
                ),
                (
                    "Results depend on the source and quality "
                    "of historical volume data."
                ),
            ],

            "no_trade_instruction": True,
        },

        "methodology": {
            "volume_average": (
                "Simple moving average of candle volume."
            ),

            "relative_volume": (
                "Current candle volume divided by the average "
                "volume of the preceding period."
            ),

            "up_down_classification": (
                "Comparison of consecutive candle closing prices."
            ),

            "volume_spike": (
                "Relative volume at or above the configured threshold."
            ),

            "quiet_volume": (
                "Relative volume at or below the configured threshold."
            ),
        },

        "interpretation": (
            "This report measures historical volume distribution, "
            "relative activity and price-volume relationships. "
            "It does not forecast prices or provide trading instructions."
        ),
    }


# American-English alias.
analyze_volume = analyse_volume