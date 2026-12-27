"""
PLAYBOY EA - Statistical Market Behaviour Engine
Version: 1.0.0

Purpose:
    Measure historical statistical characteristics of market prices.

Features:
    - Logarithmic returns.
    - Return distribution statistics.
    - Realised volatility.
    - Rolling volatility.
    - Return autocorrelation.
    - Maximum historical drawdown.
    - Return percentiles.
    - Historical outlier detection.
    - Data coverage diagnostics.

Engineering:
    - Uses historical candle closes only.
    - Rolling calculations use observations available at that point.
    - Outlier baselines exclude the observation being assessed.
    - No future data is used.
    - No missing prices are fabricated.

Important:
    Statistics describe historical behaviour.
    Historical distributions do not guarantee future distributions.
    No trade recommendations or execution are generated.
"""

from __future__ import annotations

import math

from collections.abc import Sequence
from statistics import mean, median, pstdev
from typing import Any, Dict, List

from backend.core.market_data import Candle, validate_candles


ENGINE_NAME = "PLAYBOY EA Statistical Market Behaviour Engine"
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


def _validate_positive_number(
    value: float,
    name: str,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric.")

    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric.") from None

    if not math.isfinite(number) or number <= 0:
        raise ValueError(
            f"{name} must be finite and greater than zero."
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
# LOG RETURNS
# ---------------------------------------------------------------------

def _calculate_log_returns(
    candles: Sequence[Candle],
) -> List[Dict[str, Any]]:
    """
    Calculate close-to-close logarithmic returns.

    Every return belongs to the later candle in its pair.

    Returns are expressed as decimal values internally.
    """

    results: List[Dict[str, Any]] = []

    for index in range(1, len(candles)):

        previous = float(candles[index - 1].close)
        current = float(candles[index].close)

        if previous <= 0 or current <= 0:
            raise ValueError(
                "Closing prices must be positive."
            )

        value = math.log(current / previous)

        previous_timestamp = _timestamp_string(
            candles[index - 1]
        )

        current_timestamp = _timestamp_string(
            candles[index]
        )

        results.append(
            {
                "index": index,
                "timestamp": current_timestamp,
                "previous_timestamp": previous_timestamp,
                "value": value,
                "elapsed_seconds": None,
            }
        )

    return results


# ---------------------------------------------------------------------
# PERCENTILE CALCULATION
# ---------------------------------------------------------------------

def _percentile(
    values: Sequence[float],
    percentile: float,
) -> float | None:
    """
    Calculate a linearly interpolated percentile.

    percentile must be between 0 and 100.
    """

    if not values:
        return None

    if not 0 <= percentile <= 100:
        raise ValueError(
            "Percentile must be between 0 and 100."
        )

    ordered = sorted(values)

    if len(ordered) == 1:
        return ordered[0]

    position = (
        (len(ordered) - 1)
        * percentile
        / 100.0
    )

    lower_index = int(math.floor(position))
    upper_index = int(math.ceil(position))

    if lower_index == upper_index:
        return ordered[lower_index]

    weight = position - lower_index

    return (
        ordered[lower_index] * (1.0 - weight)
        + ordered[upper_index] * weight
    )


# ---------------------------------------------------------------------
# RETURN DISTRIBUTION
# ---------------------------------------------------------------------

def _calculate_distribution(
    returns: Sequence[float],
) -> Dict[str, Any]:

    if not returns:
        return {
            "observations": 0,
            "available": False,
        }

    values = list(returns)

    average = mean(values)
    standard_deviation = pstdev(values)

    centered = [
        value - average
        for value in values
    ]

    if standard_deviation > 0:

        normalized = [
            value / standard_deviation
            for value in centered
        ]

        skewness = mean(
            value ** 3
            for value in normalized
        )

        excess_kurtosis = (
            mean(
                value ** 4
                for value in normalized
            ) - 3.0
        )

    else:
        skewness = None
        excess_kurtosis = None

    positive = sum(
        value > 0
        for value in values
    )

    negative = sum(
        value < 0
        for value in values
    )

    unchanged = sum(
        value == 0
        for value in values
    )

    return {
        "observations": len(values),
        "available": True,

        "mean_return_percent": round(
            average * 100,
            8,
        ),

        "median_return_percent": round(
            median(values) * 100,
            8,
        ),

        "standard_deviation_percent": round(
            standard_deviation * 100,
            8,
        ),

        "minimum_return_percent": round(
            min(values) * 100,
            8,
        ),

        "maximum_return_percent": round(
            max(values) * 100,
            8,
        ),

        "skewness": (
            round(skewness, 8)
            if skewness is not None
            else None
        ),

        "excess_kurtosis": (
            round(excess_kurtosis, 8)
            if excess_kurtosis is not None
            else None
        ),

        "positive_returns": positive,
        "negative_returns": negative,
        "unchanged_returns": unchanged,

        "positive_return_percentage": round(
            positive / len(values) * 100,
            4,
        ),

        "negative_return_percentage": round(
            negative / len(values) * 100,
            4,
        ),

        "percentiles": {
            "p05": round(
                _percentile(values, 5) * 100,
                8,
            ),
            "p25": round(
                _percentile(values, 25) * 100,
                8,
            ),
            "p50": round(
                _percentile(values, 50) * 100,
                8,
            ),
            "p75": round(
                _percentile(values, 75) * 100,
                8,
            ),
            "p95": round(
                _percentile(values, 95) * 100,
                8,
            ),
        },

        "units": "PERCENT_PER_OBSERVED_CANDLE_INTERVAL",
    }


# ---------------------------------------------------------------------
# REALISED VOLATILITY
# ---------------------------------------------------------------------

def _calculate_rolling_volatility(
    returns: Sequence[Dict[str, Any]],
    window: int,
    points_limit: int,
) -> List[Dict[str, Any]]:
    """
    Calculate rolling population standard deviation.

    Each rolling value uses only the current and preceding
    return observations.
    """

    values = [
        item["value"]
        for item in returns
    ]

    results: List[Dict[str, Any]] = []

    if len(values) < window:
        return results

    for end_index in range(
        window - 1,
        len(values),
    ):
        start_index = end_index - window + 1

        sample = values[
            start_index:end_index + 1
        ]

        volatility = pstdev(sample)

        source = returns[end_index]

        results.append(
            {
                "timestamp": source["timestamp"],
                "volatility_percent": round(
                    volatility * 100,
                    8,
                ),
                "window": window,
                "observations": len(sample),
            }
        )

    return results[-points_limit:]


# ---------------------------------------------------------------------
# AUTOCORRELATION
# ---------------------------------------------------------------------

def _calculate_autocorrelation(
    values: Sequence[float],
    lag: int = 1,
) -> float | None:
    """
    Calculate lagged Pearson autocorrelation.

    A result is unavailable when the series is too short
    or has zero variance.
    """

    if lag < 1 or len(values) <= lag + 2:
        return None

    first = list(values[:-lag])
    second = list(values[lag:])

    first_mean = mean(first)
    second_mean = mean(second)

    first_deviations = [
        value - first_mean
        for value in first
    ]

    second_deviations = [
        value - second_mean
        for value in second
    ]

    numerator = sum(
        a * b
        for a, b in zip(
            first_deviations,
            second_deviations,
        )
    )

    first_variance = sum(
        value * value
        for value in first_deviations
    )

    second_variance = sum(
        value * value
        for value in second_deviations
    )

    if first_variance <= 0 or second_variance <= 0:
        return None

    denominator = math.sqrt(
        first_variance * second_variance
    )

    if denominator <= 0:
        return None

    return max(
        -1.0,
        min(1.0, numerator / denominator),
    )


# ---------------------------------------------------------------------
# DRAWDOWN ANALYSIS
# ---------------------------------------------------------------------

def _calculate_drawdown(
    candles: Sequence[Candle],
) -> Dict[str, Any]:
    """
    Calculate historical peak-to-trough drawdown
    from the supplied closing-price sequence.

    This is price-path drawdown, not account equity drawdown.
    """

    if not candles:
        return {
            "available": False,
        }

    peak_price = float(candles[0].close)
    peak_index = 0

    maximum_drawdown = 0.0
    maximum_peak_index = 0
    maximum_trough_index = 0

    for index, candle in enumerate(candles):

        close = float(candle.close)

        if close > peak_price:
            peak_price = close
            peak_index = index

        drawdown = (
            (close - peak_price)
            / peak_price
        ) * 100.0

        if drawdown < maximum_drawdown:
            maximum_drawdown = drawdown
            maximum_peak_index = peak_index
            maximum_trough_index = index

    return {
        "available": True,

        "maximum_drawdown_percent": round(
            maximum_drawdown,
            8,
        ),

        "peak_index": maximum_peak_index,
        "trough_index": maximum_trough_index,

        "peak_timestamp": _timestamp_string(
            candles[maximum_peak_index]
        ),

        "trough_timestamp": _timestamp_string(
            candles[maximum_trough_index]
        ),

        "peak_price": float(
            candles[maximum_peak_index].close
        ),

        "trough_price": float(
            candles[maximum_trough_index].close
        ),

        "measurement": "HISTORICAL_PRICE_PATH",
    }


# ---------------------------------------------------------------------
# CUMULATIVE RETURN
# ---------------------------------------------------------------------

def _calculate_cumulative_return(
    returns: Sequence[float],
) -> Dict[str, Any]:

    if not returns:
        return {
            "available": False,
        }

    cumulative_log_return = sum(returns)

    if cumulative_log_return > 700:
        compounded_return = None

    else:
        compounded_return = (
            math.expm1(cumulative_log_return)
            * 100
        )

    return {
        "available": True,

        "cumulative_log_return_percent": round(
            cumulative_log_return * 100,
            8,
        ),

        "compounded_price_change_percent": (
            round(compounded_return, 8)
            if compounded_return is not None
            else None
        ),

        "measurement": "FIRST_TO_LAST_OBSERVED_CLOSE",
    }


# ---------------------------------------------------------------------
# HISTORICAL OUTLIER DETECTION
# ---------------------------------------------------------------------

def _detect_return_outliers(
    returns: Sequence[Dict[str, Any]],
    baseline_window: int,
    standard_deviation_threshold: float,
    event_limit: int,
) -> Dict[str, Any]:
    """
    Identify observations that differ substantially from
    the preceding return distribution.

    The current observation is never included in its own
    baseline calculation.
    """

    values = [
        item["value"]
        for item in returns
    ]

    events: List[Dict[str, Any]] = []

    total_detected = 0

    for index in range(
        baseline_window,
        len(values),
    ):

        baseline = values[
            index - baseline_window:index
        ]

        baseline_mean = mean(baseline)
        baseline_std = pstdev(baseline)

        if baseline_std <= 0:
            continue

        current_value = values[index]

        z_score = (
            current_value - baseline_mean
        ) / baseline_std

        if abs(z_score) >= standard_deviation_threshold:

            total_detected += 1

            if len(events) < event_limit:
                source = returns[index]

                events.append(
                    {
                        "timestamp": source["timestamp"],
                        "return_percent": round(
                            current_value * 100,
                            8,
                        ),
                        "baseline_mean_percent": round(
                            baseline_mean * 100,
                            8,
                        ),
                        "baseline_standard_deviation_percent": (
                            round(
                                baseline_std * 100,
                                8,
                            )
                        ),
                        "standard_deviation_distance": round(
                            z_score,
                            6,
                        ),
                        "classification": (
                            "POSITIVE_OUTLIER"
                            if z_score > 0
                            else "NEGATIVE_OUTLIER"
                        ),
                        "baseline_observations": baseline_window,
                    }
                )

    return {
        "total_detected": total_detected,
        "events_returned": len(events),
        "events_omitted": total_detected - len(events),
        "events": events,
        "baseline_window": baseline_window,
        "standard_deviation_threshold": (
            standard_deviation_threshold
        ),
    }


# ---------------------------------------------------------------------
# MAIN ENGINE
# ---------------------------------------------------------------------

def analyse_market_statistics(
    candles: Sequence[Candle],
    rolling_window: int = 30,
    rolling_points_limit: int = 150,
    outlier_baseline_window: int = 50,
    outlier_standard_deviation_threshold: float = 3.0,
    event_limit: int = 100,
) -> Dict[str, Any]:
    """
    Analyse historical statistical behaviour of one instrument.

    Parameters:
        candles:
            Chronological Candle objects for one instrument
            and timeframe.

        rolling_window:
            Number of returns per rolling volatility calculation.

        rolling_points_limit:
            Maximum number of recent rolling observations returned.

        outlier_baseline_window:
            Number of preceding returns used for outlier detection.

        outlier_standard_deviation_threshold:
            Minimum absolute standard-deviation distance
            required to identify an outlier.

        event_limit:
            Maximum number of historical outlier events returned.

    Returns:
        A structured statistical report.
    """

    _validate_integer(
        rolling_window,
        "rolling_window",
    )

    _validate_integer(
        rolling_points_limit,
        "rolling_points_limit",
    )

    _validate_integer(
        outlier_baseline_window,
        "outlier_baseline_window",
    )

    _validate_integer(
        event_limit,
        "event_limit",
    )

    outlier_standard_deviation_threshold = (
        _validate_positive_number(
            outlier_standard_deviation_threshold,
            "outlier_standard_deviation_threshold",
        )
    )

    data = _normalise_candles(candles)

    returns_data = _calculate_log_returns(data)

    return_values = [
        item["value"]
        for item in returns_data
    ]

    distribution = _calculate_distribution(
        return_values
    )

    rolling_volatility = _calculate_rolling_volatility(
        returns=returns_data,
        window=rolling_window,
        points_limit=rolling_points_limit,
    )

    drawdown = _calculate_drawdown(data)

    cumulative_return = _calculate_cumulative_return(
        return_values
    )

    autocorrelation = _calculate_autocorrelation(
        return_values,
        lag=1,
    )

    outliers = _detect_return_outliers(
        returns=returns_data,
        baseline_window=outlier_baseline_window,
        standard_deviation_threshold=(
            outlier_standard_deviation_threshold
        ),
        event_limit=event_limit,
    )

    latest_rolling_volatility = (
        rolling_volatility[-1]
        if rolling_volatility
        else None
    )

    if len(return_values) < 3:
        status = "INSUFFICIENT_RETURN_HISTORY"
    elif len(return_values) < rolling_window:
        status = "LIMITED_ROLLING_HISTORY"
    else:
        status = "READY"

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "status": status,

        "instrument": data[0].symbol,
        "timeframe": data[0].timeframe,

        "data_window": {
            "candles_analyzed": len(data),
            "return_observations": len(return_values),
            "first_timestamp": _timestamp_string(data[0]),
            "last_timestamp": _timestamp_string(data[-1]),
        },

        "return_distribution": distribution,

        "volatility": {
            "method": "ROLLING_STANDARD_DEVIATION",
            "measurement": (
                "LOG_RETURN_STANDARD_DEVIATION_PERCENT_PER_INTERVAL"
            ),
            "rolling_window": rolling_window,
            "latest": latest_rolling_volatility,
            "points_returned": len(rolling_volatility),
            "history": rolling_volatility,
        },

        "return_autocorrelation": {
            "method": "PEARSON_AUTOCORRELATION",
            "lag": 1,
            "value": (
                round(autocorrelation, 8)
                if autocorrelation is not None
                else None
            ),
        },

        "historical_drawdown": drawdown,

        "cumulative_return": cumulative_return,

        "outlier_analysis": outliers,

        "configuration": {
            "rolling_window": rolling_window,
            "rolling_points_limit": rolling_points_limit,
            "outlier_baseline_window": outlier_baseline_window,
            "outlier_standard_deviation_threshold": (
                outlier_standard_deviation_threshold
            ),
            "event_limit": event_limit,
        },

        "limitations": [
            "Returns are calculated between consecutive supplied observations.",
            "Missing candles can cause an observation interval to exceed one timeframe.",
            "Volatility is not annualised.",
            "Drawdown measures historical price movement, not account equity.",
            "Statistical outliers are not automatically data errors.",
            "Autocorrelation measures linear dependence at the selected lag.",
            "Skewness and kurtosis are descriptive sample statistics.",
            "Historical distributions can change across market regimes.",
            "This engine does not forecast future prices.",
            "This engine does not generate trade instructions or execute trades.",
        ],
    }


# American spelling compatibility
def analyze_market_statistics(
    candles: Sequence[Candle],
    **kwargs: Any,
) -> Dict[str, Any]:
    return analyse_market_statistics(
        candles,
        **kwargs,
    )