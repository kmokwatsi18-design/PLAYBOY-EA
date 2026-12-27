"""
PLAYBOY EA - Cross-Market Correlation Engine
Version: 1.0.0

Purpose:
    Measure historical relationships between multiple instruments.

Features:
    - Pairwise Pearson return correlation.
    - Rolling correlation.
    - Exact timestamp alignment.
    - Skips non-consecutive source candles.
    - Correlation strength classification.
    - Data coverage diagnostics.
    - Explicit insufficient-data handling.

Engineering:
    - No interpolation of missing prices.
    - No future observations in rolling calculations.
    - Uses log returns rather than raw price levels.
    - Requires matching timeframes.
    - Historical analysis only.

Important:
    Correlation is not causation.
    Correlation does not establish predictive accuracy.
    This engine does not generate trade instructions.
"""

from __future__ import annotations

import math

from collections.abc import Mapping, Sequence
from itertools import combinations
from statistics import mean, pstdev
from typing import Any, Dict, List, Tuple

from backend.core.market_data import Candle, validate_candles


ENGINE_NAME = "PLAYBOY EA Cross-Market Correlation Engine"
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


def _normalise_market_data(
    market_data: Mapping[str, Sequence[Candle]],
) -> Dict[str, List[Candle]]:
    if not isinstance(market_data, Mapping):
        raise ValueError(
            "market_data must be a mapping of symbols to candle sequences."
        )

    if len(market_data) < 2:
        raise ValueError(
            "At least two instruments are required for correlation analysis."
        )

    normalised: Dict[str, List[Candle]] = {}
    common_timeframe = None

    for symbol, candles in market_data.items():

        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError(
                "Every instrument key must be a non-empty string."
            )

        if isinstance(candles, (str, bytes)):
            raise ValueError(
                f"{symbol}: candles must be a sequence of Candle objects."
            )

        if not isinstance(candles, Sequence):
            raise ValueError(
                f"{symbol}: candles must be a sequence."
            )

        data = list(candles)

        if not data:
            raise ValueError(
                f"{symbol}: at least one candle is required."
            )

        # Apply central market-data validation.
        validate_candles(data)

        if data[0].symbol != symbol:
            raise ValueError(
                f"Mapping key {symbol} does not match "
                f"candle instrument {data[0].symbol}."
            )

        timeframe = data[0].timeframe

        if common_timeframe is None:
            common_timeframe = timeframe

        elif timeframe != common_timeframe:
            raise ValueError(
                "All instruments must use the same timeframe."
            )

        normalised[symbol] = data

    return dict(sorted(normalised.items()))


def _timestamp_string(candle: Candle) -> str:
    timestamp = candle.timestamp

    if hasattr(timestamp, "isoformat"):
        return timestamp.isoformat()

    return str(timestamp)


# ---------------------------------------------------------------------
# RETURN CALCULATION
# ---------------------------------------------------------------------

def _build_timestamp_index(
    candles: Sequence[Candle],
) -> Dict[Any, Tuple[int, float]]:
    """
    Map each timestamp to its source index and closing price.
    """

    return {
        candle.timestamp: (
            index,
            float(candle.close),
        )
        for index, candle in enumerate(candles)
    }


def _calculate_log_return(
    previous_price: float,
    current_price: float,
) -> float:
    """
    Calculate continuously compounded return.

    Log returns are used instead of raw price differences
    to make instruments with different price scales comparable.
    """

    if previous_price <= 0 or current_price <= 0:
        raise ValueError(
            "Prices must be positive for log-return calculation."
        )

    return math.log(
        current_price / previous_price
    )


def _build_synchronised_returns(
    first: Sequence[Candle],
    second: Sequence[Candle],
) -> Dict[str, Any]:
    """
    Create returns using timestamps shared by both instruments.

    A return is accepted only when both instruments have
    consecutive source candles at the aligned timestamps.

    Missing or non-consecutive observations are not interpolated.
    """

    first_index = _build_timestamp_index(first)
    second_index = _build_timestamp_index(second)

    common_timestamps = sorted(
        set(first_index).intersection(second_index)
    )

    returns_first: List[float] = []
    returns_second: List[float] = []
    return_timestamps: List[str] = []

    skipped_nonconsecutive = 0

    for position in range(1, len(common_timestamps)):

        previous_timestamp = common_timestamps[position - 1]
        current_timestamp = common_timestamps[position]

        first_previous_index, first_previous_price = (
            first_index[previous_timestamp]
        )

        first_current_index, first_current_price = (
            first_index[current_timestamp]
        )

        second_previous_index, second_previous_price = (
            second_index[previous_timestamp]
        )

        second_current_index, second_current_price = (
            second_index[current_timestamp]
        )

        # Do not combine returns across missing source candles.
        first_is_consecutive = (
            first_current_index == first_previous_index + 1
        )

        second_is_consecutive = (
            second_current_index == second_previous_index + 1
        )

        if not first_is_consecutive or not second_is_consecutive:
            skipped_nonconsecutive += 1
            continue

        first_return = _calculate_log_return(
            first_previous_price,
            first_current_price,
        )

        second_return = _calculate_log_return(
            second_previous_price,
            second_current_price,
        )

        returns_first.append(first_return)
        returns_second.append(second_return)

        return_timestamps.append(
            current_timestamp.isoformat()
            if hasattr(current_timestamp, "isoformat")
            else str(current_timestamp)
        )

    return {
        "common_price_timestamps": len(common_timestamps),
        "synchronised_returns": len(returns_first),
        "skipped_nonconsecutive": skipped_nonconsecutive,
        "first_returns": returns_first,
        "second_returns": returns_second,
        "timestamps": return_timestamps,
    }


# ---------------------------------------------------------------------
# PEARSON CORRELATION
# ---------------------------------------------------------------------

def _pearson_correlation(
    first: Sequence[float],
    second: Sequence[float],
) -> float | None:
    """
    Calculate Pearson's correlation coefficient.

    Returns None when the sample is too small or either
    series has zero variance.
    """

    if len(first) != len(second):
        raise ValueError(
            "Correlation series must have equal lengths."
        )

    count = len(first)

    if count < 3:
        return None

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

    covariance_sum = sum(
        a * b
        for a, b in zip(
            first_deviations,
            second_deviations,
        )
    )

    first_variance_sum = sum(
        value * value
        for value in first_deviations
    )

    second_variance_sum = sum(
        value * value
        for value in second_deviations
    )

    if (
        first_variance_sum <= 0
        or second_variance_sum <= 0
    ):
        return None

    denominator = math.sqrt(
        first_variance_sum * second_variance_sum
    )

    if denominator <= 0:
        return None

    correlation = covariance_sum / denominator

    # Guard against tiny floating-point boundary errors.
    return max(
        -1.0,
        min(1.0, correlation),
    )


# ---------------------------------------------------------------------
# CORRELATION INTERPRETATION
# ---------------------------------------------------------------------

def _classify_correlation(
    correlation: float | None,
) -> str:
    if correlation is None:
        return "UNAVAILABLE"

    absolute_value = abs(correlation)

    if absolute_value < 0.10:
        return "NEGLIGIBLE_LINEAR_RELATIONSHIP"

    if correlation >= 0:
        if absolute_value >= 0.80:
            return "VERY_STRONG_POSITIVE"

        if absolute_value >= 0.60:
            return "STRONG_POSITIVE"

        if absolute_value >= 0.40:
            return "MODERATE_POSITIVE"

        return "WEAK_POSITIVE"

    if absolute_value >= 0.80:
        return "VERY_STRONG_NEGATIVE"

    if absolute_value >= 0.60:
        return "STRONG_NEGATIVE"

    if absolute_value >= 0.40:
        return "MODERATE_NEGATIVE"

    return "WEAK_NEGATIVE"


# ---------------------------------------------------------------------
# ROLLING CORRELATION
# ---------------------------------------------------------------------

def _calculate_rolling_correlation(
    first_returns: Sequence[float],
    second_returns: Sequence[float],
    timestamps: Sequence[str],
    rolling_window: int,
    points_limit: int,
) -> List[Dict[str, Any]]:
    """
    Calculate rolling correlation using historical windows.

    Each result uses only observations up to its own
    confirmation timestamp.
    """

    if not (
        len(first_returns)
        == len(second_returns)
        == len(timestamps)
    ):
        raise ValueError(
            "Return series and timestamps must have equal lengths."
        )

    results: List[Dict[str, Any]] = []

    if len(first_returns) < rolling_window:
        return results

    for end_index in range(
        rolling_window - 1,
        len(first_returns),
    ):
        start_index = end_index - rolling_window + 1

        first_window = first_returns[
            start_index:end_index + 1
        ]

        second_window = second_returns[
            start_index:end_index + 1
        ]

        correlation = _pearson_correlation(
            first_window,
            second_window,
        )

        if correlation is None:
            continue

        results.append(
            {
                "timestamp": timestamps[end_index],
                "correlation": round(correlation, 6),
                "classification": _classify_correlation(
                    correlation
                ),
                "observations": rolling_window,
            }
        )

    return results[-points_limit:]


# ---------------------------------------------------------------------
# PAIR ANALYSIS
# ---------------------------------------------------------------------

def _analyse_pair(
    first_symbol: str,
    second_symbol: str,
    first_candles: Sequence[Candle],
    second_candles: Sequence[Candle],
    minimum_observations: int,
    rolling_window: int,
    rolling_points_limit: int,
) -> Dict[str, Any]:

    aligned = _build_synchronised_returns(
        first_candles,
        second_candles,
    )

    first_returns = aligned["first_returns"]
    second_returns = aligned["second_returns"]
    timestamps = aligned["timestamps"]

    observations = len(first_returns)

    correlation = None

    if observations >= minimum_observations:
        correlation = _pearson_correlation(
            first_returns,
            second_returns,
        )

    if observations < minimum_observations:
        status = "INSUFFICIENT_ALIGNED_RETURNS"

    elif correlation is None:
        status = "ZERO_VARIANCE_OR_UNAVAILABLE"

    else:
        status = "READY"

    rolling = _calculate_rolling_correlation(
        first_returns=first_returns,
        second_returns=second_returns,
        timestamps=timestamps,
        rolling_window=rolling_window,
        points_limit=rolling_points_limit,
    )

    rolling_values = [
        item["correlation"]
        for item in rolling
    ]

    if rolling_values:
        latest_rolling = rolling[-1]
        rolling_average = mean(rolling_values)
        rolling_deviation = pstdev(rolling_values)
    else:
        latest_rolling = None
        rolling_average = None
        rolling_deviation = None

    return {
        "instruments": [
            first_symbol,
            second_symbol,
        ],

        "status": status,

        "correlation": {
            "method": "PEARSON",
            "value": (
                round(correlation, 6)
                if correlation is not None
                else None
            ),
            "classification": _classify_correlation(
                correlation
            ),
            "observations": observations,
            "minimum_required": minimum_observations,
        },

        "rolling_correlation": {
            "window": rolling_window,
            "latest": latest_rolling,
            "average_of_returned_windows": (
                round(rolling_average, 6)
                if rolling_average is not None
                else None
            ),
            "population_standard_deviation": (
                round(rolling_deviation, 6)
                if rolling_deviation is not None
                else None
            ),
            "points_returned": len(rolling),
            "history": rolling,
        },

        "alignment": {
            "common_price_timestamps": (
                aligned["common_price_timestamps"]
            ),
            "synchronised_return_observations": observations,
            "skipped_nonconsecutive_observations": (
                aligned["skipped_nonconsecutive"]
            ),
            "first_return_timestamp": (
                timestamps[0] if timestamps else None
            ),
            "last_return_timestamp": (
                timestamps[-1] if timestamps else None
            ),
        },
    }


# ---------------------------------------------------------------------
# MAIN ENGINE
# ---------------------------------------------------------------------

def analyse_cross_market_correlation(
    market_data: Mapping[str, Sequence[Candle]],
    minimum_observations: int = 30,
    rolling_window: int = 50,
    rolling_points_limit: int = 100,
) -> Dict[str, Any]:
    """
    Analyse pairwise historical return correlations.

    Parameters:
        market_data:
            Mapping of instrument symbols to validated Candle series.

        minimum_observations:
            Minimum synchronized return observations required
            for a full-sample Pearson result.

        rolling_window:
            Number of synchronized returns per rolling calculation.

        rolling_points_limit:
            Maximum number of recent rolling results returned
            for each pair.

    Returns:
        Structured pairwise correlation report.
    """

    _validate_integer(
        minimum_observations,
        "minimum_observations",
        minimum=3,
    )

    _validate_integer(
        rolling_window,
        "rolling_window",
        minimum=3,
    )

    _validate_integer(
        rolling_points_limit,
        "rolling_points_limit",
    )

    data = _normalise_market_data(market_data)

    symbols = list(data.keys())

    timeframe = data[symbols[0]][0].timeframe

    pair_reports: List[Dict[str, Any]] = []

    for first_symbol, second_symbol in combinations(
        symbols,
        2,
    ):
        report = _analyse_pair(
            first_symbol=first_symbol,
            second_symbol=second_symbol,
            first_candles=data[first_symbol],
            second_candles=data[second_symbol],
            minimum_observations=minimum_observations,
            rolling_window=rolling_window,
            rolling_points_limit=rolling_points_limit,
        )

        pair_reports.append(report)

    ready_pairs = sum(
        report["status"] == "READY"
        for report in pair_reports
    )

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,

        "status": (
            "READY"
            if ready_pairs > 0
            else "INSUFFICIENT_DATA"
        ),

        "timeframe": timeframe,

        "instruments_analyzed": symbols,

        "summary": {
            "instrument_count": len(symbols),
            "possible_pairs": len(pair_reports),
            "ready_pairs": ready_pairs,
            "insufficient_pairs": (
                len(pair_reports) - ready_pairs
            ),
        },

        "pairs": pair_reports,

        "configuration": {
            "minimum_observations": minimum_observations,
            "rolling_window": rolling_window,
            "rolling_points_limit": rolling_points_limit,
            "return_method": "LOG_RETURNS",
            "correlation_method": "PEARSON",
            "timestamp_alignment": "EXACT_MATCH",
        },

        "limitations": [
            "Correlation measures historical linear association.",
            "Correlation does not establish causation.",
            "Correlation can change across market regimes.",
            "Different trading hours can reduce synchronized observations.",
            "Missing candles are not interpolated.",
            "Results depend on the selected instruments and timeframe.",
            "Rolling correlation is descriptive, not predictive.",
            "This engine does not generate trade instructions.",
            "No live execution or order placement is supported.",
        ],
    }


# American spelling compatibility
def analyze_cross_market_correlation(
    market_data: Mapping[str, Sequence[Candle]],
    **kwargs: Any,
) -> Dict[str, Any]:
    return analyse_cross_market_correlation(
        market_data,
        **kwargs,
    )