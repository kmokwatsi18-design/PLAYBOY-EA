"""
PLAYBOY EA - Historical Market Regime Engine
Version: 1.0.0

Classifies historical market conditions using:
- Wilder Average Directional Index (ADX)
- Positive Directional Indicator (+DI)
- Negative Directional Indicator (-DI)
- Average True Range (ATR)
- Normalised ATR volatility percentiles

This module describes historical market conditions.
It does not forecast prices or generate trade instructions.
"""

from collections.abc import Sequence
from math import isfinite
from numbers import Real

from .market_data import Candle, validate_candles


ENGINE_NAME = "PLAYBOY EA MARKET REGIME ENGINE"
ENGINE_VERSION = "1.0.0"


# =========================================================
# INPUT VALIDATION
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
# WILDER DIRECTIONAL MOVEMENT
# =========================================================

def _calculate_directional_indicators(
    candles: Sequence[Candle],
    period: int,
) -> dict:
    """
    Calculate Wilder ATR, +DI, -DI, DX and ADX.

    ADX requires an initial directional-movement smoothing
    period followed by an initial ADX smoothing period.

    The first valid ADX therefore appears after approximately
    2 * period candles.
    """

    count = len(candles)

    true_range = [None] * count
    positive_dm = [None] * count
    negative_dm = [None] * count

    atr = [None] * count
    plus_di = [None] * count
    minus_di = [None] * count
    dx = [None] * count
    adx = [None] * count

    # -----------------------------------------------------
    # 1. True range and directional movement
    # -----------------------------------------------------

    for index in range(1, count):

        previous = candles[index - 1]
        current = candles[index]

        high_low = current.high - current.low

        high_previous_close = abs(
            current.high - previous.close
        )

        low_previous_close = abs(
            current.low - previous.close
        )

        true_range[index] = max(
            high_low,
            high_previous_close,
            low_previous_close,
        )

        upward_move = (
            current.high - previous.high
        )

        downward_move = (
            previous.low - current.low
        )

        positive_dm[index] = (
            upward_move
            if upward_move > downward_move
            and upward_move > 0
            else 0.0
        )

        negative_dm[index] = (
            downward_move
            if downward_move > upward_move
            and downward_move > 0
            else 0.0
        )

    # -----------------------------------------------------
    # 2. Initial Wilder smoothing
    # -----------------------------------------------------

    if count <= period:
        return {
            "atr": atr,
            "plus_di": plus_di,
            "minus_di": minus_di,
            "dx": dx,
            "adx": adx,
        }

    smoothed_tr = sum(
        true_range[1:period + 1]
    )

    smoothed_plus = sum(
        positive_dm[1:period + 1]
    )

    smoothed_minus = sum(
        negative_dm[1:period + 1]
    )

    # -----------------------------------------------------
    # 3. Wilder recursive smoothing
    # -----------------------------------------------------

    for index in range(period, count):

        if index > period:

            smoothed_tr = (
                smoothed_tr
                - smoothed_tr / period
                + true_range[index]
            )

            smoothed_plus = (
                smoothed_plus
                - smoothed_plus / period
                + positive_dm[index]
            )

            smoothed_minus = (
                smoothed_minus
                - smoothed_minus / period
                + negative_dm[index]
            )

        atr[index] = (
            smoothed_tr / period
        )

        if smoothed_tr <= 0:

            plus_di[index] = 0.0
            minus_di[index] = 0.0
            dx[index] = 0.0

            continue

        plus_di[index] = (
            smoothed_plus / smoothed_tr
        ) * 100.0

        minus_di[index] = (
            smoothed_minus / smoothed_tr
        ) * 100.0

        directional_sum = (
            plus_di[index] + minus_di[index]
        )

        if directional_sum <= 0:

            dx[index] = 0.0

        else:

            dx[index] = (
                abs(
                    plus_di[index]
                    - minus_di[index]
                )
                / directional_sum
            ) * 100.0

    # -----------------------------------------------------
    # 4. Initial ADX
    # -----------------------------------------------------

    valid_dx_indices = [
        index
        for index, value in enumerate(dx)
        if value is not None
    ]

    if len(valid_dx_indices) < period:
        return {
            "atr": atr,
            "plus_di": plus_di,
            "minus_di": minus_di,
            "dx": dx,
            "adx": adx,
        }

    initial_indices = valid_dx_indices[:period]

    initial_adx_index = initial_indices[-1]

    smoothed_adx = sum(
        dx[index]
        for index in initial_indices
    ) / period

    adx[initial_adx_index] = smoothed_adx

    # -----------------------------------------------------
    # 5. Subsequent Wilder ADX smoothing
    # -----------------------------------------------------

    for index in valid_dx_indices[period:]:

        smoothed_adx = (
            (
                smoothed_adx * (period - 1)
                + dx[index]
            )
            / period
        )

        adx[index] = smoothed_adx

    return {
        "atr": atr,
        "plus_di": plus_di,
        "minus_di": minus_di,
        "dx": dx,
        "adx": adx,
    }


# =========================================================
# STATISTICAL HELPERS
# =========================================================

def _latest_valid(values):
    for value in reversed(values):
        if value is not None:
            return float(value)

    return None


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

    ordered = sorted(
        float(value)
        for value in values
    )

    if not all(
        isfinite(value)
        for value in ordered
    ):
        raise ValueError(
            "Percentile inputs must be finite"
        )

    if not 0 <= percentile <= 100:
        raise ValueError(
            "percentile must be between 0 and 100"
        )

    if len(ordered) == 1:
        return ordered[0]

    position = (
        (len(ordered) - 1)
        * percentile
        / 100.0
    )

    lower_index = int(position)
    upper_index = min(
        lower_index + 1,
        len(ordered) - 1,
    )

    fraction = position - lower_index

    return (
        ordered[lower_index]
        + (
            ordered[upper_index]
            - ordered[lower_index]
        ) * fraction
    )


def _round_value(
    value,
    decimals: int = 6,
):
    if value is None:
        return None

    return round(float(value), decimals)


# =========================================================
# TREND REGIME CLASSIFICATION
# =========================================================

def _classify_trend_regime(
    adx_value: float | None,
    positive_di: float | None,
    negative_di: float | None,
    trend_threshold: float,
    range_threshold: float,
    direction_di_gap: float,
) -> dict:
    """Classify directional strength and historical trend state."""

    if (
        adx_value is None
        or positive_di is None
        or negative_di is None
    ):
        return {
            "regime": "INSUFFICIENT_DATA",
            "direction": "UNAVAILABLE",
            "strength": "UNAVAILABLE",
        }

    di_difference = (
        positive_di - negative_di
    )

    if adx_value >= trend_threshold:

        if di_difference > direction_di_gap:

            regime = "TRENDING_UP"
            direction = "UP"

        elif di_difference < -direction_di_gap:

            regime = "TRENDING_DOWN"
            direction = "DOWN"

        else:

            regime = "TRANSITIONAL"
            direction = "UNCONFIRMED"

    elif adx_value <= range_threshold:

        regime = "RANGE_BOUND"
        direction = "NONE"

    else:

        regime = "TRANSITIONAL"
        direction = "UNCONFIRMED"

    if adx_value >= 40:

        strength = "VERY_STRONG"

    elif adx_value >= trend_threshold:

        strength = "STRONG"

    elif adx_value <= range_threshold:

        strength = "WEAK"

    else:

        strength = "DEVELOPING"

    return {
        "regime": regime,
        "direction": direction,
        "strength": strength,
    }


# =========================================================
# VOLATILITY REGIME CLASSIFICATION
# =========================================================

def _classify_volatility(
    candles: Sequence[Candle],
    atr_values: Sequence[float | None],
    window: int,
    minimum_samples: int,
) -> dict:
    """
    Classify current normalised ATR against recent history.

    Normalised ATR is ATR / close * 100.

    Percentile thresholds are calculated using only
    the supplied historical observations.
    """

    normalised_values = []

    start = max(
        0,
        len(candles) - window,
    )

    for index in range(start, len(candles)):

        atr_value = atr_values[index]
        close = candles[index].close

        if atr_value is None or close <= 0:
            continue

        value = (
            float(atr_value)
            / float(close)
        ) * 100.0

        if isfinite(value):
            normalised_values.append(value)

    if len(normalised_values) < minimum_samples:

        return {
            "regime": "INSUFFICIENT_DATA",
            "normalised_atr_percent": (
                normalised_values[-1]
                if normalised_values
                else None
            ),
            "sample_count": len(normalised_values),
            "window": window,
            "percentile_25": None,
            "percentile_75": None,
        }

    lower_threshold = _percentile(
        normalised_values,
        25,
    )

    upper_threshold = _percentile(
        normalised_values,
        75,
    )

    latest_value = normalised_values[-1]

    if latest_value <= lower_threshold:

        regime = "LOW_VOLATILITY"

    elif latest_value >= upper_threshold:

        regime = "HIGH_VOLATILITY"

    else:

        regime = "NORMAL_VOLATILITY"

    return {
        "regime": regime,
        "normalised_atr_percent": latest_value,
        "sample_count": len(normalised_values),
        "window": window,
        "percentile_25": lower_threshold,
        "percentile_75": upper_threshold,
    }


# =========================================================
# MAIN MARKET REGIME ENGINE
# =========================================================

def analyse_market_regime(
    candles: Sequence[Candle],
    period: int = 14,
    trend_threshold: float = 25.0,
    range_threshold: float = 20.0,
    direction_di_gap: float = 2.0,
    volatility_window: int = 100,
    minimum_volatility_samples: int = 20,
    history_limit: int = 200,
) -> dict:
    """
    Analyse historical trend and volatility regimes.

    Regimes:
        TRENDING_UP
        TRENDING_DOWN
        RANGE_BOUND
        TRANSITIONAL
        INSUFFICIENT_DATA

    Volatility:
        LOW_VOLATILITY
        NORMAL_VOLATILITY
        HIGH_VOLATILITY
        INSUFFICIENT_DATA

    No forecast or trade instruction is generated.
    """

    # -----------------------------------------------------
    # 1. Validate all configuration
    # -----------------------------------------------------

    data = _validate_candles(candles)

    period = _positive_integer(
        "period",
        period,
    )

    volatility_window = _positive_integer(
        "volatility_window",
        volatility_window,
    )

    minimum_volatility_samples = _positive_integer(
        "minimum_volatility_samples",
        minimum_volatility_samples,
    )

    history_limit = _positive_integer(
        "history_limit",
        history_limit,
    )

    trend_threshold = _finite_number(
        "trend_threshold",
        trend_threshold,
    )

    range_threshold = _finite_number(
        "range_threshold",
        range_threshold,
    )

    direction_di_gap = _finite_number(
        "direction_di_gap",
        direction_di_gap,
    )

    if range_threshold >= trend_threshold:

        raise ValueError(
            "range_threshold must be below trend_threshold"
        )

    if minimum_volatility_samples > volatility_window:

        raise ValueError(
            "minimum_volatility_samples cannot exceed "
            "volatility_window"
        )

    # -----------------------------------------------------
    # 2. Calculate Wilder directional indicators
    # -----------------------------------------------------

    indicators = _calculate_directional_indicators(
        data,
        period,
    )

    atr_values = indicators["atr"]
    plus_di_values = indicators["plus_di"]
    minus_di_values = indicators["minus_di"]
    adx_values = indicators["adx"]

    latest_atr = _latest_valid(atr_values)
    latest_plus_di = _latest_valid(plus_di_values)
    latest_minus_di = _latest_valid(minus_di_values)
    latest_adx = _latest_valid(adx_values)

    latest = data[-1]

    # -----------------------------------------------------
    # 3. Classify trend regime
    # -----------------------------------------------------

    trend = _classify_trend_regime(
        adx_value=latest_adx,
        positive_di=latest_plus_di,
        negative_di=latest_minus_di,
        trend_threshold=trend_threshold,
        range_threshold=range_threshold,
        direction_di_gap=direction_di_gap,
    )

    # -----------------------------------------------------
    # 4. Classify volatility regime
    # -----------------------------------------------------

    volatility = _classify_volatility(
        candles=data,
        atr_values=atr_values,
        window=volatility_window,
        minimum_samples=minimum_volatility_samples,
    )

    # -----------------------------------------------------
    # 5. Build historical indicator series
    # -----------------------------------------------------

    history_start = max(
        0,
        len(data) - history_limit,
    )

    history = []

    for index in range(history_start, len(data)):

        candle = data[index]

        atr_value = atr_values[index]

        atr_percent = (
            (
                float(atr_value)
                / float(candle.close)
            ) * 100.0
            if atr_value is not None
            and candle.close > 0
            else None
        )

        history.append({
            "index": index,
            "timestamp": candle.timestamp,
            "close": float(candle.close),
            "atr": _round_value(atr_value),
            "atr_percent": _round_value(atr_percent),
            "plus_di": _round_value(
                plus_di_values[index]
            ),
            "minus_di": _round_value(
                minus_di_values[index]
            ),
            "adx": _round_value(
                adx_values[index]
            ),
        })

    # -----------------------------------------------------
    # 6. Build diagnostics
    # -----------------------------------------------------

    minimum_adx_history = (
        period * 2
    )

    warnings = []

    if latest_adx is None:

        warnings.append(
            "Insufficient candles for a fully smoothed ADX value."
        )

    if (
        volatility["regime"] == "INSUFFICIENT_DATA"
    ):

        warnings.append(
            "Insufficient valid normalised ATR observations "
            "for volatility percentile classification."
        )

    if len(data) < minimum_adx_history:

        warnings.append(
            f"At least {minimum_adx_history} candles are "
            "normally required for the initial ADX value."
        )

    # -----------------------------------------------------
    # 7. Return the complete regime report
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

        "market_regime": {
            "classification": trend["regime"],
            "direction": trend["direction"],
            "trend_strength": trend["strength"],
        },

        "volatility_regime": volatility,

        "indicators": {
            "period": period,
            "atr": _round_value(latest_atr),
            "plus_di": _round_value(latest_plus_di),
            "minus_di": _round_value(latest_minus_di),
            "adx": _round_value(latest_adx),
            "directional_difference": (
                _round_value(
                    latest_plus_di - latest_minus_di
                )
                if latest_plus_di is not None
                and latest_minus_di is not None
                else None
            ),
        },

        "history": {
            "returned": len(history),
            "total_candles": len(data),
            "items": history,
        },

        "configuration": {
            "period": period,
            "trend_threshold": trend_threshold,
            "range_threshold": range_threshold,
            "direction_di_gap": direction_di_gap,
            "volatility_window": volatility_window,
            "minimum_volatility_samples": (
                minimum_volatility_samples
            ),
            "history_limit": history_limit,
        },

        "diagnostics": {
            "status": (
                "READY"
                if latest_adx is not None
                else "LIMITED_HISTORY"
            ),
            "validation": "PASSED",
            "minimum_candles_for_initial_adx": (
                minimum_adx_history
            ),
            "adx_available": latest_adx is not None,
            "atr_available": latest_atr is not None,
            "volatility_available": (
                volatility["regime"] != "INSUFFICIENT_DATA"
            ),
            "warnings": warnings,
            "no_trade_instruction": True,
        },

        "methodology": {
            "trend_measurement": (
                "Wilder ADX with positive and negative "
                "directional indicators."
            ),
            "volatility_measurement": (
                "Normalised ATR expressed as a percentage "
                "of closing price."
            ),
            "volatility_thresholds": (
                "Empirical 25th and 75th percentiles of "
                "the supplied recent historical sample."
            ),
            "interpretation": (
                "Regime labels describe the supplied historical "
                "candles. They are not forecasts or probabilities."
            ),
        },

        "interpretation": (
            "This engine classifies historical trend strength, "
            "directional movement and relative volatility. "
            "The classifications do not predict future prices "
            "or provide instructions to enter a trade."
        ),
    }


# American-English alias.
analyze_market_regime = analyse_market_regime