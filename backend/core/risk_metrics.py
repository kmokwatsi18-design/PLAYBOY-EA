"""
PLAYBOY EA - Historical Risk Metrics Engine
Version: 1.0.0

Purpose:
    Calculate descriptive historical risk statistics from a
    simulated equity curve.

Metrics:
    - Total historical return.
    - Period return distribution.
    - Historical volatility.
    - Sharpe ratio.
    - Sortino ratio.
    - Maximum drawdown.
    - Drawdown duration.
    - Historical Value at Risk (VaR).
    - Conditional Value at Risk (CVaR).
    - Positive and negative observation rates.

Important:
    This module analyses historical simulated equity only.

    It does not:
        - Generate trade signals.
        - Recommend position sizes.
        - Recommend investments.
        - Connect to brokers.
        - Execute orders.

Annualized statistics are calculated only when the caller
explicitly supplies periods_per_year. The engine never guesses
the observation frequency.
"""

from __future__ import annotations

from math import floor, isfinite, sqrt
from typing import Any, Dict, List, Mapping, Sequence

from datetime import datetime, timezone


ENGINE_NAME = "PLAYBOY EA Historical Risk Metrics Engine"
ENGINE_VERSION = "1.0.0"


# ---------------------------------------------------------------------
# NUMERIC VALIDATION
# ---------------------------------------------------------------------

def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
    )


def _validate_positive_number(
    value: Any,
    name: str,
) -> float:

    if not _is_finite_number(value) or value <= 0:
        raise ValueError(
            f"{name} must be a finite number greater than zero."
        )

    return float(value)


def _validate_config(
    periods_per_year: int | None,
    risk_free_rate_per_period: float,
    confidence_level: float,
) -> Dict[str, Any]:

    if periods_per_year is not None:

        if (
            not isinstance(periods_per_year, int)
            or isinstance(periods_per_year, bool)
            or periods_per_year <= 0
        ):
            raise ValueError(
                "periods_per_year must be a positive integer or None."
            )

    if not _is_finite_number(risk_free_rate_per_period):
        raise ValueError(
            "risk_free_rate_per_period must be finite."
        )

    if risk_free_rate_per_period <= -1:
        raise ValueError(
            "risk_free_rate_per_period must be greater than -1."
        )

    if not _is_finite_number(confidence_level):
        raise ValueError(
            "confidence_level must be finite."
        )

    if not 0.5 < confidence_level < 1.0:
        raise ValueError(
            "confidence_level must be greater than 0.5 "
            "and less than 1.0."
        )

    return {
        "periods_per_year": periods_per_year,
        "risk_free_rate_per_period": float(
            risk_free_rate_per_period
        ),
        "confidence_level": float(confidence_level),
    }


# ---------------------------------------------------------------------
# TIMESTAMP VALIDATION
# ---------------------------------------------------------------------

def _parse_timestamp(value: Any) -> datetime:

    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            "Equity timestamps must be non-empty ISO-8601 strings."
        )

    raw = value.strip()

    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"

    try:
        parsed = datetime.fromisoformat(raw)

    except ValueError as exc:
        raise ValueError(
            "Invalid equity curve timestamp."
        ) from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            "Equity curve timestamps must include timezone information."
        )

    return parsed.astimezone(timezone.utc)


# ---------------------------------------------------------------------
# EQUITY CURVE NORMALISATION
# ---------------------------------------------------------------------

def _normalise_equity_curve(
    equity_curve: Sequence[Any],
) -> Dict[str, Any]:
    """
    Accept either:

        [10000, 10100, 10050, 10200]

    or:

        [
            {"equity": 10000, "timestamp": "...+00:00"},
            {"equity": 10100, "timestamp": "...+00:00"}
        ]

    All observations must use one consistent format.
    """

    if isinstance(equity_curve, (str, bytes)):
        raise ValueError(
            "equity_curve must be a sequence of observations."
        )

    if not isinstance(equity_curve, Sequence):
        raise ValueError(
            "equity_curve must be a sequence."
        )

    observations = list(equity_curve)

    if len(observations) < 2:
        raise ValueError(
            "At least two equity observations are required."
        )

    values: List[float] = []

    timestamps: List[datetime] = []

    record_format = isinstance(
        observations[0],
        Mapping,
    )

    for index, observation in enumerate(observations):

        if record_format:

            if not isinstance(observation, Mapping):
                raise ValueError(
                    "Equity curve cannot mix numeric values and records."
                )

            if "equity" not in observation:
                raise ValueError(
                    f"Equity observation {index} has no equity field."
                )

            value = observation["equity"]

            timestamp_value = observation.get("timestamp")

            if timestamp_value is not None:
                timestamps.append(
                    _parse_timestamp(timestamp_value)
                )

        else:

            if isinstance(observation, Mapping):
                raise ValueError(
                    "Equity curve cannot mix numeric values and records."
                )

            value = observation

        if not _is_finite_number(value):
            raise ValueError(
                f"Equity observation {index} must be finite."
            )

        values.append(float(value))

    timestamped = bool(timestamps)

    if record_format:

        timestamp_presence = [
            observation.get("timestamp") is not None
            for observation in observations
        ]

        if any(timestamp_presence) and not all(timestamp_presence):
            raise ValueError(
                "Either every equity record must have a timestamp "
                "or none may have one."
            )

        if timestamped:

            if len(timestamps) != len(values):
                raise ValueError(
                    "Timestamp count does not match equity observations."
                )

            for previous, current in zip(
                timestamps,
                timestamps[1:],
            ):

                if current <= previous:
                    raise ValueError(
                        "Equity timestamps must be strictly chronological."
                    )

    return {
        "values": values,

        "timestamps": [
            timestamp.isoformat()
            for timestamp in timestamps
        ] if timestamped else None,

        "time_basis": (
            "TIMESTAMPED"
            if timestamped
            else "OBSERVATION_INDEX"
        ),
    }


# ---------------------------------------------------------------------
# RETURN CALCULATIONS
# ---------------------------------------------------------------------

def _calculate_period_returns(
    equity_values: Sequence[float],
) -> Dict[str, Any]:

    returns: List[float] = []

    excluded = 0

    for previous, current in zip(
        equity_values,
        equity_values[1:],
    ):

        # Percentage returns are undefined when the previous
        # observation is zero or negative.
        if previous <= 0:
            excluded += 1
            continue

        period_return = (
            current / previous
        ) - 1.0

        if not isfinite(period_return):
            raise ValueError(
                "A calculated period return is not finite."
            )

        returns.append(period_return)

    return {
        "returns": returns,
        "excluded_periods": excluded,
    }


# ---------------------------------------------------------------------
# DISTRIBUTION STATISTICS
# ---------------------------------------------------------------------

def _mean(
    values: Sequence[float],
) -> float | None:

    if not values:
        return None

    return sum(values) / len(values)


def _sample_standard_deviation(
    values: Sequence[float],
) -> float | None:

    if len(values) < 2:
        return None

    average = sum(values) / len(values)

    squared_deviations = sum(
        (value - average) ** 2
        for value in values
    )

    variance = (
        squared_deviations
        / (len(values) - 1)
    )

    return sqrt(variance)


def _linear_percentile(
    values: Sequence[float],
    percentile: float,
) -> float | None:
    """
    Calculate a linearly interpolated empirical percentile.

    percentile must be between 0 and 1.
    """

    if not values:
        return None

    if not 0 <= percentile <= 1:
        raise ValueError(
            "Percentile must be between zero and one."
        )

    ordered = sorted(values)

    position = percentile * (len(ordered) - 1)

    lower_index = floor(position)

    upper_index = min(
        lower_index + 1,
        len(ordered) - 1,
    )

    weight = position - lower_index

    return (
        ordered[lower_index] * (1.0 - weight)
        + ordered[upper_index] * weight
    )


# ---------------------------------------------------------------------
# DRAWDOWN ANALYSIS
# ---------------------------------------------------------------------

def _calculate_drawdown_metrics(
    equity_values: Sequence[float],
) -> Dict[str, Any]:

    if not equity_values:
        return {
            "maximum_drawdown_pct": None,
            "maximum_drawdown_amount": None,
            "longest_drawdown_duration_observations": 0,
            "current_drawdown_pct": None,
            "current_equity": None,
            "running_peak_equity": None,
        }

    running_peak = equity_values[0]

    maximum_drawdown_pct = 0.0

    maximum_drawdown_amount = 0.0

    current_drawdown_duration = 0

    longest_drawdown_duration = 0

    current_drawdown_pct = 0.0

    for equity in equity_values:

        if equity >= running_peak:

            running_peak = equity

            current_drawdown_duration = 0

            current_drawdown_pct = 0.0

            continue

        drawdown_amount = (
            running_peak - equity
        )

        if running_peak > 0:

            drawdown_pct = (
                drawdown_amount / running_peak
            ) * 100.0

        else:

            drawdown_pct = None

        current_drawdown_duration += 1

        longest_drawdown_duration = max(
            longest_drawdown_duration,
            current_drawdown_duration,
        )

        if drawdown_pct is not None:

            maximum_drawdown_pct = max(
                maximum_drawdown_pct,
                drawdown_pct,
            )

            current_drawdown_pct = drawdown_pct

        maximum_drawdown_amount = max(
            maximum_drawdown_amount,
            drawdown_amount,
        )

    return {
        "maximum_drawdown_pct": maximum_drawdown_pct,

        "maximum_drawdown_amount": maximum_drawdown_amount,

        "longest_drawdown_duration_observations": (
            longest_drawdown_duration
        ),

        "current_drawdown_pct": current_drawdown_pct,

        "current_equity": equity_values[-1],

        "running_peak_equity": running_peak,
    }


# ---------------------------------------------------------------------
# SHARPE AND SORTINO RATIOS
# ---------------------------------------------------------------------

def _calculate_sharpe(
    returns: Sequence[float],
    risk_free_rate: float,
) -> float | None:

    if len(returns) < 2:
        return None

    excess_returns = [
        value - risk_free_rate
        for value in returns
    ]

    average_excess = _mean(excess_returns)

    volatility = _sample_standard_deviation(
        excess_returns
    )

    if (
        average_excess is None
        or volatility is None
        or volatility == 0
    ):
        return None

    return average_excess / volatility


def _calculate_sortino(
    returns: Sequence[float],
    risk_free_rate: float,
) -> float | None:

    if not returns:
        return None

    excess_returns = [
        value - risk_free_rate
        for value in returns
    ]

    average_excess = _mean(excess_returns)

    if average_excess is None:
        return None

    downside_squared = [
        min(0.0, value) ** 2
        for value in excess_returns
    ]

    downside_deviation = sqrt(
        sum(downside_squared) / len(downside_squared)
    )

    if downside_deviation == 0:
        return None

    return average_excess / downside_deviation


# ---------------------------------------------------------------------
# HISTORICAL VALUE AT RISK
# ---------------------------------------------------------------------

def _calculate_tail_risk(
    returns: Sequence[float],
    confidence_level: float,
) -> Dict[str, Any]:

    if not returns:

        return {
            "confidence_level": confidence_level,

            "historical_return_quantile_pct": None,

            "value_at_risk_loss_pct": None,

            "conditional_value_at_risk_return_pct": None,

            "conditional_value_at_risk_loss_pct": None,

            "tail_observations": 0,
        }

    lower_tail_probability = (
        1.0 - confidence_level
    )

    threshold = _linear_percentile(
        returns,
        lower_tail_probability,
    )

    tail_returns = [
        value
        for value in returns
        if value <= threshold
    ]

    tail_average = _mean(tail_returns)

    return {
        "confidence_level": confidence_level,

        "historical_return_quantile_pct": (
            threshold * 100.0
        ),

        "value_at_risk_loss_pct": (
            max(0.0, -threshold * 100.0)
        ),

        "conditional_value_at_risk_return_pct": (
            tail_average * 100.0
            if tail_average is not None
            else None
        ),

        "conditional_value_at_risk_loss_pct": (
            max(0.0, -tail_average * 100.0)
            if tail_average is not None
            else None
        ),

        "tail_observations": len(tail_returns),
    }


# ---------------------------------------------------------------------
# MAIN ENGINE
# ---------------------------------------------------------------------

def analyse_risk_metrics(
    equity_curve: Sequence[Any],
    initial_equity: float | None = None,
    periods_per_year: int | None = None,
    risk_free_rate_per_period: float = 0.0,
    confidence_level: float = 0.95,
) -> Dict[str, Any]:
    """
    Analyse a historical simulated equity curve.

    Parameters:
        equity_curve:
            Numeric equity observations or timestamped records
            containing an equity field.

        initial_equity:
            Optional starting equity before the first observation.
            When provided, it is included in return and drawdown
            calculations.

        periods_per_year:
            Optional explicit number of observations per year.
            Required for annualized volatility and ratios.
            Never inferred automatically.

        risk_free_rate_per_period:
            Explicit risk-free return assumption for each observation
            period, expressed as a decimal.

        confidence_level:
            Historical VaR/CVaR confidence level, for example 0.95.

    Returns:
        Descriptive historical risk metrics.
    """

    settings = _validate_config(
        periods_per_year=periods_per_year,
        risk_free_rate_per_period=risk_free_rate_per_period,
        confidence_level=confidence_level,
    )

    normalised = _normalise_equity_curve(
        equity_curve
    )

    observed_values = normalised["values"]

    if initial_equity is not None:

        starting_equity = _validate_positive_number(
            initial_equity,
            "initial_equity",
        )

        equity_values = (
            [starting_equity]
            + observed_values
        )

        starting_equity_included = True

    else:

        starting_equity = _validate_positive_number(
            observed_values[0],
            "first equity observation",
        )

        equity_values = list(observed_values)

        starting_equity_included = False

    final_equity = equity_values[-1]

    total_return_pct = (
        (final_equity / starting_equity) - 1.0
    ) * 100.0

    return_result = _calculate_period_returns(
        equity_values
    )

    returns = return_result["returns"]

    average_return = _mean(returns)

    volatility = _sample_standard_deviation(
        returns
    )

    positive_periods = sum(
        value > 0
        for value in returns
    )

    negative_periods = sum(
        value < 0
        for value in returns
    )

    flat_periods = sum(
        value == 0
        for value in returns
    )

    sharpe = _calculate_sharpe(
        returns,
        settings["risk_free_rate_per_period"],
    )

    sortino = _calculate_sortino(
        returns,
        settings["risk_free_rate_per_period"],
    )

    if settings["periods_per_year"] is not None:

        annualisation_factor = sqrt(
            settings["periods_per_year"]
        )

        annualised_volatility = (
            volatility * annualisation_factor
            if volatility is not None
            else None
        )

        annualised_sharpe = (
            sharpe * annualisation_factor
            if sharpe is not None
            else None
        )

        annualised_sortino = (
            sortino * annualisation_factor
            if sortino is not None
            else None
        )

    else:

        annualised_volatility = None

        annualised_sharpe = None

        annualised_sortino = None

    drawdown = _calculate_drawdown_metrics(
        equity_values
    )

    tail_risk = _calculate_tail_risk(
        returns,
        settings["confidence_level"],
    )

    profit_sum = sum(
        value
        for value in returns
        if value > 0
    )

    loss_sum = abs(
        sum(
            value
            for value in returns
            if value < 0
        )
    )

    period_return_ratio = (
        profit_sum / loss_sum
        if loss_sum > 0
        else None
    )

    return {
        "engine": ENGINE_NAME,

        "version": ENGINE_VERSION,

        "status": "COMPLETED",

        "analysis_type": "HISTORICAL_SIMULATED_EQUITY",

        "summary": {
            "equity_observations": len(observed_values),

            "return_observations": len(returns),

            "excluded_return_periods": (
                return_result["excluded_periods"]
            ),

            "initial_equity": starting_equity,

            "final_equity": final_equity,

            "total_net_change": (
                final_equity - starting_equity
            ),

            "total_return_pct": total_return_pct,

            "insolvency_observed": any(
                value <= 0
                for value in equity_values
            ),

            "starting_equity_was_supplied": (
                starting_equity_included
            ),
        },

        "return_statistics": {
            "mean_period_return_pct": (
                average_return * 100.0
                if average_return is not None
                else None
            ),

            "period_volatility_pct": (
                volatility * 100.0
                if volatility is not None
                else None
            ),

            "annualised_volatility_pct": (
                annualised_volatility * 100.0
                if annualised_volatility is not None
                else None
            ),

            "positive_periods": positive_periods,

            "negative_periods": negative_periods,

            "flat_periods": flat_periods,

            "positive_period_rate_pct": (
                positive_periods / len(returns) * 100.0
                if returns
                else None
            ),

            "negative_period_rate_pct": (
                negative_periods / len(returns) * 100.0
                if returns
                else None
            ),

            "period_return_ratio": period_return_ratio,
        },

        "risk_adjusted_statistics": {
            "sharpe_ratio_per_observation": sharpe,

            "annualised_sharpe_ratio": annualised_sharpe,

            "sortino_ratio_per_observation": sortino,

            "annualised_sortino_ratio": annualised_sortino,

            "risk_free_rate_per_period": (
                settings["risk_free_rate_per_period"]
            ),

            "periods_per_year": (
                settings["periods_per_year"]
            ),
        },

        "drawdown": drawdown,

        "tail_risk": tail_risk,

        "data_quality": {
            "time_basis": normalised["time_basis"],

            "timestamps_available": (
                normalised["timestamps"] is not None
            ),

            "timestamps": normalised["timestamps"],

            "strict_chronological_order": (
                normalised["timestamps"] is not None
            ),

            "annualisation_assumption_supplied": (
                settings["periods_per_year"] is not None
            ),

            "missing_equity_values_interpolated": False,
        },

        "configuration": {
            "periods_per_year": (
                settings["periods_per_year"]
            ),

            "risk_free_rate_per_period": (
                settings["risk_free_rate_per_period"]
            ),

            "confidence_level": (
                settings["confidence_level"]
            ),

            "percentile_method": (
                "LINEAR_INTERPOLATION"
            ),

            "volatility_method": (
                "SAMPLE_STANDARD_DEVIATION"
            ),

            "drawdown_method": (
                "PEAK_TO_CURRENT_EQUITY"
            ),
        },

        "limitations": [
            "Metrics describe the supplied historical equity curve only.",

            "Historical statistics do not establish future outcomes.",

            "Annualized metrics require an explicitly supplied observation frequency.",

            "Annualization assumes observations are reasonably equally spaced.",

            "VaR and CVaR are historical empirical estimates.",

            "Historical tail estimates can be unreliable with small samples.",

            "Returns after non-positive previous equity values are excluded.",

            "No risk-free rate is inferred automatically.",

            "No position sizing or exposure recommendations are generated.",

            "No live execution or broker integration is included.",
        ],
    }


# ---------------------------------------------------------------------
# DESCRIPTIVE ALIAS
# ---------------------------------------------------------------------

def calculate_historical_risk(
    equity_curve: Sequence[Any],
    **kwargs: Any,
) -> Dict[str, Any]:

    return analyse_risk_metrics(
        equity_curve=equity_curve,
        **kwargs,
    )