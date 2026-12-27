"""
PLAYBOY EA - Monte Carlo Robustness Engine
Version: 1.0.0

Purpose:
    Examine the sensitivity of completed historical simulation
    results to alternative sequences of historical trade outcomes.

Methods:
    - Independent and identically distributed bootstrap.
    - Moving-block bootstrap.
    - Reproducible random sampling through an optional seed.
    - Simulated terminal-equity distribution.
    - Simulated maximum drawdown distribution.
    - Historical outcome-tail statistics.
    - Capital exhaustion tracking.

Input:
    Completed trade records produced by the historical backtesting
    engine. Each record must contain:
        net_return_on_entry_notional_pct

Important:
    This engine resamples supplied historical results.
    It does not create new market observations or predict future
    market behaviour.

    Bootstrap assumptions may not hold when market conditions change.
    Independent sampling can destroy trade dependencies. Moving-block
    sampling preserves some local sequence structure, but cannot
    guarantee that historical dependencies remain relevant.

Scope:
    Offline historical robustness analysis only.
    No broker connection, live execution, trading recommendations,
    or future-performance guarantees.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from math import floor, isfinite
from typing import Any, Dict, List, Mapping, Sequence


ENGINE_NAME = "PLAYBOY EA Monte Carlo Robustness Engine"
ENGINE_VERSION = "1.0.0"

SUPPORTED_METHODS = frozenset({
    "iid",
    "moving_block",
})

MAX_SIMULATIONS = 100000


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class MonteCarloConfig:
    """
    Monte Carlo simulation configuration.

    initial_equity:
        Starting hypothetical equity.

    simulations:
        Number of resampled historical paths.

    exposure_fraction:
        Fraction of simulated equity applied to each resampled
        historical trade return. This is an offline sensitivity
        parameter, not a position recommendation.

    method:
        iid:
            Sample individual historical trade returns independently.

        moving_block:
            Sample consecutive blocks of historical trade returns.

    block_size:
        Number of consecutive trades in each moving block.

    seed:
        Optional non-negative integer for reproducible sampling.
    """

    initial_equity: float = 10000.0

    simulations: int = 5000

    exposure_fraction: float = 1.0

    method: str = "iid"

    block_size: int = 5

    seed: int | None = 42


# ---------------------------------------------------------------------
# NUMERIC VALIDATION
# ---------------------------------------------------------------------

def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
    )


def _validate_integer(
    value: Any,
    name: str,
    minimum: int = 1,
    maximum: int | None = None,
) -> None:

    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < minimum
    ):
        raise ValueError(
            f"{name} must be an integer greater than "
            f"or equal to {minimum}."
        )

    if maximum is not None and value > maximum:
        raise ValueError(
            f"{name} cannot exceed {maximum}."
        )


def _validate_config(
    config: MonteCarloConfig,
) -> Dict[str, Any]:

    if not isinstance(config, MonteCarloConfig):
        raise ValueError(
            "config must be a MonteCarloConfig instance."
        )

    if not _is_finite_number(config.initial_equity):
        raise ValueError(
            "initial_equity must be finite."
        )

    if config.initial_equity <= 0:
        raise ValueError(
            "initial_equity must be greater than zero."
        )

    if not _is_finite_number(config.exposure_fraction):
        raise ValueError(
            "exposure_fraction must be finite."
        )

    if not 0 < config.exposure_fraction <= 1:
        raise ValueError(
            "exposure_fraction must be greater than zero "
            "and cannot exceed 1.0."
        )

    _validate_integer(
        config.simulations,
        "simulations",
        minimum=100,
        maximum=MAX_SIMULATIONS,
    )

    _validate_integer(
        config.block_size,
        "block_size",
    )

    if not isinstance(config.method, str):
        raise ValueError(
            "method must be text."
        )

    method = config.method.strip().lower()

    if method not in SUPPORTED_METHODS:
        raise ValueError(
            "method must be 'iid' or 'moving_block'."
        )

    if config.seed is not None:
        _validate_integer(
            config.seed,
            "seed",
            minimum=0,
        )

    return {
        "initial_equity": float(config.initial_equity),

        "simulations": config.simulations,

        "exposure_fraction": float(
            config.exposure_fraction
        ),

        "method": method,

        "block_size": config.block_size,

        "seed": config.seed,
    }


# ---------------------------------------------------------------------
# HISTORICAL TRADE VALIDATION
# ---------------------------------------------------------------------

def _normalise_trade_returns(
    trades: Sequence[Mapping[str, Any]],
) -> List[float]:
    """
    Extract net historical trade returns.

    The backtesting engine reports this field as a percentage
    of entry notional.

    Example:
        1.25 means a historical net return of 1.25 percent.
    """

    if isinstance(trades, (str, bytes)):
        raise ValueError(
            "trades must be a sequence of trade records."
        )

    if not isinstance(trades, Sequence):
        raise ValueError(
            "trades must be a sequence."
        )

    records = list(trades)

    if len(records) < 2:
        raise ValueError(
            "At least two completed historical trades are required."
        )

    returns: List[float] = []

    required_field = "net_return_on_entry_notional_pct"

    for index, trade in enumerate(records):

        if not isinstance(trade, Mapping):
            raise ValueError(
                f"Trade record {index} must be a mapping."
            )

        if required_field not in trade:
            raise ValueError(
                f"Trade record {index} is missing "
                f"'{required_field}'."
            )

        value = trade[required_field]

        if not _is_finite_number(value):
            raise ValueError(
                f"Trade return at index {index} must be finite."
            )

        # Convert percentage into decimal return.
        returns.append(
            float(value) / 100.0
        )

    return returns


# ---------------------------------------------------------------------
# PERCENTILE CALCULATION
# ---------------------------------------------------------------------

def _percentile(
    values: Sequence[float],
    percentile: float,
) -> float | None:
    """
    Linearly interpolated empirical percentile.

    percentile:
        Value between zero and one.
    """

    if not values:
        return None

    if not 0 <= percentile <= 1:
        raise ValueError(
            "percentile must be between zero and one."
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
# RANDOM SAMPLING
# ---------------------------------------------------------------------

def _sample_iid(
    rng: random.Random,
    returns: Sequence[float],
    sample_size: int,
) -> List[float]:
    """
    Independently sample historical trade returns with replacement.

    This method does not preserve chronological dependencies.
    """

    return [
        returns[rng.randrange(len(returns))]
        for _ in range(sample_size)
    ]


def _sample_moving_blocks(
    rng: random.Random,
    returns: Sequence[float],
    sample_size: int,
    block_size: int,
) -> List[float]:
    """
    Sample contiguous historical blocks with replacement.

    Blocks do not wrap around the end of the historical sequence.
    The final block is truncated when necessary to reach sample_size.
    """

    historical_count = len(returns)

    if not 1 <= block_size <= historical_count:
        raise ValueError(
            "block_size must not exceed the historical trade count."
        )

    result: List[float] = []

    maximum_start = historical_count - block_size

    while len(result) < sample_size:

        start = rng.randrange(
            maximum_start + 1
        )

        block = returns[
            start:start + block_size
        ]

        remaining = (
            sample_size - len(result)
        )

        result.extend(
            block[:remaining]
        )

    return result


def _generate_sample(
    rng: random.Random,
    returns: Sequence[float],
    sample_size: int,
    method: str,
    block_size: int,
) -> List[float]:

    if method == "iid":

        return _sample_iid(
            rng,
            returns,
            sample_size,
        )

    if method == "moving_block":

        return _sample_moving_blocks(
            rng,
            returns,
            sample_size,
            block_size,
        )

    raise ValueError(
        "Unsupported bootstrap method."
    )


# ---------------------------------------------------------------------
# ONE SIMULATED PATH
# ---------------------------------------------------------------------

def _simulate_path(
    sampled_returns: Sequence[float],
    initial_equity: float,
    exposure_fraction: float,
) -> Dict[str, Any]:
    """
    Compound sampled historical net returns.

    If an outcome exhausts the simulated capital, the path is marked
    as exhausted and remaining observations are not applied.

    This is a simplified accounting convention. It is not a margin,
    liquidation or broker execution model.
    """

    equity = initial_equity

    peak_equity = initial_equity

    maximum_drawdown_pct = 0.0

    ruin_observed = False

    completed_observations = 0

    for trade_return in sampled_returns:

        if equity <= 0:

            equity = 0.0

            ruin_observed = True

            break

        equity_multiplier = (
            1.0
            + exposure_fraction * trade_return
        )

        if equity_multiplier <= 0:

            equity = 0.0

            ruin_observed = True

            break

        equity *= equity_multiplier

        if not isfinite(equity):
            raise ValueError(
                "Simulated equity became non-finite."
            )

        completed_observations += 1

        if equity > peak_equity:
            peak_equity = equity

        if peak_equity > 0:

            drawdown = (
                peak_equity - equity
            ) / peak_equity * 100.0

            maximum_drawdown_pct = max(
                maximum_drawdown_pct,
                drawdown,
            )

    if equity <= 0:
        equity = 0.0
        ruin_observed = True

    total_return_pct = (
        (equity / initial_equity) - 1.0
    ) * 100.0

    return {
        "terminal_equity": equity,

        "total_return_pct": total_return_pct,

        "maximum_drawdown_pct": maximum_drawdown_pct,

        "capital_exhaustion_observed": ruin_observed,

        "completed_trade_observations": (
            completed_observations
        ),
    }


# ---------------------------------------------------------------------
# DISTRIBUTION SUMMARY
# ---------------------------------------------------------------------

def _distribution_summary(
    values: Sequence[float],
) -> Dict[str, float | None]:

    if not values:
        return {
            "mean": None,
            "p05": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p95": None,
        }

    return {
        "mean": sum(values) / len(values),

        "p05": _percentile(values, 0.05),

        "p25": _percentile(values, 0.25),

        "median": _percentile(values, 0.50),

        "p75": _percentile(values, 0.75),

        "p95": _percentile(values, 0.95),
    }


# ---------------------------------------------------------------------
# LOWER-TAIL ANALYSIS
# ---------------------------------------------------------------------

def _calculate_lower_tail(
    returns_pct: Sequence[float],
    confidence_level: float,
) -> Dict[str, Any]:

    threshold = _percentile(
        returns_pct,
        1.0 - confidence_level,
    )

    if threshold is None:
        return {
            "confidence_level": confidence_level,

            "lower_tail_return_pct": None,

            "average_lower_tail_return_pct": None,

            "tail_observations": 0,
        }

    tail = [
        value
        for value in returns_pct
        if value <= threshold
    ]

    average_tail = (
        sum(tail) / len(tail)
        if tail
        else None
    )

    return {
        "confidence_level": confidence_level,

        "lower_tail_return_pct": threshold,

        "average_lower_tail_return_pct": average_tail,

        "tail_observations": len(tail),
    }


# ---------------------------------------------------------------------
# MAIN ENGINE
# ---------------------------------------------------------------------

def run_monte_carlo(
    trades: Sequence[Mapping[str, Any]],
    config: MonteCarloConfig | None = None,
) -> Dict[str, Any]:
    """
    Run reproducible Monte Carlo resampling on historical
    completed trade outcomes.

    Input:
        The 'trades' list from a completed historical backtest.

    Output:
        Aggregate distributions of simulated terminal equity,
        total return and maximum drawdown.

    No generated path is a forecast of future performance.
    """

    if config is None:
        config = MonteCarloConfig()

    settings = _validate_config(config)

    historical_returns = _normalise_trade_returns(
        trades
    )

    if (
        settings["method"] == "moving_block"
        and settings["block_size"] > len(historical_returns)
    ):
        raise ValueError(
            "block_size cannot exceed the number of historical trades."
        )

    rng = random.Random(
        settings["seed"]
    )

    terminal_equities: List[float] = []

    total_returns: List[float] = []

    maximum_drawdowns: List[float] = []

    exhaustion_count = 0

    completed_observation_counts: List[int] = []

    initial_equity = settings["initial_equity"]

    for _ in range(settings["simulations"]):

        sampled_returns = _generate_sample(
            rng=rng,
            returns=historical_returns,
            sample_size=len(historical_returns),
            method=settings["method"],
            block_size=settings["block_size"],
        )

        result = _simulate_path(
            sampled_returns=sampled_returns,
            initial_equity=initial_equity,
            exposure_fraction=settings["exposure_fraction"],
        )

        terminal_equities.append(
            result["terminal_equity"]
        )

        total_returns.append(
            result["total_return_pct"]
        )

        maximum_drawdowns.append(
            result["maximum_drawdown_pct"]
        )

        completed_observation_counts.append(
            result["completed_trade_observations"]
        )

        if result["capital_exhaustion_observed"]:
            exhaustion_count += 1

    # -------------------------------------------------------------
    # Aggregate simulation distributions
    # -------------------------------------------------------------

    terminal_distribution = _distribution_summary(
        terminal_equities
    )

    return_distribution = _distribution_summary(
        total_returns
    )

    drawdown_distribution = _distribution_summary(
        maximum_drawdowns
    )

    lower_tail = _calculate_lower_tail(
        total_returns,
        confidence_level=0.95,
    )

    negative_outcomes = sum(
        value < 0
        for value in total_returns
    )

    flat_outcomes = sum(
        value == 0
        for value in total_returns
    )

    positive_outcomes = sum(
        value > 0
        for value in total_returns
    )

    simulation_count = settings["simulations"]

    return {
        "engine": ENGINE_NAME,

        "version": ENGINE_VERSION,

        "status": "COMPLETED",

        "analysis_type": "HISTORICAL_TRADE_RESAMPLING",

        "summary": {
            "historical_trade_count": len(historical_returns),

            "simulations_completed": simulation_count,

            "initial_equity": initial_equity,

            "mean_terminal_equity": (
                terminal_distribution["mean"]
            ),

            "median_terminal_equity": (
                terminal_distribution["median"]
            ),

            "mean_total_return_pct": (
                return_distribution["mean"]
            ),

            "median_total_return_pct": (
                return_distribution["median"]
            ),

            "positive_outcome_rate_pct": (
                positive_outcomes / simulation_count * 100.0
            ),

            "negative_outcome_rate_pct": (
                negative_outcomes / simulation_count * 100.0
            ),

            "flat_outcome_rate_pct": (
                flat_outcomes / simulation_count * 100.0
            ),

            "capital_exhaustion_rate_pct": (
                exhaustion_count / simulation_count * 100.0
            ),
        },

        "terminal_equity_distribution": (
            terminal_distribution
        ),

        "total_return_distribution_pct": (
            return_distribution
        ),

        "maximum_drawdown_distribution_pct": (
            drawdown_distribution
        ),

        "lower_tail_analysis": lower_tail,

        "sampling": {
            "method": settings["method"],

            "seed": settings["seed"],

            "historical_trade_returns_used": len(
                historical_returns
            ),

            "sampled_observations_per_path": len(
                historical_returns
            ),

            "block_size": (
                settings["block_size"]
                if settings["method"] == "moving_block"
                else None
            ),

            "sampling_with_replacement": True,
        },

        "configuration": {
            "initial_equity": initial_equity,

            "exposure_fraction": (
                settings["exposure_fraction"]
            ),

            "simulations": simulation_count,

            "capital_exhaustion_stops_path": True,

            "net_historical_trade_returns": True,

            "additional_transaction_costs_added": False,
        },

        "data_quality": {
            "historical_trade_returns_finite": True,

            "historical_trade_count": len(
                historical_returns
            ),

            "input_returns_are_net_of_backtest_costs": True,

            "new_market_data_generated": False,

            "missing_trade_returns_interpolated": False,
        },

        "limitations": [
            "This is a resampling analysis of historical trade outcomes.",

            "It is not a forecast or prediction of future performance.",

            "Historical trade returns may not represent future conditions.",

            "IID sampling destroys chronological dependencies.",

            "Moving-block sampling preserves only limited local sequencing.",

            "Block size is an analytical assumption, not an objectively optimal value.",

            "Regime changes and structural market changes are not predicted.",

            "Historical costs are assumed to be included in supplied net trade returns.",

            "No additional costs are added during resampling.",

            "Capital exhaustion is a simplified accounting convention.",

            "No margin, liquidation or broker execution model is included.",

            "Small historical samples can produce unstable distributions.",

            "No trading recommendations or live execution are provided.",
        ],
    }


# ---------------------------------------------------------------------
# DESCRIPTIVE ALIAS
# ---------------------------------------------------------------------

def analyse_monte_carlo(
    trades: Sequence[Mapping[str, Any]],
    config: MonteCarloConfig | None = None,
) -> Dict[str, Any]:

    return run_monte_carlo(
        trades=trades,
        config=config,
    )