
"""
PLAYBOY EA - Historical Analysis Orchestrator
Version: 1.0.0

Coordinates the existing historical analysis engines.
Offline historical analysis only. No live execution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any, Dict, List

from .candlestick_patterns import analyse_candlestick_patterns
from .correlation import analyse_cross_market_correlation
from .data_quality import analyse_data_quality
from .hybrid_intelligence import analyse_hybrid_intelligence
from .market_data import Candle, validate_candles
from .market_regime import analyse_market_regime
from .market_statistics import analyse_market_statistics
from .momentum_divergence import analyse_momentum_divergence
from .session_analysis import analyse_market_sessions
from .support_resistance import analyse_support_resistance
from .volume_analysis import analyse_volume


ENGINE_NAME = "PLAYBOY EA Historical Analysis Orchestrator"
ENGINE_VERSION = "1.0.0"


@dataclass(frozen=True)
class HistoricalAnalysisConfig:
    liquidity_tolerance: float
    analysis_timezone: str = "America/New_York"
    left_bars: int = 2
    right_bars: int = 2
    minimum_touches: int = 2
    minimum_penetration: float = 0.0
    minimum_displacement_atr: float = 0.5
    minimum_fvg_atr: float = 0.0
    fibonacci_confluence_tolerance: float = 0.0
    agreement_threshold: float = 0.60
    minimum_directional_observations: int = 2
    event_limit: int = 100


def _normalise_primary_candles(
    candles: Sequence[Candle],
) -> List[Candle]:

    if isinstance(candles, (str, bytes)):
        raise ValueError("candles must be a sequence of Candle objects.")

    if not isinstance(candles, Sequence):
        raise ValueError("candles must be a sequence.")

    data = list(candles)

    if len(data) < 2:
        raise ValueError("At least two historical candles are required.")

    validate_candles(data)

    return data


def _validate_config(
    config: HistoricalAnalysisConfig,
) -> None:

    if not isinstance(config, HistoricalAnalysisConfig):
        raise ValueError(
            "config must be a HistoricalAnalysisConfig instance."
        )

    tolerance = config.liquidity_tolerance

    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError(
            "liquidity_tolerance must be finite and non-negative."
        )


def _build_correlation_input(
    primary_candles: Sequence[Candle],
    additional_market_data: Mapping[str, Sequence[Candle]] | None,
) -> Dict[str, Sequence[Candle]] | None:

    if additional_market_data is None:
        return None

    if not isinstance(additional_market_data, Mapping):
        raise ValueError(
            "additional_market_data must be a symbol-to-candles mapping."
        )

    if not additional_market_data:
        raise ValueError(
            "additional_market_data cannot be empty when supplied."
        )

    primary_symbol = primary_candles[-1].symbol.strip().upper()

    normalised: Dict[str, Sequence[Candle]] = {}

    for raw_symbol, series in additional_market_data.items():

        if not isinstance(raw_symbol, str) or not raw_symbol.strip():
            raise ValueError(
                "Additional market-data keys must be non-empty symbols."
            )

        symbol = raw_symbol.strip().upper()

        if symbol == primary_symbol:
            raise ValueError(
                "Do not include the primary symbol in "
                "additional_market_data; it is added automatically."
            )

        if symbol in normalised:
            raise ValueError(
                f"Duplicate additional market-data symbol: {symbol}."
            )

        normalised[symbol] = series

    normalised[primary_symbol] = primary_candles

    if len(normalised) < 2:
        raise ValueError(
            "At least two instruments are required for correlation."
        )

    return normalised


def run_historical_analysis(
    candles: Sequence[Candle],
    config: HistoricalAnalysisConfig,
    *,
    timeframe_data: Mapping[str, Sequence[Candle]] | None = None,
    additional_market_data: Mapping[str, Sequence[Candle]] | None = None,
) -> Dict[str, Any]:
    """
    Run the coordinated historical-analysis pipeline.

    timeframe_data:
        Optional additional timeframes for the primary instrument.

    additional_market_data:
        Optional other instruments for historical correlation.
        The primary instrument is added automatically.
    """

    _validate_config(config)

    data = _normalise_primary_candles(candles)

    latest = data[-1]

    # 1. Historical data-quality analysis.
    data_quality_report = analyse_data_quality(
        candles=data,
        event_limit=config.event_limit,
    )

    # 2. Integrated market, SMC, ICT and Fibonacci analysis.
    hybrid_report = analyse_hybrid_intelligence(
        candles=data,
        liquidity_tolerance=config.liquidity_tolerance,
        timeframe_data=timeframe_data,
        analysis_timezone=config.analysis_timezone,
        left=config.left_bars,
        right=config.right_bars,
        minimum_touches=config.minimum_touches,
        minimum_penetration=config.minimum_penetration,
        minimum_displacement_atr=config.minimum_displacement_atr,
        minimum_fvg_atr=config.minimum_fvg_atr,
        fibonacci_confluence_tolerance=(
            config.fibonacci_confluence_tolerance
        ),
        agreement_threshold=config.agreement_threshold,
        minimum_directional_observations=(
            config.minimum_directional_observations
        ),
        event_limit=config.event_limit,
    )

    # 3. Independent descriptive analysis engines.
    candlestick_report = analyse_candlestick_patterns(
        candles=data,
        event_limit=config.event_limit,
    )

    momentum_divergence_report = analyse_momentum_divergence(
        candles=data,
        left_bars=config.left_bars,
        right_bars=config.right_bars,
        event_limit=config.event_limit,
    )

    market_regime_report = analyse_market_regime(
        candles=data,
    )

    support_resistance_report = analyse_support_resistance(
        candles=data,
        tolerance=config.liquidity_tolerance,
        left=config.left_bars,
        right=config.right_bars,
        minimum_touches=config.minimum_touches,
        event_limit=config.event_limit,
    )

    volume_report = analyse_volume(
        candles=data,
        event_limit=config.event_limit,
    )

    session_report = analyse_market_sessions(
        candles=data,
        history_limit=config.event_limit,
    )

    market_statistics_report = analyse_market_statistics(
        candles=data,
        event_limit=config.event_limit,
    )

    # 4. Optional cross-market correlation.
    correlation_input = _build_correlation_input(
        primary_candles=data,
        additional_market_data=additional_market_data,
    )

    correlation_report = None

    if correlation_input is not None:
        correlation_report = analyse_cross_market_correlation(
            market_data=correlation_input,
        )

    # 5. Assemble the unified report.
    engine_reports: Dict[str, Any] = {
        "data_quality": data_quality_report,
        "hybrid_intelligence": hybrid_report,
        "candlestick_patterns": candlestick_report,
        "momentum_divergence": momentum_divergence_report,
        "market_regime": market_regime_report,
        "support_resistance": support_resistance_report,
        "volume_analysis": volume_report,
        "market_sessions": session_report,
        "market_statistics": market_statistics_report,
    }

    if correlation_report is not None:
        engine_reports["cross_market_correlation"] = (
            correlation_report
        )

    engine_components = [
        "data_quality",
        "market_analysis",
        "smart_money_concepts",
        "ict",
        "fibonacci",
        "candlestick_patterns",
        "momentum_divergence",
        "market_regime",
        "support_resistance",
        "volume_analysis",
        "market_sessions",
        "market_statistics",
    ]

    if timeframe_data is not None:
        engine_components.append("multi_timeframe")

    if correlation_report is not None:
        engine_components.append("cross_market_correlation")

    limitations = [
        "All reports describe the supplied historical dataset; they do not forecast future market behaviour.",
        "The final supplied candle may still be incomplete.",
        "Retrospective zone states must not be treated as information available at earlier timestamps.",
        "Point-in-time studies should rerun analysis on chronological candle prefixes to prevent look-ahead bias.",
        "The hybrid directional agreement ratio is descriptive, not a probability or confidence score.",
        "Cross-market correlation is omitted unless additional instrument datasets are supplied.",
        "A trained machine-learning model is not created or implied by this orchestration layer.",
    ]

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "status": "COMPLETED",
        "scope": "HISTORICAL_ANALYSIS_ONLY",
        "live_execution": False,
        "trade_instructions": False,

        "instrument": {
            "symbol": latest.symbol.strip().upper(),
            "timeframe": latest.timeframe.strip().upper(),
            "candle_count": len(data),
            "first_timestamp": data[0].timestamp,
            "latest_timestamp": latest.timestamp,
            "latest_close": float(latest.close),
        },

        "engine_reports": engine_reports,

        "diagnostics": {
            "input_validation": "PASSED",
            "analysis_groups_completed": len(engine_reports),
            "engine_components_included": engine_components,
            "engine_component_count": len(engine_components),
            "multi_timeframe_data_supplied": (
                timeframe_data is not None
            ),
            "cross_market_data_supplied": (
                correlation_report is not None
            ),
            "machine_learning_status": "NOT_TRAINED_OR_CONNECTED",
        },

        "configuration": {
            "liquidity_tolerance": config.liquidity_tolerance,
            "analysis_timezone": config.analysis_timezone,
            "left_bars": config.left_bars,
            "right_bars": config.right_bars,
            "minimum_touches": config.minimum_touches,
            "minimum_penetration": config.minimum_penetration,
            "minimum_displacement_atr": config.minimum_displacement_atr,
            "minimum_fvg_atr": config.minimum_fvg_atr,
            "fibonacci_confluence_tolerance": (
                config.fibonacci_confluence_tolerance
            ),
            "agreement_threshold": config.agreement_threshold,
            "minimum_directional_observations": (
                config.minimum_directional_observations
            ),
            "event_limit": config.event_limit,
        },

        "limitations": limitations,
    }


# American-English alias.
run_historical_analysis_report = run_historical_analysis
