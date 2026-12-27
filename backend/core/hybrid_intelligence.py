"""
PLAYBOY EA - Hybrid Historical Intelligence Engine
Version: 1.0.0

Integrates:
- Unified technical market analysis
- Smart Money Concepts
- ICT historical context
- Fibonacci historical structure
- Multi-timeframe analysis

This engine produces a transparent evidence-alignment report.

It does not execute trades, predict guaranteed outcomes,
or generate instructions to enter a trade.
"""

from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Real

from .market_data import Candle, validate_candles
from .market_analysis import analyse_market
from .smc import analyse_smc
from .ict import analyse_ict
from .fibonacci import analyse_fibonacci


ENGINE_NAME = "PLAYBOY EA HYBRID INTELLIGENCE ENGINE"
ENGINE_VERSION = "1.0.0"

DIRECTIONAL_VALUES = ("BULLISH", "BEARISH")


# =========================================================
# VALIDATION
# =========================================================

def _validate_integer(
    name: str,
    value: int,
    minimum: int = 1,
    maximum: int | None = None,
) -> int:
    """Validate an integer configuration value."""

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
        or (
            maximum is not None
            and value > maximum
        )
    ):
        if maximum is None:
            requirement = f"at least {minimum}"
        else:
            requirement = f"between {minimum} and {maximum}"

        raise ValueError(
            f"{name} must be an integer {requirement}"
        )

    return value


def _validate_number(
    name: str,
    value: Real,
    minimum: float = 0.0,
) -> float:
    """Validate a finite numerical configuration value."""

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


def _validate_candle_data(
    candles: Sequence[Candle],
) -> list[Candle]:
    """Validate one chronological candle dataset."""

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
            "Every dataset item must be a Candle object"
        )

    validate_candles(data)

    return data


def _validate_timezone(value: str) -> str:
    """Validate the timezone argument's basic format."""

    if (
        not isinstance(value, str)
        or not value.strip()
    ):
        raise ValueError(
            "analysis_timezone must be a non-empty IANA timezone"
        )

    return value.strip()


# =========================================================
# DIRECTION NORMALISATION
# =========================================================

def _normalise_direction(value) -> str:
    """
    Convert engine-specific classifications into
    a consistent directional evidence category.
    """

    if not isinstance(value, str):
        return "UNAVAILABLE"

    direction = value.strip().upper()

    if direction == "BULLISH":
        return "BULLISH"

    if direction == "BEARISH":
        return "BEARISH"

    if direction in {
        "NEUTRAL",
        "MIXED",
        "MIXED_MOMENTUM",
        "MIXED_HISTORICAL_CONTEXT",
    }:
        return "NEUTRAL"

    if direction in {
        "BULLISH_ALIGNMENT",
        "BULLISH_HISTORICAL_ALIGNMENT",
    }:
        return "BULLISH"

    if direction in {
        "BEARISH_ALIGNMENT",
        "BEARISH_HISTORICAL_ALIGNMENT",
    }:
        return "BEARISH"

    return "UNAVAILABLE"


def _daily_displacement_direction(
    displacement,
) -> tuple[str, str]:
    """Classify the sign of historical daily displacement."""

    if (
        isinstance(displacement, bool)
        or not isinstance(displacement, Real)
        or not isfinite(float(displacement))
    ):
        return (
            "UNAVAILABLE",
            "Daily displacement is unavailable.",
        )

    value = float(displacement)

    if value > 0:
        return (
            "BULLISH",
            "The latest observed daily close is above its recorded open.",
        )

    if value < 0:
        return (
            "BEARISH",
            "The latest observed daily close is below its recorded open.",
        )

    return (
        "NEUTRAL",
        "The latest observed daily displacement is zero.",
    )


# =========================================================
# EVIDENCE CONSTRUCTION
# =========================================================

def _build_evidence(
    name: str,
    source: str,
    direction: str,
    observation: str,
) -> dict:
    """Create one standardised evidence record."""

    return {
        "name": name,
        "source": source,
        "direction": direction,
        "observation": observation,
    }


def _build_directional_summary(
    evidence: list[dict],
    agreement_threshold: float,
    minimum_observations: int,
) -> dict:
    """
    Calculate descriptive directional agreement.

    The agreement ratio measures how many directional
    observations support the most common direction.

    It is NOT a probability or forecast.
    """

    counts = {
        "BULLISH": 0,
        "BEARISH": 0,
        "NEUTRAL": 0,
        "UNAVAILABLE": 0,
    }

    for item in evidence:
        direction = item["direction"]

        if direction not in counts:
            direction = "UNAVAILABLE"

        counts[direction] += 1

    directional_count = (
        counts["BULLISH"] + counts["BEARISH"]
    )

    if directional_count:
        dominant_count = max(
            counts["BULLISH"],
            counts["BEARISH"],
        )

        agreement_ratio = (
            dominant_count / directional_count
        )
    else:
        agreement_ratio = 0.0

    if directional_count < minimum_observations:

        context = "INSUFFICIENT_DIRECTIONAL_EVIDENCE"
        dominant_direction = "NONE"

    elif agreement_ratio < agreement_threshold:

        context = "MIXED_HISTORICAL_CONTEXT"
        dominant_direction = "NONE"

    elif counts["BULLISH"] > counts["BEARISH"]:

        context = "BULLISH_HISTORICAL_ALIGNMENT"
        dominant_direction = "BULLISH"

    elif counts["BEARISH"] > counts["BULLISH"]:

        context = "BEARISH_HISTORICAL_ALIGNMENT"
        dominant_direction = "BEARISH"

    else:

        context = "MIXED_HISTORICAL_CONTEXT"
        dominant_direction = "NONE"

    return {
        "context": context,
        "dominant_direction": dominant_direction,

        "directional_observations": directional_count,

        "minimum_observations_required": (
            minimum_observations
        ),

        "direction_counts": counts,

        "agreement_ratio": round(
            agreement_ratio,
            4,
        ),

        "agreement_threshold": agreement_threshold,

        "agreement_definition": (
            "Share of available directional observations "
            "supporting the dominant direction. "
            "This is not a probability, confidence score, "
            "or forecast."
        ),
    }


# =========================================================
# SUPPORTING HISTORICAL CONTEXT
# =========================================================

def _build_supporting_context(
    market_report: dict,
    smc_report: dict,
    ict_report: dict,
    fibonacci_report: dict,
    candle_count: int,
) -> dict:
    """Collect supporting historical observations."""

    liquidity = market_report.get(
        "liquidity_analysis",
        {},
    )

    latest_sweep = liquidity.get(
        "latest_historical_sweep"
    )

    sweep_age = None

    if isinstance(latest_sweep, Mapping):

        sweep_index = latest_sweep.get(
            "candle_index"
        )

        if (
            isinstance(sweep_index, int)
            and not isinstance(sweep_index, bool)
            and 0 <= sweep_index < candle_count
        ):
            sweep_age = (
                candle_count - 1 - sweep_index
            )

    order_blocks = smc_report.get(
        "order_blocks",
        {},
    )

    fair_value_gaps = smc_report.get(
        "fair_value_gaps",
        {},
    )

    fib_leg = fibonacci_report.get(
        "latest_leg"
    )

    nearest_fibonacci = None

    if isinstance(fib_leg, Mapping):

        price_context = fib_leg.get(
            "current_price_context",
            {},
        )

        if isinstance(price_context, Mapping):

            nearest_fibonacci = price_context.get(
                "nearest_fibonacci_level"
            )

    return {
        "liquidity": {
            "total_levels": liquidity.get(
                "total_levels",
                0,
            ),

            "total_historical_sweeps": liquidity.get(
                "total_historical_sweeps",
                0,
            ),

            "latest_historical_sweep": latest_sweep,

            "latest_sweep_age_in_bars": sweep_age,
        },

        "smart_money_concepts": {
            "order_block_total": order_blocks.get(
                "total",
                0,
            ),

            "bullish_order_blocks": order_blocks.get(
                "bullish_count",
                0,
            ),

            "bearish_order_blocks": order_blocks.get(
                "bearish_count",
                0,
            ),

            "fair_value_gap_total": fair_value_gaps.get(
                "total",
                0,
            ),

            "bullish_fair_value_gaps": fair_value_gaps.get(
                "bullish_count",
                0,
            ),

            "bearish_fair_value_gaps": fair_value_gaps.get(
                "bearish_count",
                0,
            ),
        },

        "ict": {
            "active_kill_zones": ict_report.get(
                "kill_zones",
                {},
            ).get(
                "active_at_latest_candle",
                [],
            ),

            "previous_day_levels": ict_report.get(
                "previous_day_levels",
                {},
            ),

            "previous_week_levels": ict_report.get(
                "previous_week_levels",
                {},
            ),

            "dealing_range": ict_report.get(
                "dealing_range"
            ),
        },

        "fibonacci": {
            "latest_leg_available": (
                fib_leg is not None
            ),

            "nearest_historical_level": nearest_fibonacci,
        },
    }


# =========================================================
# MAIN HYBRID INTELLIGENCE ENGINE
# =========================================================

def analyse_hybrid_intelligence(
    candles: Sequence[Candle],
    liquidity_tolerance: float,
    timeframe_data: Mapping[str, Sequence[Candle]] | None = None,
    analysis_timezone: str = "America/New_York",
    left: int = 2,
    right: int = 2,
    minimum_touches: int = 2,
    minimum_penetration: float = 0.0,
    minimum_displacement_atr: float = 0.5,
    minimum_fvg_atr: float = 0.0,
    fibonacci_confluence_tolerance: float = 0.0,
    agreement_threshold: float = 0.60,
    minimum_directional_observations: int = 2,
    event_limit: int = 100,
) -> dict:
    """
    Run integrated historical intelligence analysis.

    The engine combines independent analytical modules
    and reports where their historical observations agree.

    It does not generate trade instructions.

    For point-in-time historical simulation, run the engine
    on candle prefixes ending at each historical timestamp.
    This prevents retrospective zone states from being
    mistaken for information available earlier.
    """

    # -----------------------------------------------------
    # 1. Validate configuration
    # -----------------------------------------------------

    data = _validate_candle_data(candles)

    liquidity_tolerance = _validate_number(
        "liquidity_tolerance",
        liquidity_tolerance,
    )

    minimum_penetration = _validate_number(
        "minimum_penetration",
        minimum_penetration,
    )

    minimum_displacement_atr = _validate_number(
        "minimum_displacement_atr",
        minimum_displacement_atr,
    )

    minimum_fvg_atr = _validate_number(
        "minimum_fvg_atr",
        minimum_fvg_atr,
    )

    fibonacci_confluence_tolerance = _validate_number(
        "fibonacci_confluence_tolerance",
        fibonacci_confluence_tolerance,
    )

    if (
        isinstance(agreement_threshold, bool)
        or not isinstance(agreement_threshold, Real)
        or not isfinite(float(agreement_threshold))
        or not 0.50 < float(agreement_threshold) <= 1.0
    ):
        raise ValueError(
            "agreement_threshold must be greater than 0.50 "
            "and no greater than 1.0"
        )

    agreement_threshold = float(
        agreement_threshold
    )

    left = _validate_integer(
        "left",
        left,
    )

    right = _validate_integer(
        "right",
        right,
    )

    minimum_touches = _validate_integer(
        "minimum_touches",
        minimum_touches,
        minimum=2,
    )

    minimum_directional_observations = _validate_integer(
        "minimum_directional_observations",
        minimum_directional_observations,
        minimum=1,
        maximum=5,
    )

    event_limit = _validate_integer(
        "event_limit",
        event_limit,
    )

    analysis_timezone = _validate_timezone(
        analysis_timezone
    )

    # -----------------------------------------------------
    # 2. Run unified technical market analysis
    # -----------------------------------------------------

    market_report = analyse_market(
        candles=data,
        liquidity_tolerance=liquidity_tolerance,
        timeframe_data=timeframe_data,
        left=left,
        right=right,
        minimum_touches=minimum_touches,
        minimum_penetration=minimum_penetration,
        event_limit=event_limit,
    )

    # -----------------------------------------------------
    # 3. Run Smart Money Concepts analysis
    # -----------------------------------------------------

    smc_report = analyse_smc(
        candles=data,
        left_bars=left,
        right_bars=right,
        minimum_displacement_atr=(
            minimum_displacement_atr
        ),
        minimum_fvg_atr=minimum_fvg_atr,
        event_limit=event_limit,
    )

    # -----------------------------------------------------
    # 4. Run ICT historical context analysis
    # -----------------------------------------------------

    ict_report = analyse_ict(
        candles=data,
        analysis_timezone=analysis_timezone,
        left=left,
        right=right,
        event_limit=event_limit,
    )

    # -----------------------------------------------------
    # 5. Run Fibonacci historical analysis
    # -----------------------------------------------------

    fibonacci_report = analyse_fibonacci(
        candles=data,
        left=left,
        right=right,
        confluence_tolerance=(
            fibonacci_confluence_tolerance
        ),
        history_limit=event_limit,
    )

    # -----------------------------------------------------
    # 6. Extract directional observations
    # -----------------------------------------------------

    technical_trend = (
        market_report
        .get("trend_analysis", {})
        .get("classification")
    )

    structural_trend = (
        smc_report
        .get("structure", {})
        .get("final_structural_trend")
    )

    multi_timeframe_context = (
        market_report
        .get("market_context", {})
        .get("multi_timeframe_context")
    )

    latest_fibonacci_leg = (
        fibonacci_report.get("latest_leg")
    )

    fibonacci_direction = None

    if isinstance(latest_fibonacci_leg, Mapping):
        fibonacci_direction = latest_fibonacci_leg.get(
            "direction"
        )

    daily_displacement = (
        ict_report
        .get("daily_open", {})
        .get("displacement")
    )

    daily_direction, daily_observation = (
        _daily_displacement_direction(
            daily_displacement
        )
    )

    # -----------------------------------------------------
    # 7. Build evidence ledger
    # -----------------------------------------------------

    evidence = [

        _build_evidence(
            name="Technical Trend",
            source="Unified Market Analysis",
            direction=_normalise_direction(
                technical_trend
            ),
            observation=(
                f"Historical EMA and price alignment: "
                f"{technical_trend or 'UNAVAILABLE'}"
            ),
        ),

        _build_evidence(
            name="Market Structure",
            source="Smart Money Concepts",
            direction=_normalise_direction(
                structural_trend
            ),
            observation=(
                "Final historical structural trend: "
                f"{structural_trend or 'UNAVAILABLE'}"
            ),
        ),

        _build_evidence(
            name="Multi-Timeframe Context",
            source="Multi-Timeframe Analysis",
            direction=_normalise_direction(
                multi_timeframe_context
            ),
            observation=(
                "Cross-timeframe historical context: "
                f"{multi_timeframe_context or 'UNAVAILABLE'}"
            ),
        ),

        _build_evidence(
            name="Fibonacci Swing Structure",
            source="Fibonacci Analysis",
            direction=_normalise_direction(
                fibonacci_direction
            ),
            observation=(
                "Latest confirmed Fibonacci swing leg: "
                f"{fibonacci_direction or 'UNAVAILABLE'}"
            ),
        ),

        _build_evidence(
            name="ICT Daily Displacement",
            source="ICT Historical Context",
            direction=daily_direction,
            observation=daily_observation,
        ),
    ]

    # -----------------------------------------------------
    # 8. Calculate descriptive evidence alignment
    # -----------------------------------------------------

    directional_summary = _build_directional_summary(
        evidence=evidence,
        agreement_threshold=agreement_threshold,
        minimum_observations=(
            minimum_directional_observations
        ),
    )

    # -----------------------------------------------------
    # 9. Build supporting historical context
    # -----------------------------------------------------

    supporting_context = _build_supporting_context(
        market_report=market_report,
        smc_report=smc_report,
        ict_report=ict_report,
        fibonacci_report=fibonacci_report,
        candle_count=len(data),
    )

    latest = data[-1]

    # -----------------------------------------------------
    # 10. Build warnings and limitations
    # -----------------------------------------------------

    limitations = [
        (
            "This is historical analysis. "
            "Directional agreement does not predict future prices."
        ),
        (
            "The agreement ratio is a descriptive measure of "
            "available directional observations, not a probability."
        ),
        (
            "SMC and ICT zone states are evaluated retrospectively "
            "through the final supplied candle."
        ),
        (
            "For point-in-time simulation, re-run the analysis "
            "on historical candle prefixes."
        ),
        (
            "The engine does not independently determine whether "
            "the final supplied candle is fully closed."
        ),
        (
            "A machine-learning model has not been trained or "
            "connected to this deterministic integration layer."
        ),
    ]

    if timeframe_data is None:
        limitations.append(
            "No additional timeframe datasets were supplied. "
            "Multi-timeframe alignment is unavailable."
        )

    # -----------------------------------------------------
    # 11. Return complete historical intelligence report
    # -----------------------------------------------------

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,

        "scope": "HISTORICAL_ANALYSIS_ONLY",
        "live_execution": False,

        "intelligence_mode": (
            "DETERMINISTIC_MULTI_ENGINE_CONFLUENCE"
        ),

        "machine_learning_status": (
            "NOT_TRAINED_OR_CONNECTED"
        ),

        "instrument": {
            "symbol": latest.symbol.strip().upper(),
            "timeframe": latest.timeframe.strip().upper(),
            "candle_count": len(data),
            "first_timestamp": data[0].timestamp,
            "latest_timestamp": latest.timestamp,
            "latest_close": float(latest.close),
        },

        "historical_context": directional_summary,

        "evidence": evidence,

        "supporting_context": supporting_context,

        "engine_reports": {
            "market_analysis": market_report,
            "smart_money_concepts": smc_report,
            "ict": ict_report,
            "fibonacci": fibonacci_report,
        },

        "configuration": {
            "analysis_timezone": analysis_timezone,
            "left": left,
            "right": right,
            "liquidity_tolerance": liquidity_tolerance,
            "minimum_touches": minimum_touches,
            "minimum_penetration": minimum_penetration,
            "minimum_displacement_atr": (
                minimum_displacement_atr
            ),
            "minimum_fvg_atr": minimum_fvg_atr,
            "fibonacci_confluence_tolerance": (
                fibonacci_confluence_tolerance
            ),
            "agreement_threshold": agreement_threshold,
            "minimum_directional_observations": (
                minimum_directional_observations
            ),
            "event_limit": event_limit,
        },

        "diagnostics": {
            "status": "ANALYSIS_COMPLETED",
            "input_validation": "PASSED",
            "engine_count": 4,
            "evidence_count": len(evidence),
            "directional_evidence_count": (
                directional_summary[
                    "directional_observations"
                ]
            ),
            "warnings": [],
            "limitations": limitations,
            "no_trade_instruction": True,
        },

        "interpretation": (
            "This report combines historical technical, structural, "
            "ICT and Fibonacci observations. It identifies agreement "
            "and disagreement between analytical methods. It does "
            "not provide a forecast, probability, entry instruction "
            "or guarantee of future market behaviour."
        ),
    }


# American-English alias.
analyze_hybrid_intelligence = analyse_hybrid_intelligence