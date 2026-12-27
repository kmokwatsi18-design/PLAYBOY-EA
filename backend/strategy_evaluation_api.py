"""
PLAYBOY EA - Historical Strategy Evaluation API
Version: 1.1.0

Historical walk-forward strategy evaluation.

Uses:
    - Persistent historical market storage.
    - Historical exposure events.
    - Walk-forward validation.
    - Historical backtesting.
    - Configurable simulation costs.

Historical research only.
No live market feed.
No broker connectivity.
No real-money execution.
"""

from __future__ import annotations

import logging
import re
import sqlite3

from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.core.backtesting import (
    BacktestConfig,
    ExposureEvent,
)

from backend.core.strategy_evaluation import (
    ENGINE_NAME as EVALUATION_ENGINE_NAME,
    ENGINE_VERSION as EVALUATION_ENGINE_VERSION,
    MAX_EVALUATION_CANDLES,
    evaluate_walk_forward_strategy,
)

from backend.core.walk_forward import WalkForwardConfig

from backend.core.market_data import SUPPORTED_TIMEFRAMES

from backend.storage_api import get_store


# ============================================================
# CONFIGURATION
# ============================================================

API_NAME = "PLAYBOY EA Historical Strategy Evaluation API"
API_VERSION = "1.1.0"

MAX_EXPOSURE_EVENTS = 50_000

SYMBOL_PATTERN = re.compile(
    r"^[A-Z0-9][A-Z0-9._-]{2,19}$"
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/strategy-evaluation",
    tags=["Historical Strategy Evaluation"],
)


# ============================================================
# REQUEST MODELS
# ============================================================

class ExposureEventInput(BaseModel):
    """
    Externally supplied historical exposure event.

    signal_index:
        Full historical candle index at which the decision
        is considered known.

    target_position:
        1  = hypothetical long exposure.
        0  = flat exposure.
        -1 = hypothetical short exposure.
    """

    signal_index: int = Field(
        ge=0,
        strict=True,
    )

    target_position: int = Field(
        ge=-1,
        le=1,
        strict=True,
    )

    class Config:
        extra = "forbid"


class StrategyEvaluationRequest(BaseModel):
    """Configuration for historical strategy evaluation."""

    symbol: str = Field(
        min_length=3,
        max_length=20,
    )

    timeframe: str = Field(
        min_length=2,
        max_length=3,
    )

    events: List[ExposureEventInput] = Field(
        min_items=1,
        max_items=MAX_EXPOSURE_EVENTS,
    )

    # --------------------------------------------------------
    # Walk-forward configuration
    # --------------------------------------------------------

    train_size: int = Field(
        ge=1,
        strict=True,
    )

    validation_size: int = Field(
        ge=1,
        strict=True,
    )

    test_size: int = Field(
        ge=2,
        strict=True,
    )

    step_size: Optional[int] = Field(
        default=None,
        ge=1,
    )

    gap_size: int = Field(
        default=0,
        ge=0,
        strict=True,
    )

    mode: str = Field(
        default="rolling",
        min_length=1,
        max_length=20,
    )

    # --------------------------------------------------------
    # Historical data selection
    # --------------------------------------------------------

    start_timestamp: Optional[str] = Field(
        default=None,
        max_length=64,
    )

    end_timestamp: Optional[str] = Field(
        default=None,
        max_length=64,
    )

    # --------------------------------------------------------
    # Hypothetical backtesting configuration
    # --------------------------------------------------------

    initial_equity: float = Field(
        default=10_000.0,
        gt=0,
        allow_inf_nan=False,
    )

    exposure_fraction: float = Field(
        default=1.0,
        gt=0,
        le=1.0,
        allow_inf_nan=False,
    )

    spread_bps: float = Field(
        default=1.0,
        ge=0,
        allow_inf_nan=False,
    )

    slippage_bps: float = Field(
        default=0.5,
        ge=0,
        allow_inf_nan=False,
    )

    commission_bps: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )

    class Config:
        extra = "forbid"


# ============================================================
# INPUT NORMALISATION
# ============================================================

def _normalise_symbol(symbol: str) -> str:
    """Validate and normalise a financial instrument symbol."""

    if not isinstance(symbol, str):
        raise HTTPException(
            status_code=422,
            detail="Instrument symbol must be text.",
        )

    value = symbol.strip().upper()

    if not SYMBOL_PATTERN.fullmatch(value):
        raise HTTPException(
            status_code=422,
            detail="Invalid instrument symbol.",
        )

    return value


def _normalise_timeframe(timeframe: str) -> str:
    """Validate a supported historical timeframe."""

    if not isinstance(timeframe, str):
        raise HTTPException(
            status_code=422,
            detail="Timeframe must be text.",
        )

    value = timeframe.strip().upper()

    if value not in SUPPORTED_TIMEFRAMES:
        raise HTTPException(
            status_code=422,
            detail="Unsupported historical timeframe.",
        )

    return value


# ============================================================
# HISTORICAL DATA ACCESS
# ============================================================

def _load_historical_candles(
    symbol: str,
    timeframe: str,
    start_timestamp: Optional[str],
    end_timestamp: Optional[str],
):
    """Retrieve historical candles from persistent storage."""

    try:
        candles = get_store().fetch_candles(
            symbol=symbol,
            timeframe=timeframe,
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
            limit=MAX_EVALUATION_CANDLES + 1,
        )

    except HTTPException:
        raise

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except (
        OSError,
        sqlite3.Error,
        RuntimeError,
    ) as exc:
        logger.exception(
            "Historical data retrieval failed."
        )

        raise HTTPException(
            status_code=503,
            detail="Historical market data is unavailable.",
        ) from exc

    if not candles:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No historical candles found for "
                f"{symbol} {timeframe}."
            ),
        )

    if len(candles) > MAX_EVALUATION_CANDLES:
        raise HTTPException(
            status_code=413,
            detail=(
                "Historical dataset exceeds the "
                f"{MAX_EVALUATION_CANDLES} candle limit."
            ),
        )

    if len(candles) < 2:
        raise HTTPException(
            status_code=422,
            detail="At least two historical candles are required.",
        )

    return candles


# ============================================================
# EXPOSURE EVENT CONVERSION
# ============================================================

def _convert_events(
    rows: List[ExposureEventInput],
) -> List[ExposureEvent]:
    """Convert validated API records to engine events."""

    if not isinstance(rows, list) or not rows:
        raise ValueError(
            "At least one exposure event is required."
        )

    if len(rows) > MAX_EXPOSURE_EVENTS:
        raise ValueError(
            f"Maximum exposure event count is {MAX_EXPOSURE_EVENTS}."
        )

    events = []

    for row in rows:

        events.append(
            ExposureEvent(
                signal_index=row.signal_index,
                target_position=row.target_position,
            )
        )

    return events


# ============================================================
# CONFIGURATION CONVERSION
# ============================================================

def _build_walk_forward_config(
    request: StrategyEvaluationRequest,
) -> WalkForwardConfig:

    mode = request.mode.strip().lower()

    if mode not in ("rolling", "expanding"):
        raise ValueError(
            "Walk-forward mode must be rolling or expanding."
        )

    return WalkForwardConfig(
        train_size=request.train_size,
        validation_size=request.validation_size,
        test_size=request.test_size,
        step_size=request.step_size,
        gap_size=request.gap_size,
        mode=mode,
    )


def _build_backtest_config(
    request: StrategyEvaluationRequest,
) -> BacktestConfig:

    return BacktestConfig(
        initial_equity=request.initial_equity,
        exposure_fraction=request.exposure_fraction,
        spread_bps=request.spread_bps,
        slippage_bps=request.slippage_bps,
        commission_bps=request.commission_bps,
    )


# ============================================================
# CAPABILITIES
# ============================================================

@router.get("/capabilities")
def strategy_evaluation_capabilities() -> dict:

    return {
        "api": API_NAME,
        "api_version": API_VERSION,

        "engine": EVALUATION_ENGINE_NAME,
        "engine_version": EVALUATION_ENGINE_VERSION,

        "status": "AVAILABLE",

        "scope": (
            "HISTORICAL_WALK_FORWARD_EVALUATION_ONLY"
        ),

        "endpoint": (
            "POST /api/strategy-evaluation/walk-forward"
        ),

        "historical_data_source": (
            "PERSISTENT_SQLITE_MARKET_STORAGE"
        ),

        "evaluation_method": (
            "CHRONOLOGICAL_WALK_FORWARD_TEST_WINDOWS"
        ),

        "features": [
            "rolling_walk_forward_evaluation",
            "expanding_walk_forward_evaluation",
            "chronological_training_validation_test_splits",
            "embargo_gap_support",
            "non_overlapping_test_windows",
            "historical_exposure_event_validation",
            "test_fold_backtesting",
            "fold_level_performance_statistics",
            "pooled_test_trade_statistics",
            "spread_and_slippage_assumptions",
            "commission_assumptions",
            "excluded_event_accounting",
        ],

        "supported_modes": [
            "rolling",
            "expanding",
        ],

        "minimum_test_candles": 2,

        "maximum_historical_candles": (
            MAX_EVALUATION_CANDLES
        ),

        "maximum_exposure_events": (
            MAX_EXPOSURE_EVENTS
        ),

        "limitations": [
            "Exposure events must be supplied externally.",
            "The API does not generate strategy signals.",
            "Event generation cannot independently be proven free of look-ahead bias.",
            "Only walk-forward testing windows are backtested.",
            "Training and validation windows are excluded from test performance.",
            "Each fold starts with independent virtual equity.",
            "Fold results are not compounded into one account.",
            "Historical results do not establish future performance.",
            "No broker connection or live execution is available.",
        ],

        "live_market_feed": False,
        "broker_connected": False,
        "live_execution_enabled": False,
    }


# ============================================================
# WALK-FORWARD STRATEGY EVALUATION
# ============================================================

@router.post("/walk-forward")
def evaluate_historical_strategy(
    request: StrategyEvaluationRequest,
) -> dict:
    """
    Evaluate supplied historical exposure events on
    chronological walk-forward test windows.

    The API does not generate trading signals.

    The backtesting engine applies events at the next candle open.
    """

    symbol = _normalise_symbol(
        request.symbol
    )

    timeframe = _normalise_timeframe(
        request.timeframe
    )

    candles = _load_historical_candles(
        symbol=symbol,
        timeframe=timeframe,
        start_timestamp=request.start_timestamp,
        end_timestamp=request.end_timestamp,
    )

    try:
        events = _convert_events(
            request.events
        )

        walk_forward_config = (
            _build_walk_forward_config(request)
        )

        backtest_config = (
            _build_backtest_config(request)
        )

        report = evaluate_walk_forward_strategy(
            candles=candles,
            events=events,
            walk_forward_config=walk_forward_config,
            backtest_config=backtest_config,
        )

    except (ValueError, TypeError, KeyError) as exc:
        logger.exception(
            "Historical strategy evaluation failed validation."
        )

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception(
            "Unexpected strategy evaluation error."
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Historical strategy evaluation encountered "
                "an internal error."
            ),
        ) from exc

    return {
        "status": "SUCCESS",

        "api": API_NAME,
        "api_version": API_VERSION,

        "instrument": {
            "symbol": symbol,
            "timeframe": timeframe,

            "historical_candle_count": len(candles),

            "first_timestamp": candles[0].timestamp,
            "last_timestamp": candles[-1].timestamp,
        },

        "evaluation": report,

        "live_market_feed": False,
        "broker_connected": False,
        "live_execution_enabled": False,
    }


# ============================================================
# MODULE EXPORTS
# ============================================================

__all__ = [
    "router",
    "API_NAME",
    "API_VERSION",
    "ExposureEventInput",
    "StrategyEvaluationRequest",
    "strategy_evaluation_capabilities",
    "evaluate_historical_strategy",
]