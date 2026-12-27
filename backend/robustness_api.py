"""
PLAYBOY EA - Historical Robustness API
Version: 1.0.0

Connects historical Monte Carlo resampling and walk-forward
partitioning to the existing paper simulation and market stores.

This API performs offline historical research only.
It does not train models, predict future prices, connect to
brokers, or execute orders.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.core.market_data import SUPPORTED_TIMEFRAMES
from backend.core.monte_carlo import (
    ENGINE_NAME as MONTE_CARLO_ENGINE_NAME,
    ENGINE_VERSION as MONTE_CARLO_ENGINE_VERSION,
    MonteCarloConfig,
    run_monte_carlo,
)
from backend.core.walk_forward import (
    ENGINE_NAME as WALK_FORWARD_ENGINE_NAME,
    ENGINE_VERSION as WALK_FORWARD_ENGINE_VERSION,
    WalkForwardConfig,
    generate_walk_forward_validation,
)
from backend.paper_api import get_history_store
from backend.storage_api import get_store


# ============================================================
# CONFIGURATION
# ============================================================

API_NAME = "PLAYBOY EA Historical Robustness API"
API_VERSION = "1.0.0"

MAX_MONTE_CARLO_SIMULATIONS = 20_000
MAX_WALK_FORWARD_CANDLES = 100_000

RUN_ID_PATTERN = re.compile(r"^[a-fA-F0-9]{32}$")
SYMBOL_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9._-]{2,19}$")

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/robustness",
    tags=["Historical Robustness Analysis"],
)


# ============================================================
# REQUEST MODELS
# ============================================================

class MonteCarloRequest(BaseModel):
    """Configuration for historical trade-return resampling."""

    simulations: int = Field(
        default=5000,
        ge=100,
        le=MAX_MONTE_CARLO_SIMULATIONS,
    )

    exposure_fraction: float = Field(
        default=1.0,
        gt=0,
        le=1.0,
        allow_inf_nan=False,
    )

    method: str = Field(
        default="iid",
        min_length=1,
        max_length=20,
    )

    block_size: int = Field(
        default=5,
        ge=1,
    )

    seed: Optional[int] = Field(
        default=42,
        ge=0,
    )

    initial_equity: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
    )

    class Config:
        extra = "forbid"


class WalkForwardRequest(BaseModel):
    """Configuration for chronological historical data partitions."""

    symbol: str = Field(
        min_length=3,
        max_length=20,
    )

    timeframe: str = Field(
        min_length=2,
        max_length=3,
    )

    train_size: int = Field(
        ge=1,
    )

    validation_size: int = Field(
        ge=1,
    )

    test_size: int = Field(
        ge=1,
    )

    step_size: Optional[int] = Field(
        default=None,
        ge=1,
    )

    gap_size: int = Field(
        default=0,
        ge=0,
    )

    mode: str = Field(
        default="rolling",
        min_length=1,
        max_length=20,
    )

    start_timestamp: Optional[str] = Field(
        default=None,
        max_length=64,
    )

    end_timestamp: Optional[str] = Field(
        default=None,
        max_length=64,
    )

    class Config:
        extra = "forbid"


# ============================================================
# INPUT NORMALISATION
# ============================================================

def _normalise_run_id(run_id: str) -> str:

    if not isinstance(run_id, str):
        raise HTTPException(
            status_code=422,
            detail="A valid simulation run ID is required.",
        )

    value = run_id.strip()

    if not RUN_ID_PATTERN.fullmatch(value):
        raise HTTPException(
            status_code=422,
            detail=(
                "run_id must be a 32-character "
                "hexadecimal simulation ID."
            ),
        )

    return value.lower()


def _normalise_symbol(symbol: str) -> str:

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
# SAVED SIMULATION ACCESS
# ============================================================

def _load_completed_simulation(run_id: str) -> dict:
    """Load one completed simulation from persistent history."""

    try:
        result = get_history_store().get_run(run_id)

    except HTTPException:
        raise

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail="Invalid simulation run ID.",
        ) from exc

    except (
        OSError,
        sqlite3.Error,
        RuntimeError,
    ) as exc:
        logger.exception(
            "Could not retrieve simulation for robustness analysis."
        )

        raise HTTPException(
            status_code=503,
            detail="Simulation history is temporarily unavailable.",
        ) from exc

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Simulation run was not found.",
        )

    if (
        not isinstance(result, dict)
        or result.get("status") != "SUCCESS"
        or not isinstance(result.get("report"), dict)
        or not isinstance(result.get("history"), dict)
    ):
        logger.error(
            "Stored simulation returned an invalid history structure."
        )

        raise HTTPException(
            status_code=500,
            detail="The stored simulation record is invalid.",
        )

    report = result["report"]

    if report.get("status") != "COMPLETED":
        raise HTTPException(
            status_code=422,
            detail="Only completed simulations can be analysed.",
        )

    if report.get("scope") != "HISTORICAL_PAPER_SIMULATION_ONLY":
        raise HTTPException(
            status_code=422,
            detail="The simulation is outside the permitted analysis scope.",
        )

    if report.get("live_execution_enabled") is not False:
        raise HTTPException(
            status_code=422,
            detail="The simulation must confirm live execution is disabled.",
        )

    return result


# ============================================================
# MONTE CARLO ERROR HANDLING
# ============================================================

def _run_monte_carlo_analysis(
    saved_record: dict,
    request: MonteCarloRequest,
) -> dict:

    report = saved_record["report"]

    trades = report.get("trades")

    account = report.get("account")

    if not isinstance(trades, list):
        raise HTTPException(
            status_code=422,
            detail="The saved simulation has no valid trade history.",
        )

    if not isinstance(account, dict):
        raise HTTPException(
            status_code=422,
            detail="The saved simulation account data is missing.",
        )

    initial_equity = request.initial_equity

    if initial_equity is None:
        initial_equity = account.get("initial_equity")

    if (
        isinstance(initial_equity, bool)
        or not isinstance(initial_equity, (int, float))
        or initial_equity <= 0
    ):
        raise HTTPException(
            status_code=422,
            detail="A valid initial equity value is required.",
        )

    config = MonteCarloConfig(
        initial_equity=float(initial_equity),
        simulations=request.simulations,
        exposure_fraction=request.exposure_fraction,
        method=request.method,
        block_size=request.block_size,
        seed=request.seed,
    )

    try:
        result = run_monte_carlo(
            trades=trades,
            config=config,
        )

    except (ValueError, TypeError, KeyError) as exc:
        logger.exception(
            "Monte Carlo analysis rejected the supplied history."
        )

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    return result


# ============================================================
# WALK-FORWARD DATA ACCESS
# ============================================================

def _load_historical_candles(
    request: WalkForwardRequest,
):
    """Retrieve stored candles in chronological order."""

    symbol = _normalise_symbol(request.symbol)

    timeframe = _normalise_timeframe(request.timeframe)

    try:
        candles = get_store().fetch_candles(
            symbol=symbol,
            timeframe=timeframe,
            start_timestamp=request.start_timestamp,
            end_timestamp=request.end_timestamp,
            limit=MAX_WALK_FORWARD_CANDLES + 1,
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
            "Could not retrieve stored candles for walk-forward analysis."
        )

        raise HTTPException(
            status_code=503,
            detail="Historical market data is temporarily unavailable.",
        ) from exc

    if not candles:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No stored historical candles were found "
                f"for {symbol} {timeframe}."
            ),
        )

    if len(candles) > MAX_WALK_FORWARD_CANDLES:
        raise HTTPException(
            status_code=413,
            detail=(
                "The selected historical window exceeds "
                f"the {MAX_WALK_FORWARD_CANDLES}-candle API limit. "
                "Narrow the timestamp range."
            ),
        )

    return symbol, timeframe, candles


# ============================================================
# WALK-FORWARD RESPONSE COMPACTION
# ============================================================

def _compact_walk_forward_report(report: dict) -> dict:
    """
    Remove repeated raw candle objects from each fold.

    Index boundaries and timestamps remain available.
    The full historical dataset remains in persistent storage.
    """

    folds = report.get("folds", [])

    if not isinstance(folds, list):
        raise ValueError(
            "Walk-forward engine returned an invalid fold structure."
        )

    for fold in folds:

        if not isinstance(fold, dict):
            raise ValueError(
                "Walk-forward engine returned an invalid fold."
            )

        for window_name in (
            "training",
            "validation",
            "testing",
        ):
            window = fold.get(window_name)

            if not isinstance(window, dict):
                continue

            window.pop("candles", None)

    report["historical_candle_payload_included"] = False

    report["historical_data_reference"] = (
        "Retrieve source candles from /api/storage/candles"
    )

    return report


# ============================================================
# CAPABILITIES
# ============================================================

@router.get("/capabilities")
def robustness_capabilities() -> dict:

    return {
        "api": API_NAME,
        "api_version": API_VERSION,

        "status": "AVAILABLE",

        "scope": "HISTORICAL_ROBUSTNESS_ANALYSIS_ONLY",

        "engines": {
            "monte_carlo": {
                "name": MONTE_CARLO_ENGINE_NAME,
                "version": MONTE_CARLO_ENGINE_VERSION,
                "methods": [
                    "iid",
                    "moving_block",
                ],
                "minimum_historical_trades": 2,
                "maximum_simulations": (
                    MAX_MONTE_CARLO_SIMULATIONS
                ),
            },

            "walk_forward": {
                "name": WALK_FORWARD_ENGINE_NAME,
                "version": WALK_FORWARD_ENGINE_VERSION,
                "modes": [
                    "rolling",
                    "expanding",
                ],
                "maximum_historical_candles": (
                    MAX_WALK_FORWARD_CANDLES
                ),
            },
        },

        "endpoints": {
            "capabilities": (
                "GET /api/robustness/capabilities"
            ),

            "monte_carlo": (
                "POST /api/robustness/monte-carlo/{run_id}"
            ),

            "walk_forward": (
                "POST /api/robustness/walk-forward"
            ),
        },

        "limitations": [
            "Monte Carlo resamples historical trade outcomes.",
            "Monte Carlo output is not a future forecast.",
            "IID sampling removes chronological trade dependencies.",
            "Moving-block sampling preserves only limited local sequencing.",
            "Walk-forward currently creates chronological data partitions only.",
            "Walk-forward does not train or evaluate a trading strategy.",
            "Feature calculations must independently prevent look-ahead bias.",
            "No broker connection or real order execution is available.",
        ],

        "live_market_feed": False,
        "broker_connected": False,
        "live_execution_enabled": False,
    }


# ============================================================
# MONTE CARLO ENDPOINT
# ============================================================

@router.post("/monte-carlo/{run_id}")
def analyse_saved_simulation_monte_carlo(
    run_id: str,
    request: MonteCarloRequest,
) -> dict:
    """Resample completed historical trades from a saved simulation."""

    normalised_id = _normalise_run_id(run_id)

    saved_record = _load_completed_simulation(
        normalised_id
    )

    result = _run_monte_carlo_analysis(
        saved_record,
        request,
    )

    return {
        "status": "SUCCESS",

        "api": API_NAME,
        "api_version": API_VERSION,

        "history": saved_record["history"],

        "monte_carlo": result,

        "live_execution_enabled": False,
        "broker_connected": False,
    }


# ============================================================
# WALK-FORWARD ENDPOINT
# ============================================================

@router.post("/walk-forward")
def create_historical_walk_forward_splits(
    request: WalkForwardRequest,
) -> dict:
    """
    Create chronological training, validation and test partitions
    from an existing stored historical market dataset.

    This endpoint partitions data. It does not train a strategy.
    """

    symbol, timeframe, candles = _load_historical_candles(
        request
    )

    config = WalkForwardConfig(
        train_size=request.train_size,
        validation_size=request.validation_size,
        test_size=request.test_size,
        step_size=request.step_size,
        gap_size=request.gap_size,
        mode=request.mode,
    )

    try:
        report = generate_walk_forward_validation(
            candles=candles,
            config=config,
        )

        report = _compact_walk_forward_report(report)

    except (ValueError, TypeError, KeyError) as exc:
        logger.exception(
            "Walk-forward partitioning failed validation."
        )

        raise HTTPException(
            status_code=422,
            detail=str(exc),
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

        "walk_forward": report,

        "live_execution_enabled": False,
        "broker_connected": False,
    }


# ============================================================
# MODULE EXPORTS
# ============================================================

__all__ = [
    "router",
    "API_NAME",
    "API_VERSION",
    "MonteCarloRequest",
    "WalkForwardRequest",
    "robustness_capabilities",
    "analyse_saved_simulation_monte_carlo",
    "create_historical_walk_forward_splits",
]