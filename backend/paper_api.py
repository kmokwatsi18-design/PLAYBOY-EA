"""
PLAYBOY EA - Historical Paper Execution API
Version: 1.2.0

Provides historical-only simulated order replay and persistent
simulation history. It never connects to a broker, consumes a live
market feed, places real orders, or performs real-money execution.

Routes:
    GET  /api/paper/capabilities
    POST /api/paper/simulate
    GET  /api/paper/history
    GET  /api/paper/history/{run_id}
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from backend.core.execution_engine import (
    ENGINE_NAME,
    ENGINE_VERSION,
    PaperExecutionConfig,
    PaperOrder,
    run_paper_simulation,
)
from backend.core.market_data import (
    Candle,
    SUPPORTED_TIMEFRAMES,
    validate_candles,
)
from backend.core.paper_history_store import PaperSimulationStore


# =====================================================================
# CONFIGURATION
# =====================================================================

API_NAME = "PLAYBOY EA Historical Paper Execution API"
API_VERSION = "1.2.0"

MAX_API_CANDLES = 50_000
MAX_API_ORDERS = 10_000
DEFAULT_HISTORY_PAGE_SIZE = 25
MAX_HISTORY_PAGE_SIZE = 100

SYMBOL_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9._-]{2,19}$")
RUN_ID_PATTERN = re.compile(r"^[a-fA-F0-9]{32}$")

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/paper",
    tags=["Historical Paper Execution"],
)


# The store creates a connection per operation, so this shared instance
# does not share SQLite connections between requests. Initialisation is
# guarded because synchronous FastAPI routes can run in worker threads.
_history_store: Optional[PaperSimulationStore] = None
_history_store_lock = threading.Lock()


# =====================================================================
# REQUEST MODELS
# =====================================================================

class PaperCandleInput(BaseModel):
    """One timezone-aware historical OHLCV candle."""

    timestamp: str = Field(min_length=1, max_length=64)
    open: float = Field(gt=0, allow_inf_nan=False)
    high: float = Field(gt=0, allow_inf_nan=False)
    low: float = Field(gt=0, allow_inf_nan=False)
    close: float = Field(gt=0, allow_inf_nan=False)
    volume: float = Field(default=0.0, ge=0, allow_inf_nan=False)

    class Config:
        extra = "forbid"


class PaperOrderInput(BaseModel):
    """A hypothetical order submitted into the historical replay."""

    order_id: str = Field(min_length=1, max_length=64)
    side: str = Field(min_length=1, max_length=10)
    order_type: str = Field(min_length=1, max_length=10)
    quantity: float = Field(gt=0, allow_inf_nan=False)
    submitted_index: int = Field(ge=0)

    limit_price: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
    )
    stop_price: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
    )
    stop_loss: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
    )
    take_profit: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
    )
    expires_after_bars: Optional[int] = Field(default=None, ge=1)

    class Config:
        extra = "forbid"


class PaperSimulationConfigInput(BaseModel):
    """Virtual account and transaction-friction assumptions."""

    initial_equity: float = Field(
        default=10_000.0,
        gt=0,
        allow_inf_nan=False,
    )
    max_exposure_fraction: float = Field(
        default=0.25,
        gt=0,
        le=1.0,
        allow_inf_nan=False,
    )
    spread_bps: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    slippage_bps: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    commission_bps: float = Field(default=0.0, ge=0, allow_inf_nan=False)

    class Config:
        extra = "forbid"


class PaperSimulationRequest(BaseModel):
    """Complete request for a historical-only paper simulation."""

    symbol: str = Field(min_length=3, max_length=20)
    timeframe: str = Field(min_length=2, max_length=3)
    candles: List[PaperCandleInput] = Field(
        min_items=2,
        max_items=MAX_API_CANDLES,
    )
    orders: List[PaperOrderInput] = Field(
        default_factory=list,
        max_items=MAX_API_ORDERS,
    )
    config: Optional[PaperSimulationConfigInput] = None

    class Config:
        extra = "forbid"


# =====================================================================
# NORMALISATION AND VALIDATION
# =====================================================================

def _normalise_symbol(symbol: str) -> str:
    if not isinstance(symbol, str):
        raise ValueError("Symbol must be text.")

    value = symbol.strip().upper()
    if not SYMBOL_PATTERN.fullmatch(value):
        raise ValueError(
            "Symbol must be 3-20 characters using letters, numbers, "
            "dots, underscores or hyphens."
        )

    return value


def _normalise_timeframe(timeframe: str) -> str:
    if not isinstance(timeframe, str):
        raise ValueError("Timeframe must be text.")

    value = timeframe.strip().upper()
    if value not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"Unsupported timeframe '{value}'. Supported values: "
            f"{', '.join(sorted(SUPPORTED_TIMEFRAMES))}."
        )

    return value


def _convert_candles(
    symbol: str,
    timeframe: str,
    rows: List[PaperCandleInput],
) -> List[Candle]:
    """Convert request records and enforce the shared candle contract."""

    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("At least two historical candles are required.")
    if len(rows) > MAX_API_CANDLES:
        raise ValueError(
            f"The candle limit is {MAX_API_CANDLES} per simulation."
        )

    candles = [
        Candle(
            symbol=symbol,
            timeframe=timeframe,
            timestamp=row.timestamp,
            open=row.open,
            high=row.high,
            low=row.low,
            close=row.close,
            volume=row.volume,
        )
        for row in rows
    ]

    # Enforces finite OHLCV values, valid highs/lows, timezone-aware
    # timestamps, one instrument/timeframe, and strict chronology.
    validate_candles(candles)
    return candles


def _convert_orders(
    rows: List[PaperOrderInput],
    candle_count: int,
) -> List[PaperOrder]:
    """Convert orders and reject references beyond the replay window."""

    if not isinstance(rows, list):
        raise ValueError("Orders must be supplied as a list.")
    if len(rows) > MAX_API_ORDERS:
        raise ValueError(
            f"The order limit is {MAX_API_ORDERS} per simulation."
        )

    converted: List[PaperOrder] = []
    for row in rows:
        if row.submitted_index >= candle_count - 1:
            raise ValueError(
                f"Order '{row.order_id}' submitted_index must identify "
                "a candle with a following candle."
            )

        converted.append(
            PaperOrder(
                order_id=row.order_id,
                side=row.side,
                order_type=row.order_type,
                quantity=row.quantity,
                submitted_index=row.submitted_index,
                limit_price=row.limit_price,
                stop_price=row.stop_price,
                stop_loss=row.stop_loss,
                take_profit=row.take_profit,
                expires_after_bars=row.expires_after_bars,
            )
        )

    # The engine performs the authoritative order checks: valid side and
    # order type, unique IDs, price requirements, expiry, and quantity.
    return converted


def _convert_config(
    config: Optional[PaperSimulationConfigInput],
) -> PaperExecutionConfig:
    if config is None:
        return PaperExecutionConfig()

    return PaperExecutionConfig(
        initial_equity=config.initial_equity,
        max_exposure_fraction=config.max_exposure_fraction,
        spread_bps=config.spread_bps,
        slippage_bps=config.slippage_bps,
        commission_bps=config.commission_bps,
    )


# =====================================================================
# PERSISTENT HISTORY STORE
# =====================================================================

def get_history_store() -> PaperSimulationStore:
    """Return a lazily initialised SQLite history store.

    PaperSimulationStore() intentionally resolves
    PLAYBOY_EA_DATABASE_PATH itself, so the API shares the same configured
    database file as the historical candle-storage component.
    """

    global _history_store

    if _history_store is not None:
        return _history_store

    with _history_store_lock:
        if _history_store is not None:
            return _history_store

        try:
            _history_store = PaperSimulationStore()
        except (OSError, sqlite3.Error, RuntimeError, ValueError) as exc:
            logger.exception(
                "Could not initialise paper simulation history storage."
            )
            raise HTTPException(
                status_code=503,
                detail="Paper simulation history storage is unavailable.",
            ) from exc

    return _history_store


def _save_completed_report(report: dict) -> dict:
    """Persist a completed engine report and return its history metadata."""

    try:
        return get_history_store().save_run(report)
    except HTTPException:
        raise
    except ValueError as exc:
        # A report-contract mismatch is an application fault, not bad
        # user input: the historical simulation itself already completed.
        logger.exception(
            "Completed paper report failed history validation."
        )
        raise HTTPException(
            status_code=500,
            detail=(
                "The simulation completed, but its report could not be "
                "saved because it failed internal report validation."
            ),
        ) from exc
    except (OSError, sqlite3.Error, RuntimeError) as exc:
        logger.exception(
            "Could not persist completed paper simulation."
        )
        raise HTTPException(
            status_code=503,
            detail=(
                "The simulation report could not be saved because "
                "history storage is unavailable."
            ),
        ) from exc


# =====================================================================
# CAPABILITIES
# =====================================================================

@router.get("/capabilities")
def paper_execution_capabilities() -> dict:
    """Describe supported historical simulation and history operations."""

    return {
        "api": API_NAME,
        "api_version": API_VERSION,
        "engine": ENGINE_NAME,
        "engine_version": ENGINE_VERSION,
        "status": "AVAILABLE",
        "scope": "HISTORICAL_PAPER_SIMULATION_ONLY",
        "endpoints": {
            "capabilities": "GET /api/paper/capabilities",
            "simulate": "POST /api/paper/simulate",
            "history_list": "GET /api/paper/history",
            "history_detail": "GET /api/paper/history/{run_id}",
        },
        "supported_order_types": ["MARKET", "LIMIT", "STOP"],
        "supported_sides": ["LONG", "SHORT"],
        "supported_timeframes": sorted(SUPPORTED_TIMEFRAMES),
        "limits": {
            "maximum_candles": MAX_API_CANDLES,
            "maximum_orders": MAX_API_ORDERS,
            "history_page_size": MAX_HISTORY_PAGE_SIZE,
        },
        "features": [
            "historical_candle_replay",
            "virtual_account_balance",
            "market_limit_and_stop_order_simulation",
            "spread_slippage_and_commission_assumptions",
            "stop_loss_and_take_profit_simulation",
            "virtual_exposure_limits",
            "equity_curve_and_drawdown_statistics",
            "trade_and_order_history",
            "persistent_simulation_reports",
            "filterable_and_paginated_simulation_history",
        ],
        "live_market_feed": False,
        "broker_connection": False,
        "live_execution": False,
        "real_order_placement": False,
    }


# =====================================================================
# RUN HISTORICAL SIMULATION
# =====================================================================

@router.post("/simulate")
def simulate_historical_orders(
    request: PaperSimulationRequest,
) -> dict:
    """Replay hypothetical orders against supplied historical candles.

    Order submitted_index is the candle after whose close the hypothetical
    order is considered submitted. The execution engine can first fill it
    on the next candle. The engine also models protective exits, costs,
    exposure caps, and end-of-data position closure according to its
    documented OHLC assumptions.

    No external service, broker, or live order endpoint is contacted.
    """

    try:
        symbol = _normalise_symbol(request.symbol)
        timeframe = _normalise_timeframe(request.timeframe)

        candles = _convert_candles(
            symbol=symbol,
            timeframe=timeframe,
            rows=request.candles,
        )
        orders = _convert_orders(
            rows=request.orders,
            candle_count=len(candles),
        )
        config = _convert_config(request.config)

        report = run_paper_simulation(
            candles=candles,
            orders=orders,
            config=config,
        )

        if (
            not isinstance(report, dict)
            or report.get("status") != "COMPLETED"
        ):
            logger.error(
                "Paper execution engine returned an unexpected report."
            )
            raise HTTPException(
                status_code=500,
                detail=(
                    "The historical simulation engine returned "
                    "an invalid report."
                ),
            )

        # These fields are required by PaperSimulationStore's report
        # contract. Persist before attaching the generated run ID.
        report["api"] = {
            "name": API_NAME,
            "version": API_VERSION,
            "endpoint": "/api/paper/simulate",
            "request_accepted": True,
            "report_persisted": True,
            "live_execution": False,
            "broker_connection": False,
        }

        history_record = _save_completed_report(report)
        report["history"] = history_record
        return report

    except HTTPException:
        raise
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc


# =====================================================================
# LIST PERSISTED SIMULATIONS
# =====================================================================

@router.get("/history")
def list_paper_simulation_history(
    limit: int = Query(
        default=DEFAULT_HISTORY_PAGE_SIZE,
        ge=1,
        le=MAX_HISTORY_PAGE_SIZE,
    ),
    offset: int = Query(default=0, ge=0),
    symbol: Optional[str] = Query(
        default=None,
        min_length=3,
        max_length=20,
    ),
    timeframe: Optional[str] = Query(
        default=None,
        min_length=2,
        max_length=3,
    ),
) -> dict:
    """Return paginated simulation summaries, optionally filtered."""

    try:
        return get_history_store().list_runs(
            limit=limit,
            offset=offset,
            symbol=symbol,
            timeframe=timeframe,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except (OSError, sqlite3.Error, RuntimeError) as exc:
        logger.exception(
            "Could not read paper simulation history."
        )
        raise HTTPException(
            status_code=503,
            detail=(
                "Paper simulation history is temporarily unavailable."
            ),
        ) from exc


# =====================================================================
# RETRIEVE ONE PERSISTED SIMULATION
# =====================================================================

@router.get("/history/{run_id}")
def get_paper_simulation_history(run_id: str) -> dict:
    """Return one complete persisted simulation report."""

    if not RUN_ID_PATTERN.fullmatch(run_id or ""):
        raise HTTPException(
            status_code=422,
            detail=(
                "run_id must be a 32-character hexadecimal simulation ID."
            ),
        )

    try:
        result = get_history_store().get_run(run_id.lower())
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except (OSError, sqlite3.Error, RuntimeError) as exc:
        logger.exception(
            "Could not retrieve paper simulation report."
        )
        raise HTTPException(
            status_code=503,
            detail=(
                "Paper simulation history is temporarily unavailable."
            ),
        ) from exc

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Simulation run was not found.",
        )

    return result


# =====================================================================
# MODULE EXPORTS
# =====================================================================

__all__ = [
    "router",
    "API_NAME",
    "API_VERSION",
    "PaperCandleInput",
    "PaperOrderInput",
    "PaperSimulationConfigInput",
    "PaperSimulationRequest",
    "get_history_store",
    "paper_execution_capabilities",
    "simulate_historical_orders",
    "list_paper_simulation_history",
    "get_paper_simulation_history",
]