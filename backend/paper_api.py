
"""
PLAYBOY EA - Historical Paper Execution API
Version: 1.1.0

Historical simulation API.
No live broker connectivity or real-money order execution.
"""

from __future__ import annotations

import re
from typing import List, Optional

from fastapi import APIRouter, HTTPException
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


# ============================================================
# CONFIGURATION
# ============================================================

API_NAME = "PLAYBOY EA Historical Paper Execution API"
API_VERSION = "1.1.0"

MAX_API_CANDLES = 50_000
MAX_API_ORDERS = 10_000

SYMBOL_PATTERN = re.compile(
    r"^[A-Z0-9][A-Z0-9._-]{2,19}$"
)

router = APIRouter(
    prefix="/api/paper",
    tags=["Historical Paper Execution"],
)


# ============================================================
# REQUEST MODELS
# ============================================================

class PaperCandleInput(BaseModel):

    timestamp: str = Field(
        min_length=1,
        max_length=64,
    )

    open: float = Field(
        gt=0,
        allow_inf_nan=False,
    )

    high: float = Field(
        gt=0,
        allow_inf_nan=False,
    )

    low: float = Field(
        gt=0,
        allow_inf_nan=False,
    )

    close: float = Field(
        gt=0,
        allow_inf_nan=False,
    )

    volume: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )

    class Config:
        extra = "forbid"


class PaperOrderInput(BaseModel):

    order_id: str = Field(
        min_length=1,
        max_length=64,
    )

    side: str = Field(
        min_length=1,
        max_length=10,
    )

    order_type: str = Field(
        min_length=1,
        max_length=10,
    )

    quantity: float = Field(
        gt=0,
        allow_inf_nan=False,
    )

    submitted_index: int = Field(
        ge=0,
    )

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

    expires_after_bars: Optional[int] = Field(
        default=None,
        ge=1,
    )

    class Config:
        extra = "forbid"


class PaperSimulationConfigInput(BaseModel):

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


class PaperSimulationRequest(BaseModel):

    symbol: str = Field(
        min_length=3,
        max_length=20,
    )

    timeframe: str = Field(
        min_length=2,
        max_length=3,
    )

    candles: List[PaperCandleInput] = Field(
        min_items=2,
        max_items=MAX_API_CANDLES,
    )

    orders: List[PaperOrderInput] = Field(
        default_factory=list,
        max_items=MAX_API_ORDERS,
    )

    config: Optional[
        PaperSimulationConfigInput
    ] = None

    class Config:
        extra = "forbid"


# ============================================================
# IDENTITY VALIDATION
# ============================================================

def _normalise_symbol(symbol: str) -> str:

    if not isinstance(symbol, str):
        raise ValueError("Symbol must be text.")

    value = symbol.strip().upper()

    if not SYMBOL_PATTERN.fullmatch(value):
        raise ValueError("Invalid instrument symbol.")

    return value


def _normalise_timeframe(timeframe: str) -> str:

    if not isinstance(timeframe, str):
        raise ValueError("Timeframe must be text.")

    value = timeframe.strip().upper()

    if value not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"Unsupported timeframe: {value}."
        )

    return value


# ============================================================
# CANDLE CONVERSION
# ============================================================

def _convert_candles(
    symbol: str,
    timeframe: str,
    rows: List[PaperCandleInput],
) -> List[Candle]:

    if len(rows) < 2:
        raise ValueError(
            "At least two historical candles are required."
        )

    if len(rows) > MAX_API_CANDLES:
        raise ValueError(
            "Historical candle limit exceeded."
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

    validate_candles(candles)

    return candles


# ============================================================
# ORDER CONVERSION
# ============================================================

def _convert_orders(
    rows: List[PaperOrderInput],
) -> List[PaperOrder]:

    if len(rows) > MAX_API_ORDERS:
        raise ValueError(
            "Paper order limit exceeded."
        )

    return [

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

        for row in rows
    ]


# ============================================================
# SIMULATION CONFIGURATION
# ============================================================

def _convert_config(
    config: Optional[PaperSimulationConfigInput],
) -> PaperExecutionConfig:

    if config is None:
        return PaperExecutionConfig()

    return PaperExecutionConfig(

        initial_equity=config.initial_equity,

        max_exposure_fraction=(
            config.max_exposure_fraction
        ),

        spread_bps=config.spread_bps,

        slippage_bps=config.slippage_bps,

        commission_bps=config.commission_bps,
    )


# ============================================================
# CAPABILITIES
# ============================================================

@router.get("/capabilities")
def paper_execution_capabilities():

    return {

        "api": API_NAME,

        "api_version": API_VERSION,

        "engine": ENGINE_NAME,

        "engine_version": ENGINE_VERSION,

        "status": "AVAILABLE",

        "scope": "HISTORICAL_PAPER_SIMULATION_ONLY",

        "endpoints": {

            "capabilities": (
                "GET /api/paper/capabilities"
            ),

            "simulate": (
                "POST /api/paper/simulate"
            ),
        },

        "supported_order_types": [
            "MARKET",
            "LIMIT",
            "STOP",
        ],

        "supported_sides": [
            "LONG",
            "SHORT",
        ],

        "supported_timeframes": sorted(
            SUPPORTED_TIMEFRAMES
        ),

        "limits": {

            "maximum_candles": MAX_API_CANDLES,

            "maximum_orders": MAX_API_ORDERS,
        },

        "features": [

            "historical_candle_replay",

            "virtual_account_balance",

            "market_order_simulation",

            "limit_order_simulation",

            "stop_order_simulation",

            "spread_and_slippage_model",

            "commission_model",

            "stop_loss_and_take_profit",

            "virtual_exposure_limits",

            "equity_curve",

            "drawdown_calculation",

            "trade_history",

            "performance_statistics",
        ],

        "live_market_feed": False,

        "broker_connection": False,

        "live_execution": False,

        "real_order_placement": False,
    }


# ============================================================
# HISTORICAL SIMULATION
# ============================================================

@router.post("/simulate")
def simulate_historical_orders(
    request: PaperSimulationRequest,
):
    """
    Run hypothetical orders against historical candles.

    Does not contact brokers or place external orders.
    """

    try:

        # 1. Validate instrument.
        symbol = _normalise_symbol(
            request.symbol
        )

        timeframe = _normalise_timeframe(
            request.timeframe
        )

        # 2. Validate and convert historical candles.
        candles = _convert_candles(
            symbol=symbol,
            timeframe=timeframe,
            rows=request.candles,
        )

        # 3. Convert hypothetical orders.
        orders = _convert_orders(
            request.orders
        )

        # 4. Convert virtual account configuration.
        config = _convert_config(
            request.config
        )

        # 5. Run historical simulation.
        report = run_paper_simulation(
            candles=candles,
            orders=orders,
            config=config,
        )

        # 6. Attach API metadata.
        report["api"] = {

            "name": API_NAME,

            "version": API_VERSION,

            "endpoint": "/api/paper/simulate",

            "request_accepted": True,

            "report_persisted": False,

            "live_execution": False,

            "broker_connection": False,
        }

        return report

    except (ValueError, TypeError) as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc


# ============================================================
# EXPORTS
# ============================================================

__all__ = [
    "router",
    "PaperCandleInput",
    "PaperOrderInput",
    "PaperSimulationConfigInput",
    "PaperSimulationRequest",
]
