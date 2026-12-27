
"""
PLAYBOY EA - Historical Paper Execution API
Version: 1.0.0

FastAPI routes for the historical paper execution engine.

Routes:
    GET  /api/paper/capabilities
    POST /api/paper/simulate

Scope:
    Historical simulation only.
    No broker integration.
    No live market feed.
    No real order execution.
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
# API CONFIGURATION
# ============================================================

API_NAME = "PLAYBOY EA Historical Paper Execution API"
API_VERSION = "1.0.0"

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
# PYDANTIC REQUEST MODELS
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
# IDENTITY NORMALISATION
# ============================================================

def _normalise_symbol(symbol: str) -> str:

    if not isinstance(symbol, str):
        raise ValueError(
            "Symbol must be text."
        )

    value = symbol.strip().upper()

    if not SYMBOL_PATTERN.fullmatch(value):
        raise ValueError(
            "Invalid instrument symbol."
        )

    return value


def _normalise_timeframe(timeframe: str) -> str:

    if not isinstance(timeframe, str):
        raise ValueError(
            "Timeframe must be text."
        )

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
    """
    Convert validated API candles to engine Candle objects.

    The underlying market-data validation checks:
        - OHLC relationships.
        - Positive finite prices.
        - Non-negative finite volume.
        - Timezone-aware timestamps.
        - Strict chronological ordering.
        - One instrument and timeframe per dataset.
    """

    if len(rows) < 2:
        raise ValueError(
            "At least two historical candles are required."
        )

    if len(rows) > MAX_API_CANDLES:
        raise ValueError(
            f"Maximum candle count is {MAX_API_CANDLES}."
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
            f"Maximum order count is {MAX_API_ORDERS}."
        )

    orders = []

    for row in rows:

        orders.append(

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

    return orders


# ============================================================
# CONFIGURATION CONVERSION
# ============================================================

def _convert_config(
    request_config: Optional[
        PaperSimulationConfigInput
    ],
) -> PaperExecutionConfig:

    if request_config is None:
        return PaperExecutionConfig()

    return PaperExecutionConfig(

        initial_equity=request_config.initial_equity,

        max_exposure_fraction=(
            request_config.max_exposure_fraction
        ),

        spread_bps=request_config.spread_bps,

        slippage_bps=request_config.slippage_bps,

        commission_bps=request_config.commission_bps,
    )


# ============================================================
# CAPABILITIES ENDPOINT
# ============================================================

@router.get("/capabilities")
def paper_execution_capabilities():
    """
    Describe the available historical paper simulation features.
    """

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

        "maximum_candles": MAX_API_CANDLES,

        "maximum_orders": MAX_API_ORDERS,

        "features": [

            "historical_candle_replay",

            "virtual_account_balance",

            "market_order_simulation",

            "limit_order_simulation",

            "stop_order_simulation",

            "simulated_spread",

            "simulated_slippage",

            "simulated_commissions",

            "stop_loss_evaluation",

            "take_profit_evaluation",

            "position_exposure_limits",

            "equity_curve",

            "drawdown_calculation",

            "trade_history",

            "performance_statistics",
        ],

        "live_market_feed": False,

        "broker_connection": False,

        "live_execution": False,

        "real_order_placement": False,

        "machine_learning_status": (
            "NOT_REQUIRED_BY_THIS_ENGINE"
        ),
    }


# ============================================================
# HISTORICAL PAPER SIMULATION ENDPOINT
# ============================================================

@router.post("/simulate")
def simulate_historical_orders(
    request: PaperSimulationRequest,
):
    """
    Run hypothetical orders over supplied historical candles.

    The endpoint does not:
        - Contact a broker.
        - Read broker account balances.
        - Retrieve live market prices.
        - Place real orders.
        - Persist simulated transactions.

    The resulting report is returned to the caller.
    """

    try:

        # ----------------------------------------------------
        # 1. Validate instrument identity
        # ----------------------------------------------------

        symbol = _normalise_symbol(
            request.symbol
        )

        timeframe = _normalise_timeframe(
            request.timeframe
        )

        # ----------------------------------------------------
        # 2. Convert and validate historical candles
        # ----------------------------------------------------

        candles = _convert_candles(
            symbol=symbol,
            timeframe=timeframe,
            rows=request.candles,
        )

        # ----------------------------------------------------
        # 3. Convert hypothetical orders
        # ----------------------------------------------------

        orders = _convert_orders(
            request.orders
        )

        # ----------------------------------------------------
        # 4. Convert simulated account configuration
        # ----------------------------------------------------

        config = _convert_config(
            request.config
        )

        # ----------------------------------------------------
        # 5. Run the paper execution engine
        # ----------------------------------------------------

        report = run_paper_simulation(
            candles=candles,
            orders=orders,
            config=config,
        )

        # ----------------------------------------------------
        # 6. Add API execution metadata
        # ----------------------------------------------------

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

    except ValueError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc


# ============================================================
# MODULE EXPORTS
# ============================================================

__all__ = [
    "router",
    "PaperCandleInput",
    "PaperOrderInput",
    "PaperSimulationConfigInput",
    "PaperSimulationRequest",
]
