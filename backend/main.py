"""
PLAYBOY EA - FastAPI Application
Version: 2.4.0

Historical market analysis, persistent historical data storage,
offline paper execution, historical performance analytics,
and historical robustness analysis.

No live trading execution.
No broker connectivity.
No real order placement.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.core.analysis_orchestrator import (
    HistoricalAnalysisConfig,
    run_historical_analysis,
)

from backend.core.market_data import (
    Candle,
    SUPPORTED_TIMEFRAMES,
    validate_candles,
)

from backend.storage_api import router as storage_router
from backend.paper_api import router as paper_router
from backend.analytics_api import router as analytics_router
from backend.robustness_api import router as robustness_router


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

APP_NAME = "PLAYBOY EA"
APP_VERSION = "2.4.0"

MAX_CANDLES_PER_SERIES = 50_000
MAX_ADDITIONAL_TIMEFRAMES = 8
MAX_ADDITIONAL_INSTRUMENTS = 25

SUPPORTED_MARKETS = [
    "XAUUSD",
    "FOREX_MAJOR",
    "FOREX_MINOR",
    "FOREX_EXOTIC",
]

SUPPORTED_TIMEFRAME_LIST = [
    "M1",
    "M5",
    "M15",
    "M30",
    "H1",
    "H4",
    "D1",
    "W1",
    "MN",
]


# ============================================================
# API DATA MODELS
# ============================================================

class CandleInput(BaseModel):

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


class HistoricalAnalysisRequest(BaseModel):

    symbol: str = Field(
        min_length=3,
        max_length=20,
    )

    timeframe: str = Field(
        min_length=2,
        max_length=3,
    )

    candles: List[CandleInput]

    liquidity_tolerance: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    analysis_timezone: str = Field(
        default="America/New_York",
        min_length=1,
        max_length=64,
    )

    left_bars: int = Field(
        default=2,
        ge=1,
        le=20,
    )

    right_bars: int = Field(
        default=2,
        ge=1,
        le=20,
    )

    minimum_touches: int = Field(
        default=2,
        ge=2,
        le=50,
    )

    minimum_penetration: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )

    minimum_displacement_atr: float = Field(
        default=0.5,
        ge=0,
        allow_inf_nan=False,
    )

    minimum_fvg_atr: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )

    fibonacci_confluence_tolerance: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )

    agreement_threshold: float = Field(
        default=0.60,
        gt=0.50,
        le=1.0,
        allow_inf_nan=False,
    )

    minimum_directional_observations: int = Field(
        default=2,
        ge=1,
        le=5,
    )

    event_limit: int = Field(
        default=100,
        ge=1,
        le=1000,
    )

    timeframe_data: Optional[
        Dict[str, List[CandleInput]]
    ] = None

    additional_market_data: Optional[
        Dict[str, List[CandleInput]]
    ] = None

    class Config:
        extra = "forbid"


# ============================================================
# APPLICATION INITIALISATION
# ============================================================

app = FastAPI(
    title=APP_NAME,
    description=(
        "Historical market analysis, persistent historical "
        "data storage, offline paper execution, historical "
        "performance analytics, and historical robustness "
        "analysis. No live broker connectivity or real-money "
        "execution."
    ),
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)


# ============================================================
# ROUTER REGISTRATION
# ============================================================

# Persistent historical market data.
app.include_router(storage_router)

# Historical paper simulation.
app.include_router(paper_router)

# Historical performance analytics.
app.include_router(analytics_router)

# Monte Carlo and walk-forward robustness analysis.
app.include_router(robustness_router)


# ============================================================
# DATA CONVERSION AND VALIDATION
# ============================================================

def _normalise_symbol(symbol: str) -> str:

    if not isinstance(symbol, str):
        raise ValueError("Symbol must be text.")

    value = symbol.strip().upper()

    if not value:
        raise ValueError("Symbol cannot be empty.")

    if len(value) > 20:
        raise ValueError("Symbol is too long.")

    return value


def _normalise_timeframe(timeframe: str) -> str:

    if not isinstance(timeframe, str):
        raise ValueError("Timeframe must be text.")

    value = timeframe.strip().upper()

    if value not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"Unsupported timeframe: {timeframe}."
        )

    return value


def _convert_candles(
    symbol: str,
    timeframe: str,
    rows: List[CandleInput],
) -> List[Candle]:
    """
    Convert validated API records into Candle objects.

    The underlying market-data validator enforces:
    - One symbol and timeframe per series.
    - Valid OHLC relationships.
    - Finite positive prices.
    - Non-negative finite volume.
    - Timezone-aware timestamps.
    - Strict chronological ordering.
    """

    if not rows:
        raise ValueError(
            f"{symbol} {timeframe} contains no candles."
        )

    if len(rows) < 2:
        raise ValueError(
            f"{symbol} {timeframe} requires at least two candles."
        )

    if len(rows) > MAX_CANDLES_PER_SERIES:
        raise ValueError(
            f"{symbol} {timeframe} exceeds the maximum of "
            f"{MAX_CANDLES_PER_SERIES} candles."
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
# MULTI-TIMEFRAME DATA CONVERSION
# ============================================================

def _convert_timeframe_data(
    symbol: str,
    timeframe_data: Optional[
        Dict[str, List[CandleInput]]
    ],
) -> Optional[dict]:

    if timeframe_data is None:
        return None

    if len(timeframe_data) > MAX_ADDITIONAL_TIMEFRAMES:
        raise ValueError(
            "Too many additional timeframes supplied."
        )

    converted = {}

    for raw_timeframe, rows in timeframe_data.items():

        if not isinstance(raw_timeframe, str):
            raise ValueError(
                "Timeframe keys must be strings."
            )

        timeframe = _normalise_timeframe(
            raw_timeframe
        )

        if timeframe in converted:
            raise ValueError(
                f"Duplicate timeframe: {timeframe}."
            )

        converted[timeframe] = _convert_candles(
            symbol=symbol,
            timeframe=timeframe,
            rows=rows,
        )

    return converted


# ============================================================
# ADDITIONAL MARKET DATA CONVERSION
# ============================================================

def _convert_additional_market_data(
    primary_symbol: str,
    timeframe: str,
    market_data: Optional[
        Dict[str, List[CandleInput]]
    ],
) -> Optional[dict]:

    if market_data is None:
        return None

    if not market_data:
        raise ValueError(
            "Additional market data cannot be empty."
        )

    if len(market_data) > MAX_ADDITIONAL_INSTRUMENTS:
        raise ValueError(
            "Too many additional instruments supplied."
        )

    converted = {}

    for raw_symbol, rows in market_data.items():

        symbol = _normalise_symbol(raw_symbol)

        if symbol == primary_symbol:
            raise ValueError(
                "Do not repeat the primary symbol in "
                "additional_market_data."
            )

        if symbol in converted:
            raise ValueError(
                f"Duplicate instrument: {symbol}."
            )

        converted[symbol] = _convert_candles(
            symbol=symbol,
            timeframe=timeframe,
            rows=rows,
        )

    return converted


# ============================================================
# GENERAL ENDPOINTS
# ============================================================

@app.get("/")
def home():

    return {
        "system": APP_NAME,
        "status": "API_AVAILABLE",
        "version": APP_VERSION,

        "mode": (
            "HISTORICAL_ANALYSIS_PAPER_SIMULATION_ANALYTICS"
            "_AND_ROBUSTNESS"
        ),

        "markets": SUPPORTED_MARKETS,

        "intelligence": (
            "HYBRID DETERMINISTIC ANALYSIS"
        ),

        "storage": "SQLITE_HISTORICAL_STORAGE",

        "paper_execution": True,
        "performance_analytics": True,
        "robustness_analysis": True,

        "live_market_feed": False,
        "live_execution": False,
        "broker_connection": False,

        "timeframes": SUPPORTED_TIMEFRAME_LIST,
    }


@app.get("/health")
def health():

    return {
        "status": "HEALTHY",
        "application": APP_NAME,
        "version": APP_VERSION,

        "api_available": True,
        "historical_analysis": True,
        "paper_execution_api": True,
        "performance_analytics_api": True,
        "robustness_api": True,

        "live_execution": False,
        "broker_connection": False,
    }


@app.get("/api/system/status")
def system_status():

    return {
        "engine": APP_NAME,
        "version": APP_VERSION,
        "status": "API_AVAILABLE",

        "analysis_engine": (
            "INTEGRATED_NOT_FULLY_VALIDATED"
        ),

        "simulation_engine": (
            "PAPER_EXECUTION_API_REGISTERED_NOT_VALIDATED"
        ),

        "historical_storage": (
            "SQLITE_ROUTER_REGISTERED"
        ),

        "paper_execution_api": (
            "ROUTER_REGISTERED"
        ),

        "performance_analytics_api": (
            "ROUTER_REGISTERED_NOT_FULLY_VALIDATED"
        ),

        "robustness_api": (
            "ROUTER_REGISTERED_NOT_FULLY_VALIDATED"
        ),

        "market_data_source": (
            "CLIENT_SUPPLIED_HISTORICAL_CANDLES"
        ),

        "live_market_feed": False,
        "live_execution": False,
        "broker_connection": False,

        "full_validation": (
            "PENDING_FINAL_TESTING_PHASE"
        ),
    }


@app.get("/api/markets")
def markets():

    return {
        "supported_markets": SUPPORTED_MARKETS,

        "supported_timeframes": (
            SUPPORTED_TIMEFRAME_LIST
        ),

        "data_status": (
            "HISTORICAL_DATA_MUST_BE_SUPPLIED_BY_CLIENT"
        ),

        "live_market_feed": False,
        "live_execution": False,
    }


# ============================================================
# ANALYSIS CAPABILITIES
# ============================================================

@app.get("/api/analysis/capabilities")
def analysis_capabilities():

    return {
        "scope": "HISTORICAL_ANALYSIS_ONLY",

        "analysis_groups": [
            "data_quality",
            "technical_indicators_and_market_structure",
            "smart_money_concepts",
            "ict_historical_context",
            "fibonacci",
            "multi_timeframe_context",
            "candlestick_patterns",
            "momentum_divergence",
            "market_regime",
            "support_resistance",
            "volume_analysis",
            "market_sessions",
            "market_statistics",
            "cross_market_correlation_optional",
        ],

        "required_input": [
            "symbol",
            "timeframe",
            "candles",
            "liquidity_tolerance",
        ],

        "maximum_candles_per_series": (
            MAX_CANDLES_PER_SERIES
        ),

        "additional_timeframes_limit": (
            MAX_ADDITIONAL_TIMEFRAMES
        ),

        "additional_instruments_limit": (
            MAX_ADDITIONAL_INSTRUMENTS
        ),

        "live_execution": False,
        "trade_instructions": False,

        "machine_learning_status": (
            "NOT_TRAINED_OR_CONNECTED"
        ),
    }


# ============================================================
# HISTORICAL ANALYSIS ENDPOINT
# ============================================================

@app.post("/api/analysis/historical")
def historical_analysis(
    request: HistoricalAnalysisRequest,
):
    """
    Run the historical analysis orchestration pipeline.

    Returns descriptive observations about supplied historical
    candle data.

    No broker connectivity or transaction execution.
    """

    try:

        symbol = _normalise_symbol(
            request.symbol
        )

        timeframe = _normalise_timeframe(
            request.timeframe
        )

        # Primary historical dataset.
        primary_candles = _convert_candles(
            symbol=symbol,
            timeframe=timeframe,
            rows=request.candles,
        )

        # Additional timeframes.
        timeframe_data = _convert_timeframe_data(
            symbol=symbol,
            timeframe_data=request.timeframe_data,
        )

        # Additional instruments.
        additional_market_data = (
            _convert_additional_market_data(
                primary_symbol=symbol,
                timeframe=timeframe,
                market_data=request.additional_market_data,
            )
        )

        # Configure analysis engines.
        config = HistoricalAnalysisConfig(
            liquidity_tolerance=(
                request.liquidity_tolerance
            ),

            analysis_timezone=(
                request.analysis_timezone
            ),

            left_bars=request.left_bars,
            right_bars=request.right_bars,

            minimum_touches=(
                request.minimum_touches
            ),

            minimum_penetration=(
                request.minimum_penetration
            ),

            minimum_displacement_atr=(
                request.minimum_displacement_atr
            ),

            minimum_fvg_atr=(
                request.minimum_fvg_atr
            ),

            fibonacci_confluence_tolerance=(
                request.fibonacci_confluence_tolerance
            ),

            agreement_threshold=(
                request.agreement_threshold
            ),

            minimum_directional_observations=(
                request.minimum_directional_observations
            ),

            event_limit=request.event_limit,
        )

        # Run historical analysis.
        report = run_historical_analysis(
            candles=primary_candles,
            config=config,
            timeframe_data=timeframe_data,
            additional_market_data=additional_market_data,
        )

        return report

    except ValueError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc


# ============================================================
# API INFORMATION
# ============================================================

@app.get("/api")
def api_information():

    return {
        "application": APP_NAME,
        "version": APP_VERSION,
        "status": "API_AVAILABLE",

        "available_api_groups": [
            "system",
            "markets",
            "analysis",
            "storage",
            "paper_execution",
            "performance_analytics",
            "robustness_analysis",
        ],

        "documentation": "/docs",

        "historical_analysis_endpoint": (
            "/api/analysis/historical"
        ),

        "paper_execution_endpoints": {
            "capabilities": (
                "GET /api/paper/capabilities"
            ),

            "simulate": (
                "POST /api/paper/simulate"
            ),

            "history_list": (
                "GET /api/paper/history"
            ),

            "history_detail": (
                "GET /api/paper/history/{run_id}"
            ),
        },

        "performance_analytics_endpoints": {
            "capabilities": (
                "GET /api/paper/analytics/capabilities"
            ),

            "single_run": (
                "GET /api/paper/analytics/{run_id}"
            ),

            "compare_runs": (
                "GET /api/paper/analytics/compare"
            ),
        },

        "robustness_endpoints": {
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

        "storage_endpoints": {
            "health": (
                "/api/storage/health"
            ),

            "import_candles": (
                "POST /api/storage/candles"
            ),

            "list_datasets": (
                "GET /api/storage/datasets"
            ),

            "dataset_summary": (
                "GET /api/storage/datasets/{symbol}/{timeframe}"
            ),

            "fetch_candles": (
                "GET /api/storage/candles/{symbol}/{timeframe}"
            ),
        },

        "live_market_feed": False,
        "live_execution": False,
        "broker_connection": False,

        "scope": (
            "HISTORICAL_RESEARCH_AND_OFFLINE_SIMULATION"
        ),
    }


# ============================================================
# MODULE EXPORTS
# ============================================================

__all__ = [
    "app",
    "APP_NAME",
    "APP_VERSION",
    "HistoricalAnalysisRequest",
]