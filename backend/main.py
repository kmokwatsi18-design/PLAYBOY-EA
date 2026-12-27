
"""
PLAYBOY EA - FastAPI Application
Historical analysis API only.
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

APP_VERSION = "2.0.0"
MAX_CANDLES_PER_SERIES = 50_000
MAX_ADDITIONAL_TIMEFRAMES = 8
MAX_ADDITIONAL_INSTRUMENTS = 25


# =========================================================
# API DATA MODELS
# =========================================================

class CandleInput(BaseModel):
    timestamp: str = Field(min_length=1, max_length=64)
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    volume: float = Field(default=0.0, ge=0)

    class Config:
        extra = "forbid"


class HistoricalAnalysisRequest(BaseModel):
    symbol: str = Field(min_length=3, max_length=20)
    timeframe: str = Field(min_length=2, max_length=3)
    candles: List[CandleInput]

    liquidity_tolerance: float = Field(ge=0)

    analysis_timezone: str = Field(
        default="America/New_York",
        min_length=1,
        max_length=64,
    )

    left_bars: int = Field(default=2, ge=1, le=20)
    right_bars: int = Field(default=2, ge=1, le=20)

    minimum_touches: int = Field(default=2, ge=2, le=50)
    minimum_penetration: float = Field(default=0.0, ge=0)

    minimum_displacement_atr: float = Field(default=0.5, ge=0)
    minimum_fvg_atr: float = Field(default=0.0, ge=0)

    fibonacci_confluence_tolerance: float = Field(
        default=0.0,
        ge=0,
    )

    agreement_threshold: float = Field(
        default=0.60,
        gt=0.50,
        le=1.0,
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


# =========================================================
# APPLICATION
# =========================================================

app = FastAPI(
    title="PLAYBOY EA",
    description=(
        "Historical market analysis and offline research API. "
        "No live execution or broker connection."
    ),
    version=APP_VERSION,
)


# =========================================================
# DATA CONVERSION
# =========================================================

def _convert_candles(
    symbol: str,
    timeframe: str,
    rows: List[CandleInput],
) -> List[Candle]:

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

        timeframe = raw_timeframe.strip().upper()

        if timeframe not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe: {raw_timeframe}."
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

        if not isinstance(raw_symbol, str) or not raw_symbol.strip():
            raise ValueError(
                "Instrument keys must be non-empty symbols."
            )

        symbol = raw_symbol.strip().upper()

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


# =========================================================
# GENERAL ENDPOINTS
# =========================================================

@app.get("/")
def home():

    return {
        "system": "PLAYBOY EA",
        "status": "API_AVAILABLE",
        "version": APP_VERSION,
        "mode": "HISTORICAL ANALYSIS ONLY",
        "markets": [
            "XAUUSD",
            "FOREX",
        ],
        "intelligence": "HYBRID DETERMINISTIC ANALYSIS",
        "live_execution": False,
        "timeframes": [
            "M1",
            "M5",
            "M15",
            "M30",
            "H1",
            "H4",
            "D1",
            "W1",
            "MN",
        ],
    }


@app.get("/health")
def health():

    return {
        "status": "HEALTHY",
        "application": "PLAYBOY EA",
        "version": APP_VERSION,
    }


@app.get("/api/system/status")
def system_status():

    return {
        "engine": "PLAYBOY EA",
        "status": "API_AVAILABLE",
        "analysis_engine": "INTEGRATED_NOT_FULLY_VALIDATED",
        "simulation_engine": "HISTORICAL_MODULES_AVAILABLE",
        "market_data_source": (
            "CLIENT_SUPPLIED_HISTORICAL_CANDLES"
        ),
        "live_execution": False,
        "broker_connection": False,
        "full_validation": "PENDING_FINAL_TESTING_PHASE",
    }


@app.get("/api/markets")
def markets():

    return {
        "supported_markets": [
            "XAUUSD",
            "FOREX_MAJOR",
            "FOREX_MINOR",
            "FOREX_EXOTIC",
        ],
        "supported_timeframes": [
            "M1",
            "M5",
            "M15",
            "M30",
            "H1",
            "H4",
            "D1",
            "W1",
            "MN",
        ],
        "data_status": (
            "HISTORICAL DATA MUST BE SUPPLIED BY CLIENT"
        ),
        "live_market_feed": False,
    }


# =========================================================
# ANALYSIS CAPABILITIES
# =========================================================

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

        "live_execution": False,
        "trade_instructions": False,

        "machine_learning_status": (
            "NOT_TRAINED_OR_CONNECTED"
        ),
    }


# =========================================================
# MAIN HISTORICAL ANALYSIS ENDPOINT
# =========================================================

@app.post("/api/analysis/historical")
def historical_analysis(
    request: HistoricalAnalysisRequest,
):
    """
    Analyse historical candle data.

    This endpoint returns descriptive historical observations.
    It does not create trade instructions or execute transactions.
    """

    try:

        symbol = request.symbol.strip().upper()
        timeframe = request.timeframe.strip().upper()

        if timeframe not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe: {request.timeframe}."
            )

        primary_candles = _convert_candles(
            symbol=symbol,
            timeframe=timeframe,
            rows=request.candles,
        )

        timeframe_data = _convert_timeframe_data(
            symbol=symbol,
            timeframe_data=request.timeframe_data,
        )

        additional_market_data = (
            _convert_additional_market_data(
                primary_symbol=symbol,
                timeframe=timeframe,
                market_data=request.additional_market_data,
            )
        )

        config = HistoricalAnalysisConfig(
            liquidity_tolerance=request.liquidity_tolerance,
            analysis_timezone=request.analysis_timezone,
            left_bars=request.left_bars,
            right_bars=request.right_bars,
            minimum_touches=request.minimum_touches,
            minimum_penetration=request.minimum_penetration,
            minimum_displacement_atr=(
                request.minimum_displacement_atr
            ),
            minimum_fvg_atr=request.minimum_fvg_atr,
            fibonacci_confluence_tolerance=(
                request.fibonacci_confluence_tolerance
            ),
            agreement_threshold=request.agreement_threshold,
            minimum_directional_observations=(
                request.minimum_directional_observations
            ),
            event_limit=request.event_limit,
        )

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
