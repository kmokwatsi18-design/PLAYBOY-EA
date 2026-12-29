"""
PLAYBOY EA - Main FastAPI Application
Version: 2.6.0

Historical analysis, storage, signals, paper simulation, analytics,
robustness and strategy evaluation, plus the web pages.

Research and offline simulation only.
No live broker connectivity. No real-money order execution.

Optional environment settings:
    PLAYBOY_FRONTEND_DIR   folder holding the HTML pages
    PLAYBOY_USER           login name
    PLAYBOY_PASSWORD       turns login on when set (use HTTPS)
    PLAYBOY_CORS_ORIGINS   comma-separated origins of a separate frontend
"""

from __future__ import annotations

import logging
import os
import secrets
from base64 import b64encode
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from backend.analytics_api import router as analytics_router
from backend.core.analysis_orchestrator import (
    HistoricalAnalysisConfig,
    run_historical_analysis,
)
from backend.core.market_data import Candle, SUPPORTED_TIMEFRAMES, validate_candles
from backend.paper_api import router as paper_router
from backend.robustness_api import router as robustness_router
from backend.storage_api import router as storage_router
from backend.strategy_evaluation_api import router as strategy_evaluation_router

logger = logging.getLogger(__name__)

# The signal API is optional: only a missing file is tolerated.
try:
    from backend.signal_api import router as signal_router
except ModuleNotFoundError as exc:
    if exc.name != "backend.signal_api":
        raise
    signal_router = None
    logger.warning("backend/signal_api.py not found; signals are disabled.")


APP_NAME = "PLAYBOY EA"
APP_VERSION = "2.6.0"

MAX_CANDLES_PER_SERIES = 50_000
MAX_ADDITIONAL_TIMEFRAMES = 8
MAX_ADDITIONAL_INSTRUMENTS = 25

SUPPORTED_MARKETS = ["XAUUSD", "FOREX_MAJOR", "FOREX_MINOR", "FOREX_EXOTIC"]
SUPPORTED_TIMEFRAME_LIST = ["M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1", "MN"]

# Features this application never enables.
OFFLINE = {"live_market_feed": False, "broker_connection": False, "live_execution": False}


class CandleInput(BaseModel):
    timestamp: str = Field(min_length=1, max_length=64)
    open: float = Field(gt=0, allow_inf_nan=False)
    high: float = Field(gt=0, allow_inf_nan=False)
    low: float = Field(gt=0, allow_inf_nan=False)
    close: float = Field(gt=0, allow_inf_nan=False)
    volume: float = Field(default=0.0, ge=0, allow_inf_nan=False)

    class Config:
        extra = "forbid"


class HistoricalAnalysisRequest(BaseModel):
    symbol: str = Field(min_length=3, max_length=20)
    timeframe: str = Field(min_length=2, max_length=3)
    candles: List[CandleInput]
    liquidity_tolerance: float = Field(ge=0, allow_inf_nan=False)
    analysis_timezone: str = Field(default="America/New_York", min_length=1, max_length=64)
    left_bars: int = Field(default=2, ge=1, le=20)
    right_bars: int = Field(default=2, ge=1, le=20)
    minimum_touches: int = Field(default=2, ge=2, le=50)
    minimum_penetration: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    minimum_displacement_atr: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    minimum_fvg_atr: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    fibonacci_confluence_tolerance: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    agreement_threshold: float = Field(default=0.60, gt=0.50, le=1.0, allow_inf_nan=False)
    minimum_directional_observations: int = Field(default=2, ge=1, le=5)
    event_limit: int = Field(default=100, ge=1, le=1000)
    timeframe_data: Optional[Dict[str, List[CandleInput]]] = None
    additional_market_data: Optional[Dict[str, List[CandleInput]]] = None

    class Config:
        extra = "forbid"


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description=(
        "Historical market research and offline simulation. "
        "No live broker connection or real-money execution."
    ),
)

for router in (
    storage_router, paper_router, analytics_router,
    robustness_router, strategy_evaluation_router, signal_router,
):
    if router is not None:
        app.include_router(router)


# ---------------------------------------------------------
# Login, cross-origin access and compression
# ---------------------------------------------------------

@app.middleware("http")
async def require_login(request: Request, call_next):
    password = os.getenv("PLAYBOY_PASSWORD", "")

    if password and request.url.path != "/health" and request.method != "OPTIONS":
        login = f"{os.getenv('PLAYBOY_USER', '')}:{password}"
        expected = "Basic " + b64encode(login.encode()).decode()
        given = request.headers.get("authorization", "")

        if not secrets.compare_digest(given.encode(), expected.encode()):
            return Response(
                "Login required.",
                status_code=401,
                headers={"WWW-Authenticate": 'Basic realm="PLAYBOY EA"'},
            )

    return await call_next(request)


app.add_middleware(GZipMiddleware, minimum_size=1000)

cors_origins = [
    origin.strip()
    for origin in os.getenv("PLAYBOY_CORS_ORIGINS", "").split(",")
    if origin.strip()
]

if cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Accept"],
    )


# ---------------------------------------------------------
# Input conversion
# ---------------------------------------------------------

def _normalise_symbol(symbol: str) -> str:
    value = symbol.strip().upper()

    if not value:
        raise ValueError("Symbol cannot be empty.")
    if len(value) > 20:
        raise ValueError("Symbol is too long.")

    return value


def _normalise_timeframe(timeframe: str) -> str:
    value = timeframe.strip().upper()

    if value not in SUPPORTED_TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe: {timeframe}.")

    return value


def _convert_candles(symbol: str, timeframe: str, rows: List[CandleInput]) -> List[Candle]:
    if not rows:
        raise ValueError(f"{symbol} {timeframe} contains no candles.")
    if len(rows) < 2:
        raise ValueError(f"{symbol} {timeframe} requires at least two candles.")
    if len(rows) > MAX_CANDLES_PER_SERIES:
        raise ValueError(
            f"{symbol} {timeframe} exceeds the maximum of {MAX_CANDLES_PER_SERIES} candles."
        )

    candles = [
        Candle(
            symbol=symbol, timeframe=timeframe, timestamp=row.timestamp,
            open=row.open, high=row.high, low=row.low,
            close=row.close, volume=row.volume,
        )
        for row in rows
    ]
    validate_candles(candles)

    return candles


def _convert_timeframe_data(symbol: str, data) -> Optional[dict]:
    if data is None:
        return None
    if len(data) > MAX_ADDITIONAL_TIMEFRAMES:
        raise ValueError("Too many additional timeframes supplied.")

    converted = {}

    for raw, rows in data.items():
        timeframe = _normalise_timeframe(raw)

        if timeframe in converted:
            raise ValueError(f"Duplicate timeframe: {timeframe}.")

        converted[timeframe] = _convert_candles(symbol, timeframe, rows)

    return converted


def _convert_additional_market_data(primary: str, timeframe: str, data) -> Optional[dict]:
    if data is None:
        return None
    if not data:
        raise ValueError("Additional market data cannot be empty.")
    if len(data) > MAX_ADDITIONAL_INSTRUMENTS:
        raise ValueError("Too many additional instruments supplied.")

    converted = {}

    for raw, rows in data.items():
        symbol = _normalise_symbol(raw)

        if symbol == primary:
            raise ValueError("Do not repeat the primary symbol in additional_market_data.")
        if symbol in converted:
            raise ValueError(f"Duplicate instrument: {symbol}.")

        converted[symbol] = _convert_candles(symbol, timeframe, rows)

    return converted


# ---------------------------------------------------------
# Web pages
# ---------------------------------------------------------

def _find_frontend() -> Optional[Path]:
    configured = os.getenv("PLAYBOY_FRONTEND_DIR")

    if configured:
        folders = [Path(configured)]
    else:
        here = Path(__file__).resolve().parent
        folders = [
            base / name
            for base in (here, here.parent)
            for name in ("frontend", "static", "web", "dashboard", "public", "")
        ]

    return next((f for f in folders if (f / "index.html").is_file()), None)


FRONTEND = _find_frontend()


def _page(name: str) -> FileResponse:
    # Only the named pages are served, never the rest of the folder.
    if FRONTEND is None or not (FRONTEND / name).is_file():
        raise HTTPException(status_code=404, detail=f"{name} was not found.")

    return FileResponse(FRONTEND / name, headers={"Cache-Control": "no-cache"})


@app.get("/index.html", include_in_schema=False)
def dashboard_page():
    return _page("index.html")


@app.get("/chart.html", include_in_schema=False)
def chart_page():
    return _page("chart.html")


@app.get("/import.html", include_in_schema=False)
def import_page():
    return _page("import.html")


# ---------------------------------------------------------
# API
# ---------------------------------------------------------

@app.get("/")
def home():
    if FRONTEND is not None:
        return _page("index.html")

    return {
        "system": APP_NAME,
        "version": APP_VERSION,
        "status": "API_AVAILABLE",
        "mode": "HISTORICAL_ANALYSIS_AND_OFFLINE_RESEARCH",
        "markets": SUPPORTED_MARKETS,
        "timeframes": SUPPORTED_TIMEFRAME_LIST,
        "storage": "SQLITE_HISTORICAL_STORAGE",
        "historical_analysis": True,
        "paper_simulation": True,
        "performance_analytics": True,
        "monte_carlo_analysis": True,
        "walk_forward_analysis": True,
        "strategy_evaluation": True,
        **OFFLINE,
    }


@app.get("/health")
def health():
    return {
        "status": "HEALTHY",
        "application": APP_NAME,
        "version": APP_VERSION,
        "api_available": True,
        "historical_analysis": True,
        "historical_storage_api": True,
        "paper_execution_api": True,
        "performance_analytics_api": True,
        "robustness_api": True,
        "strategy_evaluation_api": True,
        "signal_api": signal_router is not None,
        **OFFLINE,
    }


@app.get("/api/system/status")
def system_status():
    registered = "ROUTER_REGISTERED_NOT_FULLY_VALIDATED"

    return {
        "engine": APP_NAME,
        "version": APP_VERSION,
        "status": "API_AVAILABLE",
        "analysis_engine": "INTEGRATED_NOT_FULLY_VALIDATED",
        "historical_storage": "SQLITE_ROUTER_REGISTERED",
        "paper_execution_api": registered,
        "performance_analytics_api": registered,
        "robustness_api": registered,
        "strategy_evaluation_api": registered,
        "signal_api": registered if signal_router is not None else "NOT_INSTALLED",
        "market_data_source": "CLIENT_SUPPLIED_HISTORICAL_CANDLES",
        "full_validation": "PENDING_FINAL_TESTING_PHASE",
        **OFFLINE,
    }


@app.get("/api/markets")
def markets():
    return {
        "supported_markets": SUPPORTED_MARKETS,
        "supported_timeframes": SUPPORTED_TIMEFRAME_LIST,
        "data_status": "HISTORICAL_DATA_MUST_BE_IMPORTED_OR_SUPPLIED",
        "live_market_feed": False,
        "live_execution": False,
    }


@app.get("/api/analysis/capabilities")
def analysis_capabilities():
    return {
        "scope": "HISTORICAL_ANALYSIS_ONLY",
        "analysis_groups": [
            "data_quality", "technical_indicators", "market_structure",
            "smart_money_concepts", "ict_historical_context", "fibonacci",
            "multi_timeframe_context", "candlestick_patterns",
            "momentum_divergence", "market_regime", "support_resistance",
            "volume_analysis", "market_sessions", "market_statistics",
            "cross_market_correlation_optional",
        ],
        "required_input": ["symbol", "timeframe", "candles", "liquidity_tolerance"],
        "maximum_candles_per_series": MAX_CANDLES_PER_SERIES,
        "additional_timeframes_limit": MAX_ADDITIONAL_TIMEFRAMES,
        "additional_instruments_limit": MAX_ADDITIONAL_INSTRUMENTS,
        "machine_learning_status": "NOT_TRAINED_OR_CONNECTED",
        "trade_instructions": False,
        "live_execution": False,
    }


@app.post("/api/analysis/historical")
def historical_analysis(request: HistoricalAnalysisRequest):
    """Run the deterministic analysis pipeline on the supplied history."""

    try:
        symbol = _normalise_symbol(request.symbol)
        timeframe = _normalise_timeframe(request.timeframe)

        candles = _convert_candles(symbol, timeframe, request.candles)
        timeframe_data = _convert_timeframe_data(symbol, request.timeframe_data)
        additional = _convert_additional_market_data(
            symbol, timeframe, request.additional_market_data
        )

        # These request fields map one for one onto the engine settings.
        config = HistoricalAnalysisConfig(**{
            name: getattr(request, name)
            for name in (
                "liquidity_tolerance", "analysis_timezone", "left_bars",
                "right_bars", "minimum_touches", "minimum_penetration",
                "minimum_displacement_atr", "minimum_fvg_atr",
                "fibonacci_confluence_tolerance", "agreement_threshold",
                "minimum_directional_observations", "event_limit",
            )
        })

        return run_historical_analysis(
            candles=candles,
            config=config,
            timeframe_data=timeframe_data,
            additional_market_data=additional,
        )

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api")
def api_information():
    paper, analytics = "/api/paper", "/api/paper/analytics"

    groups = {
        "paper_execution_endpoints": {
            "capabilities": f"GET {paper}/capabilities",
            "simulate": f"POST {paper}/simulate",
            "history_list": f"GET {paper}/history",
            "history_detail": f"GET {paper}/history/{{run_id}}",
        },
        "performance_analytics_endpoints": {
            "capabilities": f"GET {analytics}/capabilities",
            "single_run": f"GET {analytics}/{{run_id}}",
            "compare_runs": f"GET {analytics}/compare",
        },
        "robustness_endpoints": {
            "capabilities": "GET /api/robustness/capabilities",
            "monte_carlo": "POST /api/robustness/monte-carlo/{run_id}",
            "walk_forward": "POST /api/robustness/walk-forward",
        },
        "strategy_evaluation_endpoints": {
            "capabilities": "GET /api/strategy-evaluation/capabilities",
            "walk_forward": "POST /api/strategy-evaluation/walk-forward",
        },
        "storage_endpoints": {
            "health": "GET /api/storage/health",
            "import_candles": "POST /api/storage/candles",
            "list_datasets": "GET /api/storage/datasets",
            "dataset_summary": "GET /api/storage/datasets/{symbol}/{timeframe}",
            "fetch_candles": "GET /api/storage/candles/{symbol}/{timeframe}",
        },
    }
    names = [
        "system", "markets", "analysis", "storage", "paper_execution",
        "performance_analytics", "robustness_analysis", "strategy_evaluation",
    ]

    if signal_router is not None:
        names.append("signals")
        groups["signal_endpoints"] = {
            "capabilities": "GET /api/signals/capabilities",
            "validate": "POST /api/signals/validate",
            "generate": "POST /api/signals/generate",
        }

    return {
        "application": APP_NAME,
        "version": APP_VERSION,
        "status": "API_AVAILABLE",
        "documentation": "/docs",
        "available_api_groups": names,
        "historical_analysis_endpoint": "/api/analysis/historical",
        **groups,
        "scope": "HISTORICAL_RESEARCH_AND_OFFLINE_SIMULATION",
        **OFFLINE,
    }


__all__ = ["app", "APP_NAME", "APP_VERSION", "HistoricalAnalysisRequest"]
