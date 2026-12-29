"""
PLAYBOY EA - Automatic Signal API
Version: 1.1.0

Provides historical signal-generation endpoints.

No live prices.
No broker connection.
No order execution.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from contextlib import contextmanager
from typing import Iterator, List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.core.market_data import (
    Candle,
    SUPPORTED_TIMEFRAMES,
    validate_candles,
)
from backend.core.signal_engine import (
    ENGINE_NAME,
    ENGINE_VERSION,
    SignalConfig,
    generate_trade_signal,
)


API_NAME = "PLAYBOY EA Automatic Signal API"
API_VERSION = "1.1.0"

MAX_API_CANDLES = 10_000
DEFAULT_MINIMUM_HISTORY = 60

# Allows EURUSD, EUR/USD, XAUUSD.m, US30#, BTC-USD, and so on.
SYMBOL_PATTERN = re.compile(r"[A-Z0-9._/#-]{3,20}")

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/signals",
    tags=["Automatic Signals"],
)


class SignalCandleInput(BaseModel):

    timestamp: str = Field(min_length=1, max_length=64)

    open: float = Field(gt=0, allow_inf_nan=False)
    high: float = Field(gt=0, allow_inf_nan=False)
    low: float = Field(gt=0, allow_inf_nan=False)
    close: float = Field(gt=0, allow_inf_nan=False)

    volume: float = Field(default=0.0, ge=0, allow_inf_nan=False)

    class Config:
        extra = "forbid"


class SignalConfigInput(BaseModel):

    minimum_history: int = Field(
        default=DEFAULT_MINIMUM_HISTORY, ge=50, le=MAX_API_CANDLES
    )
    minimum_score: int = Field(default=4, ge=3, le=6)
    reward_risk_ratio: float = Field(
        default=2.0, ge=1.0, le=10.0, allow_inf_nan=False
    )
    stop_lookback: int = Field(default=7, ge=2, le=100)
    structure_lookback: int = Field(default=8, ge=1, le=100)
    stop_atr_buffer: float = Field(
        default=0.20, ge=0, le=2.0, allow_inf_nan=False
    )
    minimum_stop_atr: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    maximum_stop_atr: float = Field(default=3.5, gt=0, allow_inf_nan=False)

    bullish_rsi_minimum: float = Field(
        default=50.0, ge=0, le=100, allow_inf_nan=False
    )
    bullish_rsi_maximum: float = Field(
        default=68.0, ge=0, le=100, allow_inf_nan=False
    )
    bearish_rsi_minimum: float = Field(
        default=32.0, ge=0, le=100, allow_inf_nan=False
    )
    bearish_rsi_maximum: float = Field(
        default=50.0, ge=0, le=100, allow_inf_nan=False
    )

    class Config:
        extra = "forbid"


class SignalRequest(BaseModel):

    symbol: str = Field(min_length=3, max_length=20)
    timeframe: str = Field(min_length=2, max_length=3)

    # min_items/max_items works on Pydantic 1 and 2.
    candles: List[SignalCandleInput] = Field(
        min_items=2, max_items=MAX_API_CANDLES
    )

    last_candle_is_closed: bool = False

    config: SignalConfigInput = Field(default_factory=SignalConfigInput)

    class Config:
        extra = "forbid"


def _normalise_symbol(symbol: str) -> str:

    value = symbol.strip().upper()

    if not SYMBOL_PATTERN.fullmatch(value):
        raise ValueError("Invalid instrument symbol.")

    return value


def _normalise_timeframe(timeframe: str) -> str:

    value = timeframe.strip().upper()

    if value not in SUPPORTED_TIMEFRAMES:
        supported = ", ".join(sorted(SUPPORTED_TIMEFRAMES))
        raise ValueError(f"Unsupported timeframe. Use one of: {supported}.")

    return value


def _convert_candles(
    symbol: str,
    timeframe: str,
    rows: List[SignalCandleInput],
) -> list[Candle]:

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


def _build_config(config: SignalConfigInput) -> SignalConfig:

    # Catch settings that contradict each other.
    if config.minimum_stop_atr > config.maximum_stop_atr:
        raise ValueError(
            "minimum_stop_atr cannot be greater than maximum_stop_atr."
        )

    for side in ("bullish", "bearish"):
        low = getattr(config, f"{side}_rsi_minimum")
        high = getattr(config, f"{side}_rsi_maximum")

        if low >= high:
            raise ValueError(
                f"{side}_rsi_minimum must be below {side}_rsi_maximum."
            )

    # Field names match SignalConfig one for one.
    values = (
        config.model_dump()
        if hasattr(config, "model_dump")
        else config.dict()
    )

    return SignalConfig(**values)


def _prepare(request: SignalRequest) -> tuple[list[Candle], SignalConfig]:

    candles = _convert_candles(
        _normalise_symbol(request.symbol),
        _normalise_timeframe(request.timeframe),
        request.candles,
    )

    return candles, _build_config(request.config)


@contextmanager
def _api_errors(request_id: str) -> Iterator[None]:

    try:
        yield

    except ValueError as exc:
        logger.info("Request %s rejected: %s", request_id, exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Request %s failed.", request_id)
        raise HTTPException(
            status_code=500,
            detail=f"Signal generation failed. Reference: {request_id}",
        ) from exc


def _data_summary(candles: list[Candle], config: SignalConfig) -> dict:

    return {
        "symbol": candles[0].symbol,
        "timeframe": candles[0].timeframe,
        "candle_count": len(candles),
        "first_timestamp": candles[0].timestamp,
        "last_timestamp": candles[-1].timestamp,
        "enough_history": len(candles) >= config.minimum_history,
    }


@router.get("/capabilities")
def signal_capabilities():

    return {
        "api": API_NAME,
        "version": API_VERSION,
        "engine": ENGINE_NAME,
        "engine_version": ENGINE_VERSION,
        "available": True,
        "supported_actions": ["BUY", "SELL", "WAIT"],
        "supported_timeframes": sorted(SUPPORTED_TIMEFRAMES),
        "input_data": "HISTORICAL_OHLCV_CANDLES",
        "minimum_default_history": DEFAULT_MINIMUM_HISTORY,
        "maximum_candles": MAX_API_CANDLES,
        "requires_closed_latest_candle": True,
        "calculates_entry_candidate": True,
        "calculates_stop_loss": True,
        "calculates_take_profit": True,
        "live_market_feed": False,
        "broker_connection": False,
        "live_execution": False,
    }


@router.post("/validate")
def validate_signal_request(request: SignalRequest):
    """Check candles and settings without generating a signal."""

    request_id = uuid.uuid4().hex[:12]

    with _api_errors(request_id):
        candles, config = _prepare(request)

        return {
            "request_id": request_id,
            "valid": True,
            "data": _data_summary(candles, config),
        }


@router.post("/generate")
def generate_signal(request: SignalRequest):

    request_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()

    with _api_errors(request_id):
        candles, config = _prepare(request)

        result = generate_trade_signal(
            candles=candles,
            config=config,
            last_candle_is_closed=request.last_candle_is_closed,
        )

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

        logger.info(
            "Request %s: %s candles processed in %s ms.",
            request_id, len(candles), elapsed_ms,
        )

        return {
            "api": API_NAME,
            "api_version": API_VERSION,
            "request_id": request_id,
            "processing_ms": elapsed_ms,
            "data": _data_summary(candles, config),
            "result": result,
        }
