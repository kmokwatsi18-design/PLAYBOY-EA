
"""
PLAYBOY EA - Historical Storage API
Version: 1.0.0

REST endpoints for importing and retrieving historical OHLCV data.
Historical research and offline simulation only.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from backend.core.historical_store import HistoricalMarketStore
from backend.core.market_data import Candle, SUPPORTED_TIMEFRAMES

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/storage",
    tags=["Historical Data Storage"],
)

MAX_API_IMPORT_CANDLES = 50_000
_store: Optional[HistoricalMarketStore] = None


# =========================================================
# REQUEST MODELS
# =========================================================

class HistoricalCandleInput(BaseModel):
    timestamp: str = Field(min_length=1, max_length=64)
    open: float = Field(gt=0, allow_inf_nan=False)
    high: float = Field(gt=0, allow_inf_nan=False)
    low: float = Field(gt=0, allow_inf_nan=False)
    close: float = Field(gt=0, allow_inf_nan=False)
    volume: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )

    class Config:
        extra = "forbid"


class HistoricalImportRequest(BaseModel):
    symbol: str = Field(min_length=3, max_length=20)
    timeframe: str = Field(min_length=2, max_length=3)
    source: str = Field(
        default="CLIENT_IMPORT",
        min_length=1,
        max_length=80,
    )
    candles: List[HistoricalCandleInput]

    class Config:
        extra = "forbid"


# =========================================================
# STORAGE ACCESS
# =========================================================

def get_store() -> HistoricalMarketStore:
    """Create the persistent store on first use."""
    global _store

    if _store is None:
        try:
            _store = HistoricalMarketStore()

        except (
            OSError,
            ValueError,
            RuntimeError,
            sqlite3.Error,
        ) as exc:
            logger.exception(
                "Could not initialise historical storage"
            )

            raise HTTPException(
                status_code=503,
                detail="Historical storage is unavailable.",
            ) from exc

    return _store


def _normalise_identity(
    symbol: str,
    timeframe: str,
) -> tuple[str, str]:

    if not isinstance(symbol, str):
        raise ValueError("Symbol must be text.")

    if not isinstance(timeframe, str):
        raise ValueError("Timeframe must be text.")

    normalised_symbol = symbol.strip().upper()
    normalised_timeframe = timeframe.strip().upper()

    if not normalised_symbol or len(normalised_symbol) > 20:
        raise ValueError("Invalid instrument symbol.")

    if normalised_timeframe not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"Unsupported timeframe: {normalised_timeframe}."
        )

    return normalised_symbol, normalised_timeframe


def _to_candles(
    symbol: str,
    timeframe: str,
    rows: List[HistoricalCandleInput],
) -> List[Candle]:

    if not rows:
        raise ValueError("At least one candle is required.")

    if len(rows) > MAX_API_IMPORT_CANDLES:
        raise ValueError(
            "Import exceeds the API limit of "
            f"{MAX_API_IMPORT_CANDLES} candles."
        )

    return [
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


def _handle_storage_error(exc: Exception) -> None:

    if isinstance(exc, ValueError):
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    if isinstance(exc, sqlite3.Error):
        logger.exception(
            "Historical storage database operation failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Historical storage operation failed.",
        ) from exc

    logger.exception(
        "Unexpected historical storage error"
    )

    raise HTTPException(
        status_code=500,
        detail="Historical storage operation failed.",
    ) from exc


# =========================================================
# STORAGE ENDPOINTS
# =========================================================

@router.get("/health")
def storage_health():
    """Report whether the local historical database can be opened."""

    store = get_store()

    try:
        datasets = store.list_datasets()

        return {
            "status": "AVAILABLE",
            "storage": "SQLITE",
            "dataset_count": len(datasets),
            "scope": "HISTORICAL_DATA_ONLY",
            "live_execution": False,
        }

    except (ValueError, sqlite3.Error) as exc:
        _handle_storage_error(exc)


@router.post("/candles")
def import_historical_candles(
    request: HistoricalImportRequest,
):
    """
    Persist a chronological OHLCV candle batch.

    The batch must contain one symbol/timeframe series
    and timezone-aware ISO-8601 timestamps.
    """

    try:
        symbol, timeframe = _normalise_identity(
            request.symbol,
            request.timeframe,
        )

        candles = _to_candles(
            symbol=symbol,
            timeframe=timeframe,
            rows=request.candles,
        )

        return get_store().save_candles(
            candles=candles,
            source=request.source,
        )

    except HTTPException:
        raise

    except (ValueError, sqlite3.Error, OSError) as exc:
        _handle_storage_error(exc)


@router.get("/datasets")
def list_historical_datasets():
    """List all stored symbol/timeframe datasets."""

    try:
        datasets = get_store().list_datasets()

        return {
            "count": len(datasets),
            "datasets": datasets,
        }

    except HTTPException:
        raise

    except (ValueError, sqlite3.Error, OSError) as exc:
        _handle_storage_error(exc)


@router.get("/datasets/{symbol}/{timeframe}")
def get_historical_dataset_summary(
    symbol: str,
    timeframe: str,
):
    """Return stored candle count and time/price coverage."""

    try:
        symbol, timeframe = _normalise_identity(
            symbol,
            timeframe,
        )

        summary = get_store().get_dataset_summary(
            symbol=symbol,
            timeframe=timeframe,
        )

        if summary is None:
            raise HTTPException(
                status_code=404,
                detail="Historical dataset was not found.",
            )

        return summary

    except HTTPException:
        raise

    except (ValueError, sqlite3.Error, OSError) as exc:
        _handle_storage_error(exc)


@router.get("/candles/{symbol}/{timeframe}")
def fetch_historical_candles(
    symbol: str,
    timeframe: str,
    start_timestamp: Optional[str] = Query(
        default=None,
        max_length=64,
    ),
    end_timestamp: Optional[str] = Query(
        default=None,
        max_length=64,
    ),
    limit: Optional[int] = Query(
        default=None,
        ge=1,
        le=250_000,
    ),
):
    """
    Retrieve historical candles in oldest-to-newest order.
    Timestamp boundaries are inclusive.
    """

    try:
        symbol, timeframe = _normalise_identity(
            symbol,
            timeframe,
        )

        candles = get_store().fetch_candles(
            symbol=symbol,
            timeframe=timeframe,
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
            limit=limit,
        )

        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "count": len(candles),
            "candles": [
                {
                    "timestamp": candle.timestamp,
                    "open": candle.open,
                    "high": candle.high,
                    "low": candle.low,
                    "close": candle.close,
                    "volume": candle.volume,
                }
                for candle in candles
            ],
        }

    except HTTPException:
        raise

    except (ValueError, sqlite3.Error, OSError) as exc:
        _handle_storage_error(exc)


__all__ = [
    "router",
    "get_store",
]
