
"""
PLAYBOY EA - Historical Data Processing Engine
Version: 1.0.0

Loads stored historical candles, assesses data quality, verifies
chronological integrity, and optionally aggregates candles into
a higher timeframe.

Historical research and offline simulation only.
No live execution or broker connectivity.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from backend.core.data_quality import analyse_data_quality
from backend.core.historical_store import HistoricalMarketStore
from backend.core.market_data import (
    Candle,
    SUPPORTED_TIMEFRAMES,
    validate_candles,
)
from backend.core.timeframe_resampling import resample_candles


ENGINE_NAME = "PLAYBOY EA Historical Data Processing Engine"
ENGINE_VERSION = "1.0.0"

MAX_PROCESSING_CANDLES = 250_000
MAX_EVENT_LIMIT = 1_000

_SYMBOL_PATTERN = re.compile(
    r"^[A-Z0-9][A-Z0-9._-]{2,19}$"
)


# =========================================================
# VALIDATION
# =========================================================

def _normalise_symbol(symbol: str) -> str:

    if not isinstance(symbol, str):
        raise ValueError("Symbol must be text.")

    value = symbol.strip().upper()

    if not _SYMBOL_PATTERN.fullmatch(value):
        raise ValueError("Invalid instrument symbol.")

    return value


def _normalise_timeframe(
    timeframe: str,
    name: str,
) -> str:

    if not isinstance(timeframe, str):
        raise ValueError(f"{name} must be text.")

    value = timeframe.strip().upper()

    if value not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"Unsupported {name}: {value}."
        )

    return value


def _validate_positive_number(
    value: float,
    name: str,
) -> float:

    if isinstance(value, bool):
        raise ValueError(
            f"{name} must be a finite positive number."
        )

    try:
        number = float(value)

    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be a finite positive number."
        ) from None

    if not (number > 0 and number < float("inf")):
        raise ValueError(
            f"{name} must be a finite positive number."
        )

    return number


def _validate_integer(
    value: int,
    name: str,
    minimum: int,
    maximum: int,
) -> int:

    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{name} must be an integer."
        )

    if not minimum <= value <= maximum:
        raise ValueError(
            f"{name} must be between {minimum} and {maximum}."
        )

    return value


# =========================================================
# SERIALISATION
# =========================================================

def _candle_to_dict(
    candle: Candle,
) -> Dict[str, Any]:

    return {
        "symbol": candle.symbol,
        "timeframe": candle.timeframe,
        "timestamp": candle.timestamp,
        "open": float(candle.open),
        "high": float(candle.high),
        "low": float(candle.low),
        "close": float(candle.close),
        "volume": float(candle.volume),
    }


# =========================================================
# MAIN PROCESSING ENGINE
# =========================================================

def process_historical_dataset(
    symbol: str,
    timeframe: str,
    *,
    target_timeframe: Optional[str] = None,
    require_full_boundary_coverage: bool = False,
    gap_threshold_percent: float = 0.50,
    range_baseline_window: int = 50,
    range_anomaly_multiple: float = 5.0,
    event_limit: int = 250,
    store: Optional[HistoricalMarketStore] = None,
) -> Dict[str, Any]:
    """
    Process one stored historical dataset.

    The original SQLite records are never reordered,
    interpolated, deleted, or overwritten.

    When target_timeframe is supplied, the engine creates
    a separate in-memory higher-timeframe aggregation report.

    Aggregated candles are returned but are not persisted.

    READY_WITH_WARNINGS datasets remain available for
    historical research, with their warnings included.

    NEEDS_REVIEW datasets are not resampled.
    """

    # -----------------------------------------------------
    # 1. Validate the requested dataset
    # -----------------------------------------------------

    symbol = _normalise_symbol(symbol)

    timeframe = _normalise_timeframe(
        timeframe,
        "timeframe",
    )

    target = None

    if target_timeframe is not None:

        target = _normalise_timeframe(
            target_timeframe,
            "target_timeframe",
        )

    if not isinstance(
        require_full_boundary_coverage,
        bool,
    ):
        raise ValueError(
            "require_full_boundary_coverage "
            "must be a boolean."
        )

    gap_threshold_percent = _validate_positive_number(
        gap_threshold_percent,
        "gap_threshold_percent",
    )

    range_anomaly_multiple = _validate_positive_number(
        range_anomaly_multiple,
        "range_anomaly_multiple",
    )

    range_baseline_window = _validate_integer(
        range_baseline_window,
        "range_baseline_window",
        1,
        10_000,
    )

    event_limit = _validate_integer(
        event_limit,
        "event_limit",
        1,
        MAX_EVENT_LIMIT,
    )

    # -----------------------------------------------------
    # 2. Connect to persistent historical storage
    # -----------------------------------------------------

    repository = (
        store
        if store is not None
        else HistoricalMarketStore()
    )

    dataset_summary = repository.get_dataset_summary(
        symbol=symbol,
        timeframe=timeframe,
    )

    if dataset_summary is None:

        return {
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "status": "DATASET_NOT_FOUND",
            "scope": "HISTORICAL_DATA_PROCESSING_ONLY",

            "instrument": {
                "symbol": symbol,
                "timeframe": timeframe,
            },

            "analysis_permitted": False,

            "processing": {
                "source_records": 0,
                "records_processed": 0,
                "chronological_order_verified": False,
                "source_dataset_modified": False,
                "missing_data_interpolated": False,
            },

            "limitations": [
                "No stored candles were found for this dataset.",
            ],
        }

    stored_count = int(
        dataset_summary["candle_count"]
    )

    # Never silently process only part of an oversized dataset.
    if stored_count > MAX_PROCESSING_CANDLES:

        return {
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "status": "DATASET_TOO_LARGE",
            "scope": "HISTORICAL_DATA_PROCESSING_ONLY",

            "instrument": {
                "symbol": symbol,
                "timeframe": timeframe,
                "stored_candles": stored_count,
            },

            "processing": {
                "maximum_supported_candles": (
                    MAX_PROCESSING_CANDLES
                ),
                "records_processed": 0,
                "source_dataset_modified": False,
            },

            "analysis_permitted": False,

            "limitations": [
                "The dataset exceeds the configured processing limit.",
                "No partial dataset was silently analysed.",
            ],
        }

    # -----------------------------------------------------
    # 3. Load complete historical dataset
    # -----------------------------------------------------

    candles = repository.fetch_candles(
        symbol=symbol,
        timeframe=timeframe,
        limit=None,
    )

    if len(candles) != stored_count:
        raise RuntimeError(
            "Stored dataset changed during processing. "
            "Retrieve the dataset again and retry."
        )

    if not candles:

        return {
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "status": "DATASET_NOT_FOUND",
            "analysis_permitted": False,
            "instrument": {
                "symbol": symbol,
                "timeframe": timeframe,
            },
        }

    # -----------------------------------------------------
    # 4. Verify complete chronological integrity
    # -----------------------------------------------------

    validate_candles(candles)

    first = candles[0]
    last = candles[-1]

    # -----------------------------------------------------
    # 5. Run historical data-quality analysis
    # -----------------------------------------------------

    quality_report = analyse_data_quality(
        candles=candles,

        gap_threshold_percent=(
            gap_threshold_percent
        ),

        range_baseline_window=(
            range_baseline_window
        ),

        range_anomaly_multiple=(
            range_anomaly_multiple
        ),

        event_limit=event_limit,
    )

    quality_status = quality_report.get(
        "status",
        "UNKNOWN",
    )

    analysis_permitted = quality_status in {
        "READY",
        "READY_WITH_WARNINGS",
    }

    # -----------------------------------------------------
    # 6. Build processing diagnostics
    # -----------------------------------------------------

    processing_report = {

        "source_records": len(candles),

        "records_processed": len(candles),

        "chronological_order_verified": True,

        "candle_structure_validation": "PASSED",

        "quality_status": quality_status,

        "analysis_permitted": analysis_permitted,

        "source_dataset_modified": False,

        "missing_data_interpolated": False,

        "records_reordered": False,

        "records_deleted": False,
    }

    # -----------------------------------------------------
    # 7. Optional higher-timeframe aggregation
    # -----------------------------------------------------

    resampling_report = None

    if target is not None:

        if not analysis_permitted:

            resampling_report = {

                "status": "BLOCKED_DATASET_NEEDS_REVIEW",

                "source_timeframe": timeframe,

                "target_timeframe": target,

                "candles": [],

                "reason": (
                    "Resolve structural data-quality errors "
                    "before timeframe aggregation."
                ),
            }

        else:

            raw_resampling = resample_candles(
                candles=candles,

                target_timeframe=target,

                require_full_boundary_coverage=(
                    require_full_boundary_coverage
                ),
            )

            aggregated_candles = raw_resampling.pop(
                "candles",
                [],
            )

            # Assess the derived dataset separately.
            aggregated_quality = None

            if aggregated_candles:

                aggregated_quality = analyse_data_quality(
                    candles=aggregated_candles,

                    gap_threshold_percent=(
                        gap_threshold_percent
                    ),

                    range_baseline_window=(
                        range_baseline_window
                    ),

                    range_anomaly_multiple=(
                        range_anomaly_multiple
                    ),

                    event_limit=event_limit,
                )

            raw_resampling["candles"] = [
                _candle_to_dict(candle)
                for candle in aggregated_candles
            ]

            raw_resampling["quality_assessment"] = (
                aggregated_quality
            )

            raw_resampling["persistence"] = (
                "NOT_SAVED_TO_SOURCE_DATABASE"
            )

            resampling_report = raw_resampling

    # -----------------------------------------------------
    # 8. Final processing report
    # -----------------------------------------------------

    if quality_status == "READY":

        final_status = "READY"

    elif quality_status == "READY_WITH_WARNINGS":

        final_status = "READY_WITH_WARNINGS"

    else:

        final_status = "NEEDS_REVIEW"

    return {

        "engine": ENGINE_NAME,

        "version": ENGINE_VERSION,

        "status": final_status,

        "scope": "HISTORICAL_DATA_PROCESSING_ONLY",

        "instrument": {

            "symbol": symbol,

            "timeframe": timeframe,

            "candle_count": len(candles),

            "first_timestamp": first.timestamp,

            "last_timestamp": last.timestamp,

            "first_close": float(first.close),

            "latest_close": float(last.close),
        },

        "stored_dataset_summary": dataset_summary,

        "analysis_permitted": analysis_permitted,

        "processing": processing_report,

        "quality_assessment": quality_report,

        "resampling": resampling_report,

        "configuration": {

            "gap_threshold_percent": (
                gap_threshold_percent
            ),

            "range_baseline_window": (
                range_baseline_window
            ),

            "range_anomaly_multiple": (
                range_anomaly_multiple
            ),

            "event_limit": event_limit,

            "target_timeframe": target,

            "require_full_boundary_coverage": (
                require_full_boundary_coverage
            ),
        },

        "limitations": [

            "Potential missing-bar counts are estimates, not confirmed omissions.",

            "A detected time gap may represent a normal market closure.",

            "The quality engine does not use an exchange-specific holiday calendar.",

            "No missing candles are fabricated or interpolated.",

            "Source candles are not silently reordered or modified.",

            "Resampled candles are returned for inspection and are not persisted.",

            "UTC aggregation boundaries are defined by the resampling engine.",

            "The final source candle may be incomplete if the input includes an open interval.",

            "Historical data quality does not establish predictive accuracy.",

            "This engine does not generate trade instructions or execute transactions.",
        ],
    }


# =========================================================
# MODULE EXPORTS
# =========================================================

__all__ = [
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "MAX_PROCESSING_CANDLES",
    "process_historical_dataset",
]
