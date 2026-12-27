"""
PLAYBOY EA - Market Data Quality Engine
Version: 1.0.0

Purpose:
    Assess the structural integrity and coverage of historical
    market candle datasets before analytical processing.

Features:
    - Individual candle validation.
    - Symbol and timeframe consistency checks.
    - Chronological sequence validation.
    - Duplicate timestamp detection.
    - Potential missing-bar detection.
    - Weekend and market-closure gap classification.
    - Unusual opening-price gap detection.
    - Historical candle-range anomaly detection.
    - Volume availability diagnostics.
    - Dataset coverage statistics.

Engineering:
    - Uses UTC-normalised timestamps.
    - Does not interpolate missing observations.
    - Does not silently reorder invalid datasets.
    - Range anomalies use preceding observations only.
    - Reports limitations rather than inventing missing data.

Important:
    A detected gap is not automatically a data error.
    Trading sessions, weekends and market closures matter.
    Zero volume does not necessarily mean missing volume.
"""

from __future__ import annotations

import math

from collections import Counter
from datetime import datetime, timedelta, timezone
from statistics import mean, median
from typing import Any, Dict, List, Sequence

from backend.core.market_data import Candle


ENGINE_NAME = "PLAYBOY EA Market Data Quality Engine"
ENGINE_VERSION = "1.0.0"


# ---------------------------------------------------------------------
# TIMEFRAME DEFINITIONS
# ---------------------------------------------------------------------

TIMEFRAME_SECONDS = {
    "M1": 60,
    "M5": 5 * 60,
    "M15": 15 * 60,
    "M30": 30 * 60,
    "H1": 60 * 60,
    "H4": 4 * 60 * 60,
    "D1": 24 * 60 * 60,
    "W1": 7 * 24 * 60 * 60,
}


# ---------------------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------------------

def _validate_integer(
    value: int,
    name: str,
    minimum: int = 1,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")

    if value < minimum:
        raise ValueError(
            f"{name} must be at least {minimum}."
        )


def _validate_positive_number(
    value: float,
    name: str,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric.")

    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric.") from None

    if not math.isfinite(number) or number <= 0:
        raise ValueError(
            f"{name} must be finite and positive."
        )

    return number


def _normalise_input(
    candles: Sequence[Candle],
) -> List[Candle]:
    if isinstance(candles, (str, bytes)):
        raise ValueError(
            "Candles must be a sequence of Candle objects."
        )

    if not isinstance(candles, Sequence):
        raise ValueError(
            "Candles must be a sequence."
        )

    data = list(candles)

    if not data:
        raise ValueError(
            "At least one candle is required."
        )

    return data


def _parse_timestamp(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            "Timestamp must be a non-empty ISO-8601 string."
        )

    raw = value.strip()

    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"

    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(
            "Timestamp is not valid ISO-8601."
        ) from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            "Timestamp must contain timezone information."
        )

    return parsed.astimezone(timezone.utc)


def _timestamp_string(value: datetime | None) -> str | None:
    if value is None:
        return None

    return value.isoformat()


# ---------------------------------------------------------------------
# DATASET VALIDATION
# ---------------------------------------------------------------------

def _inspect_candles(
    candles: Sequence[Candle],
) -> Dict[str, Any]:
    """
    Validate candles individually without discarding the
    opportunity to report multiple data-quality problems.

    Invalid records are excluded from downstream calculations.
    """

    valid_records: List[Dict[str, Any]] = []
    validation_errors: List[Dict[str, Any]] = []

    for index, candle in enumerate(candles):

        if not isinstance(candle, Candle):
            validation_errors.append(
                {
                    "index": index,
                    "issue": "INVALID_CANDLE_OBJECT",
                    "description": (
                        "Record is not an instance of Candle."
                    ),
                }
            )
            continue

        try:
            candle.validate()
            timestamp = _parse_timestamp(candle.timestamp)

        except (TypeError, ValueError) as exc:
            validation_errors.append(
                {
                    "index": index,
                    "issue": "INVALID_CANDLE",
                    "description": str(exc),
                }
            )
            continue

        valid_records.append(
            {
                "index": index,
                "candle": candle,
                "timestamp": timestamp,
            }
        )

    if not valid_records:
        return {
            "valid_records": [],
            "validation_errors": validation_errors,
            "series_errors": [],
        }

    reference_symbol = (
        valid_records[0]["candle"].symbol.strip().upper()
    )

    reference_timeframe = (
        valid_records[0]["candle"].timeframe.strip().upper()
    )

    consistent_records: List[Dict[str, Any]] = []
    series_errors: List[Dict[str, Any]] = []

    for record in valid_records:
        candle = record["candle"]

        symbol = candle.symbol.strip().upper()
        timeframe = candle.timeframe.strip().upper()

        if symbol != reference_symbol:
            series_errors.append(
                {
                    "index": record["index"],
                    "issue": "MIXED_INSTRUMENT",
                    "expected": reference_symbol,
                    "observed": symbol,
                }
            )
            continue

        if timeframe != reference_timeframe:
            series_errors.append(
                {
                    "index": record["index"],
                    "issue": "MIXED_TIMEFRAME",
                    "expected": reference_timeframe,
                    "observed": timeframe,
                }
            )
            continue

        consistent_records.append(record)

    return {
        "valid_records": consistent_records,
        "validation_errors": validation_errors,
        "series_errors": series_errors,
        "symbol": reference_symbol,
        "timeframe": reference_timeframe,
    }


# ---------------------------------------------------------------------
# TIMESTAMP AND GAP ANALYSIS
# ---------------------------------------------------------------------

def _crosses_weekend(
    previous: datetime,
    current: datetime,
) -> bool:
    """
    Detect whether a timestamp gap crosses Saturday or Sunday.

    This is a calendar diagnostic, not an exchange-calendar model.
    """

    day_count = (current.date() - previous.date()).days

    if day_count <= 0:
        return False

    if day_count >= 14:
        return True

    current_day = previous.date() + timedelta(days=1)

    while current_day < current.date():
        if current_day.weekday() >= 5:
            return True

        current_day += timedelta(days=1)

    return (
        previous.weekday() >= 5
        or current.weekday() >= 5
    )


def _missing_months(
    previous: datetime,
    current: datetime,
) -> int:
    month_difference = (
        (current.year - previous.year) * 12
        + current.month
        - previous.month
    )

    return max(0, month_difference - 1)


def _detect_timestamp_gaps(
    records: Sequence[Dict[str, Any]],
    timeframe: str,
) -> Dict[str, Any]:

    gaps: List[Dict[str, Any]] = []

    duplicate_count = 0
    out_of_order_count = 0

    interval_seconds = TIMEFRAME_SECONDS.get(timeframe)

    for position in range(1, len(records)):

        previous = records[position - 1]
        current = records[position]

        previous_time = previous["timestamp"]
        current_time = current["timestamp"]

        if current_time == previous_time:
            duplicate_count += 1

            gaps.append(
                {
                    "issue": "DUPLICATE_TIMESTAMP",
                    "previous_index": previous["index"],
                    "current_index": current["index"],
                    "timestamp": _timestamp_string(current_time),
                }
            )

            continue

        if current_time < previous_time:
            out_of_order_count += 1

            gaps.append(
                {
                    "issue": "OUT_OF_ORDER_TIMESTAMP",
                    "previous_index": previous["index"],
                    "current_index": current["index"],
                    "previous_timestamp": _timestamp_string(
                        previous_time
                    ),
                    "current_timestamp": _timestamp_string(
                        current_time
                    ),
                }
            )

            continue

        elapsed = (
            current_time - previous_time
        ).total_seconds()

        expected_intervals = None

        if timeframe == "MN":
            missing = _missing_months(
                previous_time,
                current_time,
            )

            if missing > 0:
                issue = "POSSIBLE_MONTHLY_DATA_GAP"

                gaps.append(
                    {
                        "issue": issue,
                        "previous_index": previous["index"],
                        "current_index": current["index"],
                        "previous_timestamp": _timestamp_string(
                            previous_time
                        ),
                        "current_timestamp": _timestamp_string(
                            current_time
                        ),
                        "potential_missing_bars": missing,
                    }
                )

        elif interval_seconds is not None:
            expected_intervals = (
                elapsed / interval_seconds
            )

            if expected_intervals > 1.5:

                weekend = _crosses_weekend(
                    previous_time,
                    current_time,
                )

                missing = (
                    max(
                        1,
                        round(expected_intervals) - 1,
                    )
                    if not weekend
                    else None
                )

                issue = (
                    "POSSIBLE_MARKET_CLOSURE_OR_DATA_GAP"
                    if weekend
                    else "POSSIBLE_MISSING_BARS"
                )

                gaps.append(
                    {
                        "issue": issue,
                        "previous_index": previous["index"],
                        "current_index": current["index"],
                        "previous_timestamp": _timestamp_string(
                            previous_time
                        ),
                        "current_timestamp": _timestamp_string(
                            current_time
                        ),
                        "elapsed_seconds": round(elapsed, 3),
                        "expected_intervals": round(
                            expected_intervals,
                            3,
                        ),
                        "potential_missing_bars": missing,
                    }
                )

    issue_counts = Counter(
        item["issue"] for item in gaps
    )

    estimated_missing = sum(
        item.get("potential_missing_bars") or 0
        for item in gaps
    )

    return {
        "events": gaps,
        "total_gap_events": len(gaps),
        "duplicate_timestamps": duplicate_count,
        "out_of_order_timestamps": out_of_order_count,
        "potential_missing_bars": estimated_missing,
        "issue_counts": dict(sorted(issue_counts.items())),
    }


# ---------------------------------------------------------------------
# PRICE CONTINUITY
# ---------------------------------------------------------------------

def _analyse_price_continuity(
    records: Sequence[Dict[str, Any]],
    gap_threshold_percent: float,
) -> Dict[str, Any]:

    events: List[Dict[str, Any]] = []

    for position in range(1, len(records)):

        previous = records[position - 1]
        current = records[position]

        previous_close = float(
            previous["candle"].close
        )

        current_open = float(
            current["candle"].open
        )

        change_percent = (
            (current_open - previous_close)
            / previous_close
        ) * 100.0

        if abs(change_percent) >= gap_threshold_percent:

            events.append(
                {
                    "issue": "LARGE_OPENING_PRICE_GAP",
                    "previous_index": previous["index"],
                    "current_index": current["index"],
                    "previous_close": previous_close,
                    "current_open": current_open,
                    "change_percent": round(
                        change_percent,
                        6,
                    ),
                    "direction": (
                        "UPWARD"
                        if change_percent > 0
                        else "DOWNWARD"
                    ),
                    "timestamp": _timestamp_string(
                        current["timestamp"]
                    ),
                }
            )

    return {
        "events": events,
        "total_events": len(events),
        "threshold_percent": gap_threshold_percent,
    }


# ---------------------------------------------------------------------
# RANGE ANOMALY ANALYSIS
# ---------------------------------------------------------------------

def _analyse_range_anomalies(
    records: Sequence[Dict[str, Any]],
    baseline_window: int,
    anomaly_multiple: float,
) -> Dict[str, Any]:
    """
    Compare each candle's range with the median range of
    preceding valid candles only.

    The current candle is excluded from its own baseline.
    """

    ranges: List[float] = []

    events: List[Dict[str, Any]] = []

    for position, record in enumerate(records):

        candle = record["candle"]

        candle_range = (
            float(candle.high) - float(candle.low)
        )

        if position >= baseline_window:

            baseline = ranges[
                position - baseline_window:position
            ]

            baseline_median = median(baseline)

            if baseline_median > 0:
                multiple = (
                    candle_range / baseline_median
                )

                if multiple >= anomaly_multiple:
                    events.append(
                        {
                            "issue": "UNUSUALLY_LARGE_CANDLE_RANGE",
                            "index": record["index"],
                            "timestamp": _timestamp_string(
                                record["timestamp"]
                            ),
                            "current_range": round(
                                candle_range,
                                10,
                            ),
                            "baseline_median": round(
                                baseline_median,
                                10,
                            ),
                            "baseline_window": baseline_window,
                            "range_multiple": round(
                                multiple,
                                4,
                            ),
                        }
                    )

        ranges.append(candle_range)

    return {
        "events": events,
        "total_events": len(events),
        "baseline_window": baseline_window,
        "anomaly_multiple": anomaly_multiple,
        "valid_range_observations": len(ranges),
    }


# ---------------------------------------------------------------------
# VOLUME DIAGNOSTICS
# ---------------------------------------------------------------------

def _analyse_volume(
    records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:

    volumes = [
        float(record["candle"].volume)
        for record in records
    ]

    zero_volume_count = sum(
        value == 0
        for value in volumes
    )

    positive_volume_count = sum(
        value > 0
        for value in volumes
    )

    negative_volume_count = sum(
        value < 0
        for value in volumes
    )

    total = len(volumes)

    available_ratio = (
        positive_volume_count / total
        if total
        else 0.0
    )

    return {
        "observations": total,
        "positive_volume_observations": positive_volume_count,
        "zero_volume_observations": zero_volume_count,
        "negative_volume_observations": negative_volume_count,
        "positive_volume_coverage_percent": round(
            available_ratio * 100,
            2,
        ),
        "mean_positive_volume": (
            round(
                mean(
                    value
                    for value in volumes
                    if value > 0
                ),
                6,
            )
            if positive_volume_count
            else None
        ),
        "status": (
            "VOLUME_AVAILABLE"
            if positive_volume_count == total
            else (
                "PARTIAL_VOLUME_INFORMATION"
                if positive_volume_count > 0
                else "NO_POSITIVE_VOLUME_OBSERVED"
            )
        ),
        "interpretation": (
            "Zero volume can represent an actual zero or "
            "unreported volume. The dataset alone cannot "
            "always distinguish these cases."
        ),
    }


# ---------------------------------------------------------------------
# GENERAL DATASET STATISTICS
# ---------------------------------------------------------------------

def _calculate_dataset_statistics(
    records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:

    if not records:
        return {
            "observations": 0,
            "statistics_available": False,
        }

    ranges = [
        float(record["candle"].high)
        - float(record["candle"].low)
        for record in records
    ]

    closes = [
        float(record["candle"].close)
        for record in records
    ]

    return {
        "observations": len(records),
        "statistics_available": True,
        "first_timestamp": _timestamp_string(
            records[0]["timestamp"]
        ),
        "last_timestamp": _timestamp_string(
            records[-1]["timestamp"]
        ),
        "first_close": closes[0],
        "latest_close": closes[-1],
        "minimum_close": min(closes),
        "maximum_close": max(closes),
        "average_candle_range": round(
            mean(ranges),
            10,
        ),
        "median_candle_range": round(
            median(ranges),
            10,
        ),
        "maximum_candle_range": round(
            max(ranges),
            10,
        ),
    }


# ---------------------------------------------------------------------
# MAIN ENGINE
# ---------------------------------------------------------------------

def analyse_data_quality(
    candles: Sequence[Candle],
    gap_threshold_percent: float = 0.50,
    range_baseline_window: int = 50,
    range_anomaly_multiple: float = 5.0,
    event_limit: int = 250,
) -> Dict[str, Any]:
    """
    Run a historical candle data-quality assessment.

    Parameters:
        candles:
            A sequence of Candle objects for one instrument
            and timeframe.

        gap_threshold_percent:
            Minimum absolute difference between the previous
            close and current open to report a price gap.

        range_baseline_window:
            Number of preceding candles used for range analysis.

        range_anomaly_multiple:
            A candle is flagged when its range is at least this
            multiple of its preceding-window median range.

        event_limit:
            Maximum number of diagnostic events returned per
            event category. Total counts are calculated first.
    """

    gap_threshold_percent = _validate_positive_number(
        gap_threshold_percent,
        "gap_threshold_percent",
    )

    range_anomaly_multiple = _validate_positive_number(
        range_anomaly_multiple,
        "range_anomaly_multiple",
    )

    _validate_integer(
        range_baseline_window,
        "range_baseline_window",
    )

    _validate_integer(
        event_limit,
        "event_limit",
    )

    data = _normalise_input(candles)

    inspection = _inspect_candles(data)

    records = inspection["valid_records"]

    if not records:
        return {
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "status": "INVALID_DATA",
            "instrument": None,
            "timeframe": None,
            "summary": {
                "input_records": len(data),
                "valid_records": 0,
                "invalid_records": len(
                    inspection["validation_errors"]
                ),
            },
            "validation_errors": (
                inspection["validation_errors"][:event_limit]
            ),
            "limitations": [
                "No valid candle records were available.",
                "Analytical engines should not process this dataset.",
            ],
        }

    symbol = inspection["symbol"]
    timeframe = inspection["timeframe"]

    timestamp_report = _detect_timestamp_gaps(
        records=records,
        timeframe=timeframe,
    )

    continuity_report = _analyse_price_continuity(
        records=records,
        gap_threshold_percent=gap_threshold_percent,
    )

    range_report = _analyse_range_anomalies(
        records=records,
        baseline_window=range_baseline_window,
        anomaly_multiple=range_anomaly_multiple,
    )

    volume_report = _analyse_volume(records)

    statistics = _calculate_dataset_statistics(
        records
    )

    invalid_count = len(
        inspection["validation_errors"]
    )

    series_error_count = len(
        inspection["series_errors"]
    )

    sequence_error_count = (
        timestamp_report["duplicate_timestamps"]
        + timestamp_report["out_of_order_timestamps"]
    )

    has_structural_errors = (
        invalid_count > 0
        or series_error_count > 0
        or sequence_error_count > 0
    )

    has_warnings = (
        timestamp_report["total_gap_events"] > 0
        or continuity_report["total_events"] > 0
        or range_report["total_events"] > 0
        or volume_report["status"] != "VOLUME_AVAILABLE"
    )

    if has_structural_errors:
        status = "NEEDS_REVIEW"
    elif has_warnings:
        status = "READY_WITH_WARNINGS"
    else:
        status = "READY"

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "status": status,

        "instrument": symbol,
        "timeframe": timeframe,

        "summary": {
            "input_records": len(data),
            "valid_records": len(records),
            "invalid_records": invalid_count,
            "series_consistency_errors": series_error_count,
            "timestamp_sequence_errors": sequence_error_count,
            "timestamp_gap_events": (
                timestamp_report["total_gap_events"]
            ),
            "potential_missing_bars": (
                timestamp_report["potential_missing_bars"]
            ),
            "opening_price_gap_events": (
                continuity_report["total_events"]
            ),
            "range_anomaly_events": (
                range_report["total_events"]
            ),
        },

        "dataset_statistics": statistics,

        "timestamp_quality": {
            "duplicate_timestamps": (
                timestamp_report["duplicate_timestamps"]
            ),
            "out_of_order_timestamps": (
                timestamp_report["out_of_order_timestamps"]
            ),
            "gap_event_count": (
                timestamp_report["total_gap_events"]
            ),
            "gap_issue_counts": (
                timestamp_report["issue_counts"]
            ),
            "events": timestamp_report["events"][:event_limit],
        },

        "price_continuity": {
            "threshold_percent": gap_threshold_percent,
            "total_events": (
                continuity_report["total_events"]
            ),
            "events": continuity_report["events"][:event_limit],
        },

        "range_quality": {
            "baseline_window": range_baseline_window,
            "anomaly_multiple": range_anomaly_multiple,
            "total_events": range_report["total_events"],
            "events": range_report["events"][:event_limit],
        },

        "volume_quality": volume_report,

        "validation": {
            "invalid_records": invalid_count,
            "series_consistency_errors": series_error_count,
            "validation_errors": (
                inspection["validation_errors"][:event_limit]
            ),
            "series_errors": (
                inspection["series_errors"][:event_limit]
            ),
        },

        "configuration": {
            "gap_threshold_percent": gap_threshold_percent,
            "range_baseline_window": range_baseline_window,
            "range_anomaly_multiple": range_anomaly_multiple,
            "event_limit": event_limit,
        },

        "limitations": [
            "A timestamp gap can represent a market closure or missing data.",
            "Potential missing-bar counts are estimates, not confirmed omissions.",
            "Weekend detection is a calendar heuristic, not an exchange calendar.",
            "Opening-price gaps can be legitimate market behaviour.",
            "Unusual candle ranges do not automatically mean bad data.",
            "Zero volume does not establish whether volume was unreported.",
            "Invalid records are excluded from downstream calculations.",
            "No missing observations are fabricated or interpolated.",
            "This engine does not generate trade instructions.",
            "Historical data quality does not establish predictive accuracy.",
        ],
    }


# American spelling compatibility
def analyze_data_quality(
    candles: Sequence[Candle],
    **kwargs: Any,
) -> Dict[str, Any]:
    return analyse_data_quality(
        candles,
        **kwargs,
    )