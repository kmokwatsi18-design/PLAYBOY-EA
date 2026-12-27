"""
PLAYBOY EA - Multi-Timeframe Data Aggregation Engine
Version: 1.1.0

Purpose:
    Convert validated lower-timeframe historical candles into
    higher-timeframe OHLCV candles.

Supported timeframes:
    M1, M5, M15, M30, H1, H4, D1, W1, MN

Features:
    - UTC-aligned timeframe aggregation.
    - Monday-aligned weekly buckets.
    - Correct OHLC aggregation.
    - Volume summation.
    - Daily, weekly and monthly calendar boundaries.
    - Partial-bucket diagnostics.
    - Calendar-slot coverage estimates.
    - Optional boundary-completeness filtering.
    - No interpolation or fabricated candles.
    - Chronological output validation.
    - Explicit rejection of weekly candles that cross month boundaries
      during monthly aggregation.

Important:
    Timestamps are treated as candle opening times.
    UTC boundaries are used for aggregation.
    Weekly buckets begin Monday at 00:00 UTC.
    Calendar-slot coverage is not equivalent to market-session
    coverage, because weekends and closures affect observations.

This engine performs historical data transformation only.
It does not generate trade instructions or execute trades.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Sequence, Tuple

from backend.core.market_data import (
    Candle,
    SUPPORTED_TIMEFRAMES,
    validate_candles,
)


ENGINE_NAME = "PLAYBOY EA Multi-Timeframe Data Aggregation Engine"
ENGINE_VERSION = "1.1.0"


# ---------------------------------------------------------------------
# TIMEFRAME ORDER AND DURATION
# ---------------------------------------------------------------------

TIMEFRAME_ORDER = {
    "M1": 0,
    "M5": 1,
    "M15": 2,
    "M30": 3,
    "H1": 4,
    "H4": 5,
    "D1": 6,
    "W1": 7,
    "MN": 8,
}


TIMEFRAME_SECONDS = {
    "M1": 60,
    "M5": 300,
    "M15": 900,
    "M30": 1800,
    "H1": 3600,
    "H4": 14400,
    "D1": 86400,
    "W1": 604800,
}


# ---------------------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------------------

def _validate_boolean(
    value: bool,
    name: str,
) -> None:
    if not isinstance(value, bool):
        raise ValueError(
            f"{name} must be a boolean."
        )


def _normalise_timeframe(
    timeframe: str,
    name: str,
) -> str:

    if not isinstance(timeframe, str):
        raise ValueError(
            f"{name} must be text."
        )

    result = timeframe.strip().upper()

    if result not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"Unsupported {name}: {result}."
        )

    return result


def _normalise_candles(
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
            "At least one source candle is required."
        )

    validate_candles(data)

    return data


def _parse_timestamp(
    value: str,
) -> datetime:

    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            "Candle timestamp must be a non-empty ISO-8601 string."
        )

    raw = value.strip()

    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"

    try:
        parsed = datetime.fromisoformat(raw)

    except ValueError as exc:
        raise ValueError(
            "Invalid ISO-8601 candle timestamp."
        ) from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            "Candle timestamp must include timezone information."
        )

    return parsed.astimezone(timezone.utc)


# ---------------------------------------------------------------------
# TARGET BUCKET BOUNDARIES
# ---------------------------------------------------------------------

def _get_bucket_bounds(
    timestamp: datetime,
    target_timeframe: str,
) -> Tuple[datetime, datetime]:
    """
    Return the UTC opening and closing boundaries
    of the target timeframe containing timestamp.

    M1-M30, H1-H4:
        Fixed-duration UTC buckets.

    D1:
        UTC calendar day.

    W1:
        Monday 00:00 UTC through the following Monday.

    MN:
        UTC calendar month.
    """

    if not isinstance(timestamp, datetime):
        raise ValueError(
            "Bucket timestamp must be a datetime object."
        )

    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError(
            "Bucket timestamp must be timezone-aware."
        )

    timestamp = timestamp.astimezone(timezone.utc)

    # IMPORTANT:
    # Weekly buckets must use calendar-week alignment.
    # Unix epoch-based seven-day flooring is incorrect because
    # 1970-01-01 was a Thursday.
    if target_timeframe == "W1":

        start = (
            timestamp.replace(
                hour=0,
                minute=0,
                second=0,
                microsecond=0,
            )
            - timedelta(days=timestamp.weekday())
        )

        end = start + timedelta(days=7)

        return start, end

    # Fixed-duration timeframes.
    if target_timeframe in TIMEFRAME_SECONDS:

        seconds = TIMEFRAME_SECONDS[target_timeframe]

        epoch = int(timestamp.timestamp())

        bucket_epoch = (
            epoch // seconds
        ) * seconds

        start = datetime.fromtimestamp(
            bucket_epoch,
            tz=timezone.utc,
        )

        end = start + timedelta(seconds=seconds)

        return start, end

    # Calendar-month boundaries.
    if target_timeframe == "MN":

        start = datetime(
            timestamp.year,
            timestamp.month,
            1,
            tzinfo=timezone.utc,
        )

        if timestamp.month == 12:

            end = datetime(
                timestamp.year + 1,
                1,
                1,
                tzinfo=timezone.utc,
            )

        else:

            end = datetime(
                timestamp.year,
                timestamp.month + 1,
                1,
                tzinfo=timezone.utc,
            )

        return start, end

    raise ValueError(
        f"Cannot calculate bucket for {target_timeframe}."
    )


# ---------------------------------------------------------------------
# EXPECTED CALENDAR SLOTS
# ---------------------------------------------------------------------

def _expected_calendar_slots(
    bucket_start: datetime,
    bucket_end: datetime,
    source_timeframe: str,
) -> int | None:
    """
    Calculate expected calendar slots for the source timeframe.

    This is a calendar-based estimate, not an exchange-calendar
    estimate. Weekends, holidays and market closures can lower
    observed coverage without implying bad data.
    """

    source_seconds = TIMEFRAME_SECONDS.get(
        source_timeframe
    )

    if source_seconds is None:
        return None

    bucket_seconds = (
        bucket_end - bucket_start
    ).total_seconds()

    if bucket_seconds <= 0:
        return None

    expected = bucket_seconds / source_seconds

    rounded = round(expected)

    if not abs(expected - rounded) < 1e-9:
        return None

    return max(1, int(rounded))


# ---------------------------------------------------------------------
# SOURCE CANDLE BUCKETING
# ---------------------------------------------------------------------

def _group_source_candles(
    candles: Sequence[Candle],
    target_timeframe: str,
    source_timeframe: str,
) -> Dict[datetime, List[Dict[str, Any]]]:

    groups: Dict[
        datetime,
        List[Dict[str, Any]]
    ] = defaultdict(list)

    source_seconds = TIMEFRAME_SECONDS.get(
        source_timeframe
    )

    if source_seconds is None:
        raise ValueError(
            "Monthly source candles cannot be resampled "
            "into a higher supported timeframe."
        )

    for index, candle in enumerate(candles):

        timestamp = _parse_timestamp(
            candle.timestamp
        )

        bucket_start, bucket_end = _get_bucket_bounds(
            timestamp,
            target_timeframe,
        )

        source_end = (
            timestamp + timedelta(seconds=source_seconds)
        )

        # Weekly OHLCV candles cannot be accurately divided
        # between two calendar months.
        if (
            target_timeframe == "MN"
            and source_timeframe == "W1"
            and (
                timestamp < bucket_start
                or source_end > bucket_end
            )
        ):
            raise ValueError(
                f"Weekly source candle at index {index} "
                "crosses a calendar-month boundary. "
                "Monthly aggregation from this weekly candle "
                "would produce inaccurate OHLCV data. "
                "Use daily or lower-timeframe source candles."
            )

        # A source candle must be fully contained inside
        # its target bucket.
        if (
            timestamp < bucket_start
            or source_end > bucket_end
        ):
            raise ValueError(
                f"Source candle at index {index} crosses "
                "a target timeframe boundary or is misaligned."
            )

        groups[bucket_start].append(
            {
                "index": index,
                "candle": candle,
                "timestamp": timestamp,
                "bucket_end": bucket_end,
            }
        )

    return dict(sorted(groups.items()))


# ---------------------------------------------------------------------
# OHLCV AGGREGATION
# ---------------------------------------------------------------------

def _aggregate_bucket(
    records: Sequence[Dict[str, Any]],
    symbol: str,
    target_timeframe: str,
    bucket_start: datetime,
    bucket_end: datetime,
) -> Candle:
    """
    Aggregate one bucket using standard OHLCV rules.

    Open:
        First source candle open.

    High:
        Maximum source candle high.

    Low:
        Minimum source candle low.

    Close:
        Last source candle close.

    Volume:
        Sum of source candle volumes.
    """

    if not records:
        raise ValueError(
            "Cannot aggregate an empty timeframe bucket."
        )

    ordered = sorted(
        records,
        key=lambda item: item["timestamp"],
    )

    aggregated = Candle(
        symbol=symbol,
        timeframe=target_timeframe,
        timestamp=bucket_start.isoformat(),
        open=float(ordered[0]["candle"].open),
        high=max(
            float(item["candle"].high)
            for item in ordered
        ),
        low=min(
            float(item["candle"].low)
            for item in ordered
        ),
        close=float(ordered[-1]["candle"].close),
        volume=sum(
            float(item["candle"].volume)
            for item in ordered
        ),
    )

    aggregated.validate()

    return aggregated


# ---------------------------------------------------------------------
# BUCKET QUALITY
# ---------------------------------------------------------------------

def _analyse_bucket_coverage(
    records: Sequence[Dict[str, Any]],
    source_timeframe: str,
    bucket_start: datetime,
    bucket_end: datetime,
) -> Dict[str, Any]:

    ordered = sorted(
        records,
        key=lambda item: item["timestamp"],
    )

    source_seconds = TIMEFRAME_SECONDS[source_timeframe]

    first_timestamp = ordered[0]["timestamp"]
    last_timestamp = ordered[-1]["timestamp"]

    expected_slots = _expected_calendar_slots(
        bucket_start,
        bucket_end,
        source_timeframe,
    )

    observed_slots = len(ordered)

    if expected_slots is None:

        coverage_percent = None
        exceeds_expected = None

    else:

        coverage_percent = round(
            min(
                100.0,
                observed_slots / expected_slots * 100.0,
            ),
            2,
        )

        exceeds_expected = (
            observed_slots > expected_slots
        )

    starts_at_boundary = (
        first_timestamp == bucket_start
    )

    ends_at_boundary = (
        last_timestamp + timedelta(seconds=source_seconds)
        == bucket_end
    )

    return {
        "bucket_start": bucket_start.isoformat(),

        "bucket_end": bucket_end.isoformat(),

        "observed_source_candles": observed_slots,

        "expected_calendar_slots": expected_slots,

        "calendar_slot_coverage_percent": coverage_percent,

        "observed_slots_exceed_expected": exceeds_expected,

        "first_source_timestamp": first_timestamp.isoformat(),

        "last_source_timestamp": last_timestamp.isoformat(),

        "starts_at_bucket_boundary": starts_at_boundary,

        "ends_at_bucket_boundary": ends_at_boundary,

        "full_boundary_coverage": (
            starts_at_boundary and ends_at_boundary
        ),

        "boundary_status": (
            "FULL_BOUNDARY_COVERAGE"
            if starts_at_boundary and ends_at_boundary
            else "PARTIAL_BOUNDARY_COVERAGE"
        ),

        "source_candles_are_chronological": True,
    }


# ---------------------------------------------------------------------
# MAIN ENGINE
# ---------------------------------------------------------------------

def resample_candles(
    candles: Sequence[Candle],
    target_timeframe: str,
    require_full_boundary_coverage: bool = False,
) -> Dict[str, Any]:
    """
    Convert lower-timeframe historical candles into
    higher-timeframe OHLCV candles.

    Parameters:
        candles:
            Validated chronological source candles.

        target_timeframe:
            Supported higher timeframe.

        require_full_boundary_coverage:
            When True, omit buckets that do not contain both
            the first and final source candle boundaries.

            This is a strict filtering option. It can exclude
            normal Forex weekly or daily bars due to market
            closure schedules.

    Returns:
        Structured result containing aggregated Candle objects,
        bucket diagnostics and data coverage information.
    """

    _validate_boolean(
        require_full_boundary_coverage,
        "require_full_boundary_coverage",
    )

    data = _normalise_candles(candles)

    target = _normalise_timeframe(
        target_timeframe,
        "target_timeframe",
    )

    source = _normalise_timeframe(
        data[0].timeframe,
        "source_timeframe",
    )

    if target == source:
        raise ValueError(
            "Target timeframe must be higher than source timeframe."
        )

    if TIMEFRAME_ORDER[target] < TIMEFRAME_ORDER[source]:
        raise ValueError(
            "Target timeframe cannot be lower than source timeframe."
        )

    if source == "MN":
        raise ValueError(
            "Monthly candles cannot be resampled into a higher timeframe."
        )

    symbol = data[0].symbol.strip().upper()

    groups = _group_source_candles(
        candles=data,
        target_timeframe=target,
        source_timeframe=source,
    )

    aggregated_candles: List[Candle] = []

    bucket_reports: List[Dict[str, Any]] = []

    omitted_buckets = 0

    for bucket_start, records in groups.items():

        bucket_end = records[0]["bucket_end"]

        coverage = _analyse_bucket_coverage(
            records=records,
            source_timeframe=source,
            bucket_start=bucket_start,
            bucket_end=bucket_end,
        )

        if (
            require_full_boundary_coverage
            and not coverage["full_boundary_coverage"]
        ):

            omitted_buckets += 1

            coverage["aggregation_status"] = (
                "OMITTED_INCOMPLETE_BOUNDARIES"
            )

            bucket_reports.append(coverage)

            continue

        aggregated = _aggregate_bucket(
            records=records,
            symbol=symbol,
            target_timeframe=target,
            bucket_start=bucket_start,
            bucket_end=bucket_end,
        )

        aggregated_candles.append(aggregated)

        coverage["aggregation_status"] = "AGGREGATED"

        bucket_reports.append(coverage)

    if aggregated_candles:
        validate_candles(aggregated_candles)

    total_buckets = len(groups)

    aggregated_count = len(aggregated_candles)

    partial_count = sum(
        not item["full_boundary_coverage"]
        for item in bucket_reports
    )

    return {
        "engine": ENGINE_NAME,

        "version": ENGINE_VERSION,

        "status": (
            "READY"
            if aggregated_candles
            else "NO_AGGREGATED_CANDLES"
        ),

        "instrument": symbol,

        "source_timeframe": source,

        "target_timeframe": target,

        "summary": {
            "source_candles": len(data),

            "target_buckets_found": total_buckets,

            "aggregated_candles": aggregated_count,

            "omitted_buckets": omitted_buckets,

            "partial_boundary_buckets": partial_count,

            "complete_boundary_buckets": (
                total_buckets - partial_count
            ),
        },

        "candles": aggregated_candles,

        "bucket_diagnostics": bucket_reports,

        "configuration": {
            "timestamp_reference": "CANDLE_OPEN_TIME",

            "timezone": "UTC",

            "weekly_bucket_start": "MONDAY_00:00_UTC",

            "ohlcv_method": "STANDARD_AGGREGATION",

            "volume_method": "SUM",

            "require_full_boundary_coverage": (
                require_full_boundary_coverage
            ),

            "missing_bars_interpolated": False,
        },

        "limitations": [
            "Aggregation uses UTC calendar boundaries.",

            "Weekly buckets begin Monday at 00:00 UTC.",

            "Market-specific trading calendars are not applied.",

            "Calendar-slot coverage is not true market-session coverage.",

            "Missing source candles are never fabricated.",

            "Partial buckets can represent incomplete historical coverage.",

            "Volume values are summed exactly as supplied.",

            "Broker-specific volume differences are not reconciled.",

            "Strict boundary filtering can exclude legitimate market-session bars.",

            "Weekly candles crossing month boundaries cannot be split accurately.",

            "Use daily or lower-timeframe source data for monthly aggregation.",

            "This engine performs historical data transformation only.",

            "No predictions or trading instructions are generated.",
        ],
    }


# ---------------------------------------------------------------------
# DESCRIPTIVE ALIAS
# ---------------------------------------------------------------------

def aggregate_timeframe(
    candles: Sequence[Candle],
    target_timeframe: str,
    **kwargs: Any,
) -> Dict[str, Any]:

    return resample_candles(
        candles,
        target_timeframe,
        **kwargs,
    )