"""
PLAYBOY EA - Market Session Analysis Engine
Version: 1.0.0

Purpose:
    Analyse historical price behaviour across configurable
    financial-market sessions.

Default sessions:
    Sydney
    Tokyo
    London
    New York

Features:
    - IANA timezone support.
    - Automatic daylight-saving adjustments.
    - Configurable session opening and closing hours.
    - Overnight session support.
    - Historical session returns.
    - Session price ranges.
    - Average candle ranges.
    - Positive and negative candle statistics.
    - Session-by-session historical comparisons.
    - Configurable historical output limit.

Engineering:
    - Uses supplied historical candle data only.
    - Does not interpolate missing observations.
    - Does not assume every session is fully represented.
    - Uses candle opening timestamps for session assignment.
    - No future data or predictive claims.

Important:
    Session behaviour is descriptive historical information.
    Session statistics do not establish predictive accuracy.
    This engine does not generate trading instructions.
"""

from __future__ import annotations

import math

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from statistics import mean, median, pstdev
from typing import Any, Dict, List
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from backend.core.market_data import Candle, validate_candles


ENGINE_NAME = "PLAYBOY EA Market Session Analysis Engine"
ENGINE_VERSION = "1.0.0"


# ---------------------------------------------------------------------
# DEFAULT SESSION DEFINITIONS
# ---------------------------------------------------------------------

DEFAULT_SESSIONS = {
    "SYDNEY": {
        "timezone": "Australia/Sydney",
        "start_hour": 8,
        "end_hour": 17,
    },
    "TOKYO": {
        "timezone": "Asia/Tokyo",
        "start_hour": 9,
        "end_hour": 18,
    },
    "LONDON": {
        "timezone": "Europe/London",
        "start_hour": 8,
        "end_hour": 17,
    },
    "NEW_YORK": {
        "timezone": "America/New_York",
        "start_hour": 8,
        "end_hour": 17,
    },
}


# ---------------------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------------------

def _validate_integer(
    value: int,
    name: str,
    minimum: int = 0,
    maximum: int | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")

    if value < minimum:
        raise ValueError(
            f"{name} must be at least {minimum}."
        )

    if maximum is not None and value > maximum:
        raise ValueError(
            f"{name} must not exceed {maximum}."
        )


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
            "At least one candle is required."
        )

    validate_candles(data)

    return data


def _parse_timestamp(value: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            "Candle timestamp must be a non-empty string."
        )

    raw = value.strip()

    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"

    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(
            "Candle timestamp must be valid ISO-8601."
        ) from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            "Candle timestamp must include timezone information."
        )

    return parsed.astimezone(timezone.utc)


def _timestamp_string(value: datetime) -> str:
    return value.isoformat()


# ---------------------------------------------------------------------
# SESSION CONFIGURATION
# ---------------------------------------------------------------------

def _normalise_sessions(
    sessions: Mapping[str, Mapping[str, Any]] | None,
) -> Dict[str, Dict[str, Any]]:
    """
    Validate session definitions.

    Required fields:
        timezone
        start_hour
        end_hour

    Hours use the local timezone of each session.
    Start is inclusive and end is exclusive.
    """

    source = (
        DEFAULT_SESSIONS
        if sessions is None
        else sessions
    )

    if not isinstance(source, Mapping) or not source:
        raise ValueError(
            "Sessions must be a non-empty mapping."
        )

    if len(source) > 20:
        raise ValueError(
            "A maximum of 20 sessions is supported."
        )

    result: Dict[str, Dict[str, Any]] = {}

    for name, settings in source.items():

        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                "Every session requires a non-empty name."
            )

        session_name = name.strip().upper()

        if session_name in result:
            raise ValueError(
                f"Duplicate session name: {session_name}."
            )

        if not isinstance(settings, Mapping):
            raise ValueError(
                f"{session_name}: settings must be a mapping."
            )

        timezone_name = settings.get("timezone")

        if (
            not isinstance(timezone_name, str)
            or not timezone_name.strip()
        ):
            raise ValueError(
                f"{session_name}: timezone is required."
            )

        try:
            zone = ZoneInfo(timezone_name)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError(
                f"{session_name}: unknown timezone "
                f"{timezone_name!r}."
            ) from None

        start_hour = settings.get("start_hour")
        end_hour = settings.get("end_hour")

        _validate_integer(
            start_hour,
            f"{session_name}.start_hour",
            minimum=0,
            maximum=23,
        )

        _validate_integer(
            end_hour,
            f"{session_name}.end_hour",
            minimum=0,
            maximum=23,
        )

        if start_hour == end_hour:
            raise ValueError(
                f"{session_name}: start_hour and end_hour "
                "cannot be equal."
            )

        result[session_name] = {
            "timezone": timezone_name,
            "zone": zone,
            "start_hour": start_hour,
            "end_hour": end_hour,
        }

    return result


# ---------------------------------------------------------------------
# SESSION IDENTIFICATION
# ---------------------------------------------------------------------

def _get_session_date(
    local_timestamp: datetime,
    start_hour: int,
    end_hour: int,
) -> date:
    """
    Assign overnight session candles to the date on which
    their session began.
    """

    if start_hour > end_hour:
        if local_timestamp.hour < end_hour:
            return (
                local_timestamp.date()
                - timedelta(days=1)
            )

    return local_timestamp.date()


def _is_inside_session(
    local_timestamp: datetime,
    start_hour: int,
    end_hour: int,
) -> bool:
    hour = local_timestamp.hour

    if start_hour < end_hour:
        return start_hour <= hour < end_hour

    # Overnight session.
    return hour >= start_hour or hour < end_hour


# ---------------------------------------------------------------------
# SESSION DATA GROUPING
# ---------------------------------------------------------------------

def _group_session_candles(
    candles: Sequence[Candle],
    session: Mapping[str, Any],
) -> Dict[date, List[Dict[str, Any]]]:

    zone = session["zone"]

    start_hour = session["start_hour"]
    end_hour = session["end_hour"]

    grouped: Dict[
        date,
        List[Dict[str, Any]]
    ] = defaultdict(list)

    for index, candle in enumerate(candles):

        utc_timestamp = _parse_timestamp(
            candle.timestamp
        )

        local_timestamp = utc_timestamp.astimezone(zone)

        if not _is_inside_session(
            local_timestamp,
            start_hour,
            end_hour,
        ):
            continue

        session_date = _get_session_date(
            local_timestamp,
            start_hour,
            end_hour,
        )

        grouped[session_date].append(
            {
                "index": index,
                "candle": candle,
                "utc_timestamp": utc_timestamp,
                "local_timestamp": local_timestamp,
            }
        )

    return dict(sorted(grouped.items()))


# ---------------------------------------------------------------------
# INDIVIDUAL SESSION-DAY ANALYSIS
# ---------------------------------------------------------------------

def _analyse_session_day(
    records: Sequence[Dict[str, Any]],
    session_name: str,
) -> Dict[str, Any]:

    if not records:
        raise ValueError(
            "Session-day analysis requires candle records."
        )

    first = records[0]["candle"]
    last = records[-1]["candle"]

    opens = [
        float(item["candle"].open)
        for item in records
    ]

    highs = [
        float(item["candle"].high)
        for item in records
    ]

    lows = [
        float(item["candle"].low)
        for item in records
    ]

    closes = [
        float(item["candle"].close)
        for item in records
    ]

    ranges = [
        high - low
        for high, low in zip(highs, lows)
    ]

    candle_returns = [
        (
            (close - open_price)
            / open_price
        ) * 100.0
        for open_price, close in zip(opens, closes)
    ]

    session_open = float(first.open)
    session_close = float(last.close)

    if session_open <= 0:
        raise ValueError(
            "Session opening price must be positive."
        )

    session_change_percent = (
        (session_close - session_open)
        / session_open
    ) * 100.0

    session_high = max(highs)
    session_low = min(lows)

    session_range = session_high - session_low

    session_range_percent = (
        session_range / session_open
    ) * 100.0

    bullish_candles = sum(
        close > open_price
        for open_price, close in zip(opens, closes)
    )

    bearish_candles = sum(
        close < open_price
        for open_price, close in zip(opens, closes)
    )

    neutral_candles = (
        len(records)
        - bullish_candles
        - bearish_candles
    )

    total_volume = sum(
        float(item["candle"].volume)
        for item in records
    )

    return {
        "session": session_name,

        "session_date": records[0][
            "local_timestamp"
        ].date().isoformat(),

        "candle_count": len(records),

        "first_candle_timestamp_utc": (
            records[0]["utc_timestamp"].isoformat()
        ),

        "last_candle_timestamp_utc": (
            records[-1]["utc_timestamp"].isoformat()
        ),

        "session_prices": {
            "open": session_open,
            "high": session_high,
            "low": session_low,
            "close": session_close,
            "range": round(session_range, 10),
        },

        "session_change_percent": round(
            session_change_percent,
            8,
        ),

        "session_range_percent": round(
            session_range_percent,
            8,
        ),

        "candle_activity": {
            "bullish_candles": bullish_candles,
            "bearish_candles": bearish_candles,
            "neutral_candles": neutral_candles,
        },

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

        "average_candle_return_percent": round(
            mean(candle_returns),
            8,
        ),

        "total_reported_volume": round(
            total_volume,
            8,
        ),

        "observed_data_only": True,
    }


# ---------------------------------------------------------------------
# AGGREGATE SESSION STATISTICS
# ---------------------------------------------------------------------

def _aggregate_session_statistics(
    session_days: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:

    if not session_days:
        return {
            "available": False,
            "observed_sessions": 0,
        }

    changes = [
        item["session_change_percent"]
        for item in session_days
    ]

    ranges = [
        item["session_range_percent"]
        for item in session_days
    ]

    average_candle_ranges = [
        item["average_candle_range"]
        for item in session_days
    ]

    positive_days = sum(
        value > 0
        for value in changes
    )

    negative_days = sum(
        value < 0
        for value in changes
    )

    unchanged_days = (
        len(changes)
        - positive_days
        - negative_days
    )

    return {
        "available": True,

        "observed_sessions": len(session_days),

        "mean_session_change_percent": round(
            mean(changes),
            8,
        ),

        "median_session_change_percent": round(
            median(changes),
            8,
        ),

        "session_return_standard_deviation": round(
            pstdev(changes),
            8,
        ),

        "best_observed_session_percent": round(
            max(changes),
            8,
        ),

        "worst_observed_session_percent": round(
            min(changes),
            8,
        ),

        "positive_sessions": positive_days,
        "negative_sessions": negative_days,
        "unchanged_sessions": unchanged_days,

        "positive_session_percentage": round(
            positive_days / len(changes) * 100,
            4,
        ),

        "mean_session_range_percent": round(
            mean(ranges),
            8,
        ),

        "median_session_range_percent": round(
            median(ranges),
            8,
        ),

        "mean_average_candle_range": round(
            mean(average_candle_ranges),
            10,
        ),

        "units": {
            "session_return": "PERCENT",
            "session_range": "PERCENT_OF_SESSION_OPEN",
            "average_candle_range": "PRICE_UNITS",
        },
    }


# ---------------------------------------------------------------------
# SESSION ENGINE
# ---------------------------------------------------------------------

def analyse_market_sessions(
    candles: Sequence[Candle],
    sessions: Mapping[str, Mapping[str, Any]] | None = None,
    history_limit: int = 100,
) -> Dict[str, Any]:
    """
    Analyse historical candle behaviour by market session.

    Parameters:
        candles:
            Chronological Candle objects for one instrument
            and timeframe.

        sessions:
            Optional custom session definitions.

            Example:
                {
                    "LONDON": {
                        "timezone": "Europe/London",
                        "start_hour": 8,
                        "end_hour": 17
                    }
                }

        history_limit:
            Maximum number of session-day observations
            returned per session.

    Returns:
        Structured historical session analysis.

    Session assignment:
        Candle opening timestamps are converted into each
        session's local timezone.

        Session start is inclusive.
        Session end is exclusive.
    """

    _validate_integer(
        history_limit,
        "history_limit",
        minimum=1,
    )

    data = _normalise_candles(candles)

    session_definitions = _normalise_sessions(
        sessions
    )

    session_reports: Dict[str, Any] = {}

    for session_name, session in session_definitions.items():

        grouped = _group_session_candles(
            candles=data,
            session=session,
        )

        all_session_days = [
            _analyse_session_day(
                records=records,
                session_name=session_name,
            )
            for records in grouped.values()
        ]

        aggregate = _aggregate_session_statistics(
            all_session_days
        )

        returned_history = all_session_days[
            -history_limit:
        ]

        session_reports[session_name] = {
            "configuration": {
                "timezone": session["timezone"],
                "start_hour": session["start_hour"],
                "end_hour": session["end_hour"],
                "start_inclusive": True,
                "end_exclusive": True,
            },

            "status": (
                "READY"
                if all_session_days
                else "NO_OBSERVATIONS"
            ),

            "summary": aggregate,

            "history": {
                "total_observed_sessions": len(
                    all_session_days
                ),
                "records_returned": len(
                    returned_history
                ),
                "records_omitted": (
                    len(all_session_days)
                    - len(returned_history)
                ),
                "sessions": returned_history,
            },

            "limitations": [
                "Session statistics use only supplied candles.",
                "A session may have incomplete historical coverage.",
                "Observed session dates do not prove full session coverage.",
                "Session times are based on candle opening timestamps.",
                "The reported session range covers observed candles only.",
                "Session overlaps are permitted.",
                "Historical session behaviour does not predict future outcomes.",
            ],
        }

    available_sessions = sum(
        report["status"] == "READY"
        for report in session_reports.values()
    )

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,

        "status": (
            "READY"
            if available_sessions > 0
            else "NO_SESSION_OBSERVATIONS"
        ),

        "instrument": data[0].symbol,
        "timeframe": data[0].timeframe,

        "data_window": {
            "candles_analyzed": len(data),
            "first_timestamp_utc": (
                _timestamp_string(
                    _parse_timestamp(data[0].timestamp)
                )
            ),
            "last_timestamp_utc": (
                _timestamp_string(
                    _parse_timestamp(data[-1].timestamp)
                )
            ),
        },

        "summary": {
            "configured_sessions": len(
                session_definitions
            ),
            "sessions_with_observations": (
                available_sessions
            ),
            "sessions_without_observations": (
                len(session_definitions)
                - available_sessions
            ),
            "assignment_method": (
                "CANDLE_OPEN_TIME_IN_SESSION_TIMEZONE"
            ),
        },

        "sessions": session_reports,

        "limitations": [
            "Session definitions are configurable analytical windows.",
            "Default session hours are not exchange trading calendars.",
            "Regional holidays are not automatically excluded.",
            "Daylight-saving adjustments use IANA timezone data.",
            "Historical sessions may contain missing candles.",
            "No market direction or future price movement is predicted.",
            "No trading instructions or execution are supported.",
        ],
    }


# American spelling compatibility
def analyze_market_sessions(
    candles: Sequence[Candle],
    **kwargs: Any,
) -> Dict[str, Any]:
    return analyse_market_sessions(
        candles,
        **kwargs,
    )