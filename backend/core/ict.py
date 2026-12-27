"""PLAYBOY EA - ICT Historical Market Context Engine.

This module analyses supplied OHLCV candles only. It does not connect to a
broker, generate live orders, or execute trades.

Candle timestamp convention: Candle.timestamp is interpreted as the opening
time of that candle. All timestamps must include an explicit offset;
calculations are converted to configured IANA time zones for session and
calendar boundaries.
"""

from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from math import isfinite
from typing import Mapping, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .liquidity import find_confirmed_pivots
from .market_data import Candle, validate_candles


ENGINE_VERSION = "1.0.0"

# Configurable reference windows, with daylight-saving support.
DEFAULT_SESSION_WINDOWS = {
    "LONDON_KILL_ZONE": {
        "timezone": "Europe/London",
        "start": "07:00",
        "end": "10:00",
    },
    "NEW_YORK_KILL_ZONE": {
        "timezone": "America/New_York",
        "start": "07:00",
        "end": "10:00",
    },
}


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonnegative_number(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite non-negative number")
    return float(value)


def _get_timezone(name: str, field_name: str) -> ZoneInfo:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{field_name} must be a valid IANA time-zone name")
    try:
        return ZoneInfo(name.strip())
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"Unknown {field_name}: {name!r}") from exc


def _parse_hhmm(value: str, field_name: str) -> time:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must use HH:MM format")

    parts = value.strip().split(":")

    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise ValueError(f"{field_name} must use HH:MM format")

    hour, minute = (int(part) for part in parts)

    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"{field_name} must be a valid 24-hour time")

    return time(hour=hour, minute=minute)


def _parse_timestamp(value: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Candle timestamp is required")

    raw = value.strip()

    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"

    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(
            "Candle timestamp must be valid ISO-8601"
        ) from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("Candle timestamp must include a timezone")

    return parsed.astimezone(timezone.utc)


def _normalise_sessions(
    session_windows: Mapping | None,
) -> list[dict]:
    source = (
        DEFAULT_SESSION_WINDOWS
        if session_windows is None
        else session_windows
    )

    if not isinstance(source, Mapping):
        raise ValueError("session_windows must be a mapping")

    normalised = []
    used_names = set()

    for raw_name, definition in source.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("Every session must have a non-empty name")

        name = (
            raw_name.strip()
            .upper()
            .replace(" ", "_")
            .replace("-", "_")
        )

        if name in used_names:
            raise ValueError(
                f"Duplicate session name after normalisation: {name}"
            )

        used_names.add(name)

        if not isinstance(definition, Mapping):
            raise ValueError(f"Session {name} must be a mapping")

        zone_name = definition.get("timezone")
        zone = _get_timezone(
            zone_name,
            f"timezone for {name}",
        )

        start = _parse_hhmm(
            definition.get("start"),
            f"start for {name}",
        )

        end = _parse_hhmm(
            definition.get("end"),
            f"end for {name}",
        )

        if start == end:
            raise ValueError(
                f"Session {name} cannot have identical start and end times"
            )

        normalised.append({
            "name": name,
            "timezone_name": zone_name.strip(),
            "zone": zone,
            "start": start,
            "end": end,
            "overnight": end <= start,
        })

    return normalised


def _session_anchor_date(
    local_dt: datetime,
    start: time,
    end: time,
) -> date | None:
    """Return the session start date when local_dt is inside its window."""

    local_clock = local_dt.timetz().replace(tzinfo=None)
    overnight = end <= start

    if not overnight:
        return local_dt.date() if start <= local_clock < end else None

    if local_clock >= start:
        return local_dt.date()

    if local_clock < end:
        return local_dt.date() - timedelta(days=1)

    return None


def _session_names_at(
    timestamp_utc: datetime,
    sessions: Sequence[dict],
) -> list[str]:
    names = []

    for session in sessions:
        local_dt = timestamp_utc.astimezone(session["zone"])

        anchor = _session_anchor_date(
            local_dt,
            session["start"],
            session["end"],
        )

        if anchor is not None:
            names.append(session["name"])

    return names


def _build_session_ranges(
    candles: Sequence[Candle],
    timestamps: Sequence[datetime],
    sessions: Sequence[dict],
) -> tuple[dict, dict]:
    grouped = {
        session["name"]: defaultdict(list)
        for session in sessions
    }

    latest_utc = timestamps[-1]

    for candle, timestamp_utc in zip(candles, timestamps):
        for session in sessions:
            local_dt = timestamp_utc.astimezone(session["zone"])

            anchor = _session_anchor_date(
                local_dt,
                session["start"],
                session["end"],
            )

            if anchor is not None:
                grouped[session["name"]][anchor].append(
                    (candle, timestamp_utc)
                )

    ranges_by_session = {}
    latest_ranges = {}

    for session in sessions:
        name = session["name"]
        reports = []

        for session_date, rows in sorted(grouped[name].items()):
            local_latest = latest_utc.astimezone(session["zone"])

            end_date = session_date + (
                timedelta(days=1)
                if session["overnight"]
                else timedelta(0)
            )

            is_complete = (
                local_latest.date() > end_date
                or (
                    local_latest.date() == end_date
                    and local_latest.timetz().replace(tzinfo=None)
                    >= session["end"]
                )
            )

            session_candles = [row[0] for row in rows]

            reports.append({
                "session": name,
                "session_date": session_date.isoformat(),
                "timezone": session["timezone_name"],
                "window_start": session["start"].strftime("%H:%M"),
                "window_end": session["end"].strftime("%H:%M"),
                "open": session_candles[0].open,
                "high": max(c.high for c in session_candles),
                "low": min(c.low for c in session_candles),
                "close": session_candles[-1].close,
                "candle_count": len(session_candles),
                "first_candle_utc": rows[0][1].isoformat(),
                "last_candle_utc": rows[-1][1].isoformat(),
                "status": (
                    "WINDOW_ENDED_IN_DATA"
                    if is_complete
                    else "WINDOW_NOT_YET_ENDED_IN_DATA"
                ),
                "coverage_note": (
                    "The window end is present in the supplied timeline; "
                    "actual candle completeness depends on input coverage."
                ),
            })

        ranges_by_session[name] = reports
        latest_ranges[name] = reports[-1] if reports else None

    return ranges_by_session, latest_ranges


def _aggregate_daily(
    candles: Sequence[Candle],
    timestamps: Sequence[datetime],
    analysis_zone: ZoneInfo,
) -> list[dict]:
    grouped = defaultdict(list)

    for candle, timestamp_utc in zip(candles, timestamps):
        local_date = timestamp_utc.astimezone(analysis_zone).date()
        grouped[local_date].append(candle)

    days = []

    for trading_date, rows in sorted(grouped.items()):
        days.append({
            "date": trading_date,
            "open": rows[0].open,
            "high": max(c.high for c in rows),
            "low": min(c.low for c in rows),
            "close": rows[-1].close,
            "candle_count": len(rows),
        })

    results = []

    for index, current in enumerate(days):
        previous = days[index - 1] if index > 0 else None
        displacement = current["close"] - current["open"]

        results.append({
            "date": current["date"].isoformat(),
            "timezone": analysis_zone.key,
            "open": current["open"],
            "open_basis": "FIRST_AVAILABLE_CANDLE_IN_ANALYSIS_DATE",
            "high": current["high"],
            "low": current["low"],
            "close": current["close"],
            "displacement": displacement,
            "displacement_percent": (
                displacement / current["open"]
            ) * 100.0,
            "candle_count": current["candle_count"],
            "previous_trading_day": (
                previous["date"].isoformat() if previous else None
            ),
            "previous_day_high": (
                previous["high"] if previous else None
            ),
            "previous_day_low": (
                previous["low"] if previous else None
            ),
        })

    return results


def _aggregate_weekly(
    daily_context: Sequence[dict],
) -> list[dict]:
    grouped = defaultdict(list)

    for day in daily_context:
        local_date = date.fromisoformat(day["date"])
        iso = local_date.isocalendar()

        grouped[(iso.year, iso.week)].append(day)

    weeks = []

    for week_key, days in sorted(grouped.items()):
        weeks.append({
            "week": f"{week_key[0]}-W{week_key[1]:02d}",
            "week_key": week_key,
            "open": days[0]["open"],
            "high": max(day["high"] for day in days),
            "low": min(day["low"] for day in days),
            "close": days[-1]["close"],
            "trading_days": len(days),
        })

    results = []

    for index, current in enumerate(weeks):
        previous = weeks[index - 1] if index > 0 else None

        results.append({
            "week": current["week"],
            "open": current["open"],
            "open_basis": "FIRST_AVAILABLE_CANDLE_IN_WEEK",
            "high": current["high"],
            "low": current["low"],
            "close": current["close"],
            "trading_days": current["trading_days"],
            "previous_week": (
                previous["week"] if previous else None
            ),
            "previous_week_high": (
                previous["high"] if previous else None
            ),
            "previous_week_low": (
                previous["low"] if previous else None
            ),
        })

    return results


def _latest_dealing_range(
    candles: Sequence[Candle],
    left: int,
    right: int,
) -> dict | None:
    pivots = find_confirmed_pivots(
        candles,
        left=left,
        right=right,
    )

    # Exclude a same-bar high/low pair because it cannot define
    # a chronological dealing range.
    by_index = defaultdict(list)

    for pivot in pivots:
        by_index[pivot.index].append(pivot)

    ordered = []

    for index in sorted(by_index):
        same_bar = by_index[index]

        if len(same_bar) == 1:
            ordered.append(same_bar[0])

    compressed = []

    for pivot in ordered:
        if compressed and compressed[-1].kind == pivot.kind:
            previous = compressed[-1]

            more_extreme = (
                pivot.price >= previous.price
                if pivot.kind == "HIGH"
                else pivot.price <= previous.price
            )

            if more_extreme:
                compressed[-1] = pivot

        else:
            compressed.append(pivot)

    pair = None

    for index in range(len(compressed) - 1, 0, -1):
        first = compressed[index - 1]
        second = compressed[index]

        if first.kind == second.kind:
            continue

        high_pivot = first if first.kind == "HIGH" else second
        low_pivot = first if first.kind == "LOW" else second

        if high_pivot.price > low_pivot.price:
            pair = (high_pivot, low_pivot)
            break

    if pair is None:
        return None

    high_pivot, low_pivot = pair

    range_high = high_pivot.price
    range_low = low_pivot.price

    equilibrium = (range_high + range_low) / 2.0
    latest_close = candles[-1].close

    if latest_close > equilibrium:
        position = "PREMIUM"
    elif latest_close < equilibrium:
        position = "DISCOUNT"
    else:
        position = "EQUILIBRIUM"

    return {
        "high": range_high,
        "low": range_low,
        "equilibrium": equilibrium,
        "range_size": range_high - range_low,
        "high_pivot_index": high_pivot.index,
        "low_pivot_index": low_pivot.index,
        "high_pivot_timestamp": candles[high_pivot.index].timestamp,
        "low_pivot_timestamp": candles[low_pivot.index].timestamp,
        "latest_close": latest_close,
        "position": position,
        "status": "HISTORICAL_CONFIRMED_SWING_RANGE",
    }


def _analyse_fair_value_gaps(
    candles: Sequence[Candle],
    timestamps: Sequence[datetime],
    sessions: Sequence[dict],
    minimum_fvg_size: float,
    event_limit: int,
) -> list[dict]:
    gaps = []

    for index in range(2, len(candles)):
        first = candles[index - 2]
        current = candles[index]

        direction = None
        bottom = None
        top = None

        if current.low > first.high:
            direction = "BULLISH"
            bottom = first.high
            top = current.low

        elif current.high < first.low:
            direction = "BEARISH"
            bottom = current.high
            top = first.low

        if direction is None:
            continue

        gap_size = top - bottom

        if gap_size < minimum_fvg_size:
            continue

        partial_index = None
        filled_index = None
        invalidated_index = None

        # Historical mitigation evaluation.
        for future_index in range(index + 1, len(candles)):
            future = candles[future_index]

            if direction == "BULLISH":
                if partial_index is None and future.low < top:
                    partial_index = future_index

                if filled_index is None and future.low <= bottom:
                    filled_index = future_index

                if invalidated_index is None and future.close < bottom:
                    invalidated_index = future_index

            else:
                if partial_index is None and future.high > bottom:
                    partial_index = future_index

                if filled_index is None and future.high >= top:
                    filled_index = future_index

                if invalidated_index is None and future.close > top:
                    invalidated_index = future_index

        if filled_index is not None:
            status = "FILLED"

        elif partial_index is not None:
            status = "PARTIALLY_MITIGATED"

        else:
            status = "OPEN"

        gaps.append({
            "direction": direction,
            "bottom": bottom,
            "top": top,
            "midpoint": (bottom + top) / 2.0,
            "size": gap_size,
            "formation_index": index,
            "formation_timestamp": timestamps[index].isoformat(),
            "formation_candle_timestamp": candles[index].timestamp,
            "formation_sessions": _session_names_at(
                timestamps[index],
                sessions,
            ),
            "age_bars": len(candles) - 1 - index,
            "status_as_of_latest_candle": status,
            "first_mitigation_index": partial_index,
            "full_fill_index": filled_index,
            "invalidation_close_index": invalidated_index,
            "invalidated_by_close": invalidated_index is not None,
        })

    return gaps[-event_limit:]


def analyse_ict(
    candles: Sequence[Candle],
    analysis_timezone: str = "America/New_York",
    session_windows: Mapping | None = None,
    left: int = 2,
    right: int = 2,
    minimum_fvg_size: float = 0.0,
    event_limit: int = 100,
) -> dict:
    """Build ICT-style historical context from one chronological candle series.

    Args:
        candles: Validated candles for one symbol and timeframe.
        analysis_timezone: IANA zone for daily and weekly calendar boundaries.
        session_windows: Optional mapping of session names to timezone/start/end.
            Each entry looks like {"timezone": "Europe/London",
            "start": "07:00", "end": "10:00"}.
            Overnight windows are supported.
        left: Bars required to the left of a pivot.
        right: Bars required to confirm a pivot to the right.
        minimum_fvg_size: Minimum absolute price gap; instrument-specific.
        event_limit: Maximum number of most-recent FVG events returned.

    Notes:
        - Candle timestamps are treated as candle OPEN timestamps.
        - Session windows use IANA time zones and follow DST changes.
        - Previous day/week levels refer to the previous observed calendar
          day or ISO week in the selected analysis timezone.
        - FVG mitigation and fill status are retrospective through the final
          supplied candle. Re-run on historical prefixes for point-in-time
          backtests. Do not treat later information as known at formation.
    """

    if not isinstance(candles, Sequence):
        raise ValueError("candles must be a sequence")

    if len(candles) == 0:
        raise ValueError("At least one candle is required")

    validate_candles(candles)

    left = _positive_integer(left, "left")
    right = _positive_integer(right, "right")
    event_limit = _positive_integer(event_limit, "event_limit")

    minimum_fvg_size = _nonnegative_number(
        minimum_fvg_size,
        "minimum_fvg_size",
    )

    analysis_zone = _get_timezone(
        analysis_timezone,
        "analysis_timezone",
    )

    sessions = _normalise_sessions(session_windows)

    timestamps = [
        _parse_timestamp(candle.timestamp)
        for candle in candles
    ]

    daily_context = _aggregate_daily(
        candles,
        timestamps,
        analysis_zone,
    )

    weekly_context = _aggregate_weekly(daily_context)

    session_ranges, latest_session_ranges = _build_session_ranges(
        candles,
        timestamps,
        sessions,
    )

    dealing_range = _latest_dealing_range(
        candles,
        left,
        right,
    )

    fair_value_gaps = _analyse_fair_value_gaps(
        candles,
        timestamps,
        sessions,
        minimum_fvg_size,
        event_limit,
    )

    latest_timestamp = timestamps[-1]

    latest_session_names = _session_names_at(
        latest_timestamp,
        sessions,
    )

    latest_day = daily_context[-1]
    latest_week = weekly_context[-1]

    warnings = []

    if len(candles) < left + right + 1:
        warnings.append(
            "Insufficient candles for confirmed swing analysis"
        )

    if len(candles) < 3:
        warnings.append(
            "At least three candles are required to detect FVGs"
        )

    if not fair_value_gaps:
        warnings.append(
            "No fair value gaps met the configured size rule"
        )

    if not any(session_ranges.values()):
        warnings.append(
            "No candles fell inside the configured session windows"
        )

    return {
        "engine": "PLAYBOY EA ICT Historical Context Engine",
        "version": ENGINE_VERSION,
        "scope": "HISTORICAL_ANALYSIS_ONLY",
        "live_execution": False,
        "instrument": candles[0].symbol.strip().upper(),
        "timeframe": candles[0].timeframe.strip().upper(),
        "analysis_timezone": analysis_zone.key,

        "data": {
            "candle_count": len(candles),
            "first_candle_timestamp": candles[0].timestamp,
            "last_candle_timestamp": candles[-1].timestamp,
            "timestamp_convention": "CANDLE_OPEN_TIME",
            "chronological_validation": "PASSED",
        },

        "kill_zones": {
            "configured_windows": [
                {
                    "name": session["name"],
                    "timezone": session["timezone_name"],
                    "start": session["start"].strftime("%H:%M"),
                    "end": session["end"].strftime("%H:%M"),
                    "overnight": session["overnight"],
                }
                for session in sessions
            ],
            "active_at_latest_candle": latest_session_names,
            "historical_ranges": session_ranges,
            "latest_ranges": latest_session_ranges,
        },

        "daily_context": daily_context,
        "weekly_context": weekly_context,

        "previous_day_levels": {
            "reference_date": latest_day["previous_trading_day"],
            "high": latest_day["previous_day_high"],
            "low": latest_day["previous_day_low"],
        },

        "previous_week_levels": {
            "reference_week": latest_week["previous_week"],
            "high": latest_week["previous_week_high"],
            "low": latest_week["previous_week_low"],
        },

        "daily_open": {
            "date": latest_day["date"],
            "price": latest_day["open"],
            "open_basis": latest_day["open_basis"],
            "latest_close": latest_day["close"],
            "displacement": latest_day["displacement"],
            "displacement_percent": latest_day["displacement_percent"],
        },

        "dealing_range": dealing_range,

        "fair_value_gaps": {
            "events_returned": len(fair_value_gaps),
            "event_limit": event_limit,
            "minimum_size": minimum_fvg_size,
            "status_basis": "RETROSPECTIVE_THROUGH_LATEST_CANDLE",
            "events": fair_value_gaps,
        },

        "diagnostics": {
            "status": "READY" if len(candles) >= 3 else "LIMITED_DATA",
            "warnings": warnings,
            "no_trade_instruction": True,
        },

        "interpretation": (
            "These are historical price-action references, not predictions, "
            "probabilities, or instructions to enter a trade."
        ),
    }


# American-English alias.
analyze_ict = analyse_ict