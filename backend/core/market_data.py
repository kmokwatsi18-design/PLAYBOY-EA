
"""PLAYBOY EA - Validated Historical Market Data."""

import csv
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from io import StringIO
from math import isfinite
from pathlib import Path


SUPPORTED_TIMEFRAMES = frozenset({
    "M1", "M5", "M15", "M30",
    "H1", "H4", "D1", "W1", "MN",
})

SYMBOL_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9._-]{2,19}$")

REQUIRED_CSV_COLUMNS = frozenset({
    "timestamp", "open", "high", "low", "close",
})


def _parse_timestamp(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Timestamp is required")

    raw = value.strip()

    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"

    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError("Timestamp must be valid ISO-8601") from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("Timestamp must include a timezone")

    return parsed.astimezone(timezone.utc)


def _valid_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
    )


@dataclass(frozen=True)
class Candle:
    symbol: str
    timeframe: str
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    def validate(self):
        if not isinstance(self.symbol, str):
            raise ValueError("Symbol must be text")

        symbol = self.symbol.strip().upper()

        if not SYMBOL_PATTERN.fullmatch(symbol):
            raise ValueError("Invalid symbol format")

        if not isinstance(self.timeframe, str):
            raise ValueError("Timeframe must be text")

        timeframe = self.timeframe.strip().upper()

        if timeframe not in SUPPORTED_TIMEFRAMES:
            raise ValueError("Unsupported timeframe")

        _parse_timestamp(self.timestamp)

        prices = (
            self.open,
            self.high,
            self.low,
            self.close,
        )

        if not all(_valid_number(value) for value in prices):
            raise ValueError("OHLC values must be finite numbers")

        if not _valid_number(self.volume):
            raise ValueError("Volume must be a finite number")

        if min(prices) <= 0:
            raise ValueError("Prices must be positive")

        if self.volume < 0:
            raise ValueError("Volume cannot be negative")

        if self.high < max(self.open, self.close, self.low):
            raise ValueError("Invalid candle high")

        if self.low > min(self.open, self.close, self.high):
            raise ValueError("Invalid candle low")

        return True


def validate_candles(candles):
    previous = None
    series = None

    for candle in candles:
        candle.validate()

        current = _parse_timestamp(candle.timestamp)
        current_series = (
            candle.symbol.strip().upper(),
            candle.timeframe.strip().upper(),
        )

        if series is None:
            series = current_series
        elif current_series != series:
            raise ValueError(
                "A dataset must contain one symbol and timeframe"
            )

        if previous is not None and current <= previous:
            raise ValueError(
                "Candles must be strictly chronological"
            )

        previous = current

    return candles


def parse_csv_candles(csv_text, symbol, timeframe):
    """Import historical OHLCV candles from CSV text."""

    if not isinstance(csv_text, str) or not csv_text.strip():
        raise ValueError("CSV data is empty")

    if not isinstance(symbol, str) or not isinstance(timeframe, str):
        raise ValueError("Symbol and timeframe are required")

    normalized_symbol = symbol.strip().upper()
    normalized_timeframe = timeframe.strip().upper()

    reader = csv.DictReader(
        StringIO(csv_text.lstrip("\ufeff"))
    )

    if not reader.fieldnames:
        raise ValueError("CSV header row is missing")

    headers = [
        header.strip().lower() if header else ""
        for header in reader.fieldnames
    ]

    if len(headers) != len(set(headers)):
        raise ValueError("CSV contains duplicate column names")

    missing = REQUIRED_CSV_COLUMNS.difference(headers)

    if missing:
        raise ValueError(
            "CSV is missing required columns: "
            + ", ".join(sorted(missing))
        )

    reader.fieldnames = headers

    candles = []

    for row_number, row in enumerate(reader, start=2):
        if None in row:
            raise ValueError(
                f"CSV row {row_number} has too many fields"
            )

        try:
            if any(
                row.get(column) is None
                for column in REQUIRED_CSV_COLUMNS
            ):
                raise ValueError("A required field is missing")

            timestamp = row["timestamp"].strip()
            parsed_timestamp = _parse_timestamp(timestamp)

            open_price = float(row["open"])
            high_price = float(row["high"])
            low_price = float(row["low"])
            close_price = float(row["close"])

            raw_volume = row.get("volume")
            volume = (
                float(raw_volume)
                if raw_volume and raw_volume.strip()
                else 0.0
            )

            candle = Candle(
                symbol=normalized_symbol,
                timeframe=normalized_timeframe,
                timestamp=parsed_timestamp.isoformat(),
                open=open_price,
                high=high_price,
                low=low_price,
                close=close_price,
                volume=volume,
            )

            candle.validate()
            candles.append(candle)

        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid CSV row {row_number}: {exc}"
            ) from exc

    if not candles:
        raise ValueError("CSV contains no candle records")

    return validate_candles(candles)


def load_candles_csv(path, symbol, timeframe):
    """Load historical candles from a UTF-8 CSV file."""

    file_path = Path(path)

    try:
        csv_text = file_path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(
            f"Could not read CSV file: {file_path}"
        ) from exc

    return parse_csv_candles(
        csv_text,
        symbol,
        timeframe,
    )
