
"""
PLAYBOY EA - Historical Market Data Store
Version: 1.0.0

Persistent SQLite storage for historical OHLCV candles.

Scope:
    Historical research and offline simulation only.
    No live market execution or broker connectivity.
"""

from __future__ import annotations

import os
import re
import sqlite3

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from .market_data import (
    Candle,
    SUPPORTED_TIMEFRAMES,
    validate_candles,
)


ENGINE_NAME = "PLAYBOY EA Historical Market Data Store"
ENGINE_VERSION = "1.0.0"
DATABASE_SCHEMA_VERSION = 1

MAX_CANDLES_PER_IMPORT = 250_000
MAX_CANDLES_PER_FETCH = 250_000

SYMBOL_PATTERN = re.compile(
    r"^[A-Z0-9][A-Z0-9._-]{2,19}$"
)

DEFAULT_DATABASE_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "playboy_ea.sqlite3"
)


# =========================================================
# VALIDATION AND NORMALISATION
# =========================================================

def _normalise_symbol(symbol: str) -> str:

    if not isinstance(symbol, str):
        raise ValueError("Symbol must be text.")

    value = symbol.strip().upper()

    if not SYMBOL_PATTERN.fullmatch(value):
        raise ValueError("Invalid instrument symbol.")

    return value


def _normalise_timeframe(timeframe: str) -> str:

    if not isinstance(timeframe, str):
        raise ValueError("Timeframe must be text.")

    value = timeframe.strip().upper()

    if value not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"Unsupported timeframe: {value}."
        )

    return value


def _normalise_timestamp(value: str) -> str:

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
            "Timestamp must be valid ISO-8601."
        ) from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            "Timestamp must include timezone information."
        )

    return parsed.astimezone(timezone.utc).isoformat()


def _normalise_candles(
    candles: Sequence[Candle],
) -> list[Candle]:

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

    if len(data) > MAX_CANDLES_PER_IMPORT:
        raise ValueError(
            "Import exceeds the maximum candle limit."
        )

    normalised = []

    for candle in data:

        if not isinstance(candle, Candle):
            raise ValueError(
                "Every record must be a Candle object."
            )

        normalised.append(
            Candle(
                symbol=_normalise_symbol(candle.symbol),
                timeframe=_normalise_timeframe(
                    candle.timeframe
                ),
                timestamp=_normalise_timestamp(
                    candle.timestamp
                ),
                open=candle.open,
                high=candle.high,
                low=candle.low,
                close=candle.close,
                volume=candle.volume,
            )
        )

    validate_candles(normalised)

    return normalised


def _validate_source(source: str) -> str:

    if not isinstance(source, str):
        raise ValueError("Source must be text.")

    value = source.strip()

    if not value or len(value) > 80:
        raise ValueError(
            "Source must contain between 1 and 80 characters."
        )

    return value


def _validate_limit(limit: Optional[int]) -> Optional[int]:

    if limit is None:
        return None

    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("Limit must be an integer.")

    if not 1 <= limit <= MAX_CANDLES_PER_FETCH:
        raise ValueError(
            "Fetch limit is outside the permitted range."
        )

    return limit


# =========================================================
# DATABASE
# =========================================================

class HistoricalMarketStore:
    """
    SQLite repository for historical market candles.

    Each operation uses its own database connection.
    Write operations are transactional.
    """

    def __init__(
        self,
        database_path: Optional[str | Path] = None,
    ):

        configured_path = (
            database_path
            or os.environ.get("PLAYBOY_EA_DATABASE_PATH")
            or DEFAULT_DATABASE_PATH
        )

        if str(configured_path) == ":memory:":
            raise ValueError(
                "In-memory databases are not supported by "
                "this persistent store."
            )

        self.database_path = Path(
            configured_path
        ).expanduser().resolve()

        if self.database_path.exists() and not self.database_path.is_file():
            raise ValueError(
                "Database path must point to a file."
            )

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.initialise_database()

    def _connect(self) -> sqlite3.Connection:

        connection = sqlite3.connect(
            str(self.database_path),
            timeout=30.0,
        )

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        connection.execute(
            "PRAGMA busy_timeout = 30000"
        )

        return connection

    def initialise_database(self) -> None:
        """
        Create the storage schema when it does not exist.
        Refuse to open a database with a newer schema version.
        """

        connection = self._connect()

        try:

            current_version = connection.execute(
                "PRAGMA user_version"
            ).fetchone()[0]

            if current_version > DATABASE_SCHEMA_VERSION:
                raise RuntimeError(
                    "Database schema is newer than this application."
                )

            connection.execute(
                "PRAGMA journal_mode = WAL"
            )

            with connection:

                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS candles (

                        symbol TEXT NOT NULL,

                        timeframe TEXT NOT NULL,

                        timestamp TEXT NOT NULL,

                        open REAL NOT NULL,

                        high REAL NOT NULL,

                        low REAL NOT NULL,

                        close REAL NOT NULL,

                        volume REAL NOT NULL DEFAULT 0,

                        source TEXT NOT NULL,

                        created_at TEXT NOT NULL,

                        updated_at TEXT NOT NULL,

                        PRIMARY KEY (
                            symbol,
                            timeframe,
                            timestamp
                        )
                    );

                    CREATE INDEX IF NOT EXISTS
                    idx_candles_timestamp

                    ON candles (
                        symbol,
                        timeframe,
                        timestamp
                    );


                    CREATE TABLE IF NOT EXISTS import_batches (

                        id INTEGER PRIMARY KEY AUTOINCREMENT,

                        symbol TEXT NOT NULL,

                        timeframe TEXT NOT NULL,

                        source TEXT NOT NULL,

                        rows_received INTEGER NOT NULL,

                        first_timestamp TEXT NOT NULL,

                        last_timestamp TEXT NOT NULL,

                        imported_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS
                    idx_import_batches_dataset

                    ON import_batches (
                        symbol,
                        timeframe,
                        imported_at
                    );
                    """
                )

                connection.execute(
                    f"PRAGMA user_version = {DATABASE_SCHEMA_VERSION}"
                )

        finally:
            connection.close()

    # =====================================================
    # SAVE HISTORICAL DATA
    # =====================================================

    def save_candles(
        self,
        candles: Sequence[Candle],
        source: str = "CLIENT_IMPORT",
    ) -> dict:
        """
        Insert or update historical candles.

        The unique key is:
            symbol + timeframe + timestamp

        Re-importing a candle updates its OHLCV values
        without creating a duplicate record.
        """

        data = _normalise_candles(candles)
        source = _validate_source(source)

        first = data[0]
        last = data[-1]

        now = datetime.now(
            timezone.utc
        ).isoformat()

        records = [
            (
                candle.symbol,
                candle.timeframe,
                candle.timestamp,
                candle.open,
                candle.high,
                candle.low,
                candle.close,
                candle.volume,
                source,
                now,
                now,
            )
            for candle in data
        ]

        connection = self._connect()

        try:

            with connection:

                connection.executemany(
                    """
                    INSERT INTO candles (

                        symbol,
                        timeframe,
                        timestamp,
                        open,
                        high,
                        low,
                        close,
                        volume,
                        source,
                        created_at,
                        updated_at

                    )

                    VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )

                    ON CONFLICT (
                        symbol,
                        timeframe,
                        timestamp
                    )

                    DO UPDATE SET

                        open = excluded.open,

                        high = excluded.high,

                        low = excluded.low,

                        close = excluded.close,

                        volume = excluded.volume,

                        source = excluded.source,

                        updated_at = excluded.updated_at
                    """,
                    records,
                )

                batch_cursor = connection.execute(
                    """
                    INSERT INTO import_batches (

                        symbol,
                        timeframe,
                        source,
                        rows_received,
                        first_timestamp,
                        last_timestamp,
                        imported_at

                    )

                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        first.symbol,
                        first.timeframe,
                        source,
                        len(data),
                        first.timestamp,
                        last.timestamp,
                        now,
                    ),
                )

                total_rows = connection.execute(
                    """
                    SELECT COUNT(*)

                    FROM candles

                    WHERE symbol = ?
                    AND timeframe = ?
                    """,
                    (
                        first.symbol,
                        first.timeframe,
                    ),
                ).fetchone()[0]

                import_id = batch_cursor.lastrowid

            return {
                "status": "SAVED",
                "import_id": import_id,
                "symbol": first.symbol,
                "timeframe": first.timeframe,
                "rows_received": len(data),
                "rows_upserted": len(data),
                "total_dataset_rows": total_rows,
                "first_timestamp": first.timestamp,
                "last_timestamp": last.timestamp,
                "source": source,
            }

        finally:
            connection.close()

    # =====================================================
    # FETCH HISTORICAL DATA
    # =====================================================

    def fetch_candles(
        self,
        symbol: str,
        timeframe: str,
        start_timestamp: Optional[str] = None,
        end_timestamp: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list[Candle]:
        """
        Retrieve one chronological historical dataset.

        Optional timestamp boundaries are inclusive.
        Results are always returned oldest to newest.
        """

        symbol = _normalise_symbol(symbol)
        timeframe = _normalise_timeframe(timeframe)

        limit = _validate_limit(limit)

        start = (
            _normalise_timestamp(start_timestamp)
            if start_timestamp is not None
            else None
        )

        end = (
            _normalise_timestamp(end_timestamp)
            if end_timestamp is not None
            else None
        )

        if start and end and start > end:
            raise ValueError(
                "Start timestamp cannot be later than end timestamp."
            )

        conditions = [
            "symbol = ?",
            "timeframe = ?",
        ]

        parameters = [
            symbol,
            timeframe,
        ]

        if start is not None:
            conditions.append("timestamp >= ?")
            parameters.append(start)

        if end is not None:
            conditions.append("timestamp <= ?")
            parameters.append(end)

        query = f"""
            SELECT
                symbol,
                timeframe,
                timestamp,
                open,
                high,
                low,
                close,
                volume

            FROM candles

            WHERE {" AND ".join(conditions)}

            ORDER BY timestamp ASC
        """

        if limit is not None:
            query += " LIMIT ?"
            parameters.append(limit)

        connection = self._connect()

        try:

            rows = connection.execute(
                query,
                parameters,
            ).fetchall()

            result = [
                Candle(
                    symbol=row["symbol"],
                    timeframe=row["timeframe"],
                    timestamp=row["timestamp"],
                    open=row["open"],
                    high=row["high"],
                    low=row["low"],
                    close=row["close"],
                    volume=row["volume"],
                )
                for row in rows
            ]

            if result:
                validate_candles(result)

            return result

        finally:
            connection.close()

    # =====================================================
    # DATASET SUMMARY
    # =====================================================

    def get_dataset_summary(
        self,
        symbol: str,
        timeframe: str,
    ) -> Optional[dict]:
        """
        Return metadata for one stored dataset.
        Return None when the dataset does not exist.
        """

        symbol = _normalise_symbol(symbol)
        timeframe = _normalise_timeframe(timeframe)

        connection = self._connect()

        try:

            row = connection.execute(
                """
                SELECT

                    symbol,

                    timeframe,

                    COUNT(*) AS candle_count,

                    MIN(timestamp) AS first_timestamp,

                    MAX(timestamp) AS last_timestamp,

                    MIN(low) AS minimum_price,

                    MAX(high) AS maximum_price

                FROM candles

                WHERE symbol = ?
                AND timeframe = ?

                GROUP BY symbol, timeframe
                """,
                (
                    symbol,
                    timeframe,
                ),
            ).fetchone()

            if row is None:
                return None

            return {
                "symbol": row["symbol"],
                "timeframe": row["timeframe"],
                "candle_count": row["candle_count"],
                "first_timestamp": row["first_timestamp"],
                "last_timestamp": row["last_timestamp"],
                "minimum_price": row["minimum_price"],
                "maximum_price": row["maximum_price"],
            }

        finally:
            connection.close()

    # =====================================================
    # DATASET CATALOGUE
    # =====================================================

    def list_datasets(self) -> list[dict]:
        """
        List all stored instrument/timeframe combinations.
        """

        connection = self._connect()

        try:

            rows = connection.execute(
                """
                SELECT

                    symbol,

                    timeframe,

                    COUNT(*) AS candle_count,

                    MIN(timestamp) AS first_timestamp,

                    MAX(timestamp) AS last_timestamp

                FROM candles

                GROUP BY symbol, timeframe

                ORDER BY symbol ASC, timeframe ASC
                """
            ).fetchall()

            return [
                {
                    "symbol": row["symbol"],
                    "timeframe": row["timeframe"],
                    "candle_count": row["candle_count"],
                    "first_timestamp": row["first_timestamp"],
                    "last_timestamp": row["last_timestamp"],
                }
                for row in rows
            ]

        finally:
            connection.close()


# =========================================================
# MODULE EXPORTS
# =========================================================

__all__ = [
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "DATABASE_SCHEMA_VERSION",
    "HistoricalMarketStore",
]
