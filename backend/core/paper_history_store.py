
"""
PLAYBOY EA - Persistent Paper Simulation History Store
Version: 1.0.0

Purpose:
    Persist completed historical paper simulation reports in SQLite.

Features:
    - Persistent simulation history.
    - Unique run identifiers.
    - Full JSON report storage.
    - Summary metadata for fast history listings.
    - Filtering by symbol and timeframe.
    - Pagination.
    - Individual report retrieval.
    - Transactional writes.
    - SQLite parameterised queries.

Database:
    Uses the same database file as HistoricalMarketStore.

Scope:
    Historical paper simulation only.
    No broker connectivity or real order execution.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import uuid

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from backend.core.historical_store import (
    DEFAULT_DATABASE_PATH,
)


ENGINE_NAME = "PLAYBOY EA Paper Simulation History Store"
ENGINE_VERSION = "1.0.0"

PAPER_HISTORY_SCHEMA_VERSION = 1

MAX_REPORT_SIZE_BYTES = 32 * 1024 * 1024

DEFAULT_PAGE_SIZE = 25
MAX_PAGE_SIZE = 100

SYMBOL_PATTERN = re.compile(
    r"^[A-Z0-9][A-Z0-9._-]{2,19}$"
)

RUN_ID_PATTERN = re.compile(
    r"^[a-f0-9]{32}$"
)

SUPPORTED_TIMEFRAMES = {
    "M1",
    "M5",
    "M15",
    "M30",
    "H1",
    "H4",
    "D1",
    "W1",
    "MN",
}


# ============================================================
# VALIDATION
# ============================================================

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


def _normalise_run_id(run_id: str) -> str:

    if not isinstance(run_id, str):
        raise ValueError("run_id must be text.")

    value = run_id.strip().lower()

    if not RUN_ID_PATTERN.fullmatch(value):
        raise ValueError("Invalid simulation run ID.")

    return value


def _finite_number(
    value: Any,
    name: str,
) -> float:

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
    ):
        raise ValueError(
            f"{name} must be a finite number."
        )

    number = float(value)

    if number != number or number in (
        float("inf"),
        float("-inf"),
    ):
        raise ValueError(
            f"{name} must be a finite number."
        )

    return number


def _non_negative_integer(
    value: Any,
    name: str,
) -> int:

    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
    ):
        raise ValueError(
            f"{name} must be a non-negative integer."
        )

    return value


# ============================================================
# REPORT VALIDATION
# ============================================================

def _validate_report(
    report: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Validate the minimum required report structure.

    Only completed paper simulations can be persisted.
    """

    if not isinstance(report, dict):
        raise ValueError(
            "Simulation report must be a dictionary."
        )

    if report.get("status") != "COMPLETED":
        raise ValueError(
            "Only completed simulations can be saved."
        )

    if report.get("scope") != "HISTORICAL_PAPER_SIMULATION_ONLY":
        raise ValueError(
            "Only historical paper simulation reports are accepted."
        )

    if report.get("live_execution_enabled") is not False:
        raise ValueError(
            "Report must explicitly identify live execution as disabled."
        )

    instrument = report.get("instrument")

    account = report.get("account")

    performance = report.get("performance")

    orders = report.get("orders")

    trades = report.get("trades")

    equity_curve = report.get("equity_curve")

    if not isinstance(instrument, dict):
        raise ValueError(
            "Report instrument metadata is missing."
        )

    if not isinstance(account, dict):
        raise ValueError(
            "Report account metadata is missing."
        )

    if not isinstance(performance, dict):
        raise ValueError(
            "Report performance metadata is missing."
        )

    if not isinstance(orders, list):
        raise ValueError(
            "Report order history is invalid."
        )

    if not isinstance(trades, list):
        raise ValueError(
            "Report trade history is invalid."
        )

    if not isinstance(equity_curve, list):
        raise ValueError(
            "Report equity curve is invalid."
        )

    symbol = _normalise_symbol(
        instrument.get("symbol")
    )

    timeframe = _normalise_timeframe(
        instrument.get("timeframe")
    )

    candle_count = _non_negative_integer(
        instrument.get("candle_count"),
        "candle_count",
    )

    order_count = _non_negative_integer(
        performance.get("total_orders"),
        "total_orders",
    )

    trade_count = _non_negative_integer(
        performance.get("total_trades"),
        "total_trades",
    )

    initial_equity = _finite_number(
        account.get("initial_equity"),
        "initial_equity",
    )

    final_equity = _finite_number(
        account.get("final_equity"),
        "final_equity",
    )

    net_pnl = _finite_number(
        account.get("net_pnl"),
        "net_pnl",
    )

    return_pct = _finite_number(
        account.get("total_return_pct"),
        "total_return_pct",
    )

    drawdown_pct = _finite_number(
        account.get("maximum_drawdown_pct"),
        "maximum_drawdown_pct",
    )

    if initial_equity <= 0:
        raise ValueError(
            "Initial simulated equity must be positive."
        )

    if candle_count < 2:
        raise ValueError(
            "Report must contain at least two candles."
        )

    first_timestamp = instrument.get(
        "first_timestamp"
    )

    last_timestamp = instrument.get(
        "last_timestamp"
    )

    if not isinstance(first_timestamp, str):
        raise ValueError(
            "First candle timestamp is missing."
        )

    if not isinstance(last_timestamp, str):
        raise ValueError(
            "Last candle timestamp is missing."
        )

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "candle_count": candle_count,
        "order_count": order_count,
        "trade_count": trade_count,
        "initial_equity": initial_equity,
        "final_equity": final_equity,
        "net_pnl": net_pnl,
        "return_pct": return_pct,
        "drawdown_pct": drawdown_pct,
        "first_timestamp": first_timestamp,
        "last_timestamp": last_timestamp,
    }


# ============================================================
# SQLITE STORE
# ============================================================

class PaperSimulationStore:
    """
    Persistent repository for completed paper simulation reports.

    The store shares the historical market database file but
    maintains independent tables and its own schema version.

    It does not modify candle records or the main database
    schema version.
    """

    def __init__(
        self,
        database_path: Optional[str | Path] = None,
    ):

        configured_path = (
            database_path
            or os.environ.get(
                "PLAYBOY_EA_DATABASE_PATH"
            )
            or DEFAULT_DATABASE_PATH
        )

        if str(configured_path) == ":memory:":
            raise ValueError(
                "Persistent paper history does not support "
                "in-memory databases."
            )

        self.database_path = Path(
            configured_path
        ).expanduser().resolve()

        if (
            self.database_path.exists()
            and not self.database_path.is_file()
        ):
            raise ValueError(
                "Database path must point to a file."
            )

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.initialise_database()

    # --------------------------------------------------------
    # CONNECTION
    # --------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:

        connection = sqlite3.connect(
            str(self.database_path),
            timeout=30.0,
        )

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA busy_timeout = 30000"
        )

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        return connection

    # --------------------------------------------------------
    # INITIALISATION
    # --------------------------------------------------------

    def initialise_database(self) -> None:
        """
        Create the paper history schema.

        A separate metadata table controls this component's
        schema version without changing historical candle storage.
        """

        connection = self._connect()

        try:

            connection.execute(
                "PRAGMA journal_mode = WAL"
            )

            with connection:

                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS
                    paper_simulation_metadata (

                        key TEXT PRIMARY KEY,

                        value TEXT NOT NULL
                    )
                    """
                )

                row = connection.execute(
                    """
                    SELECT value

                    FROM paper_simulation_metadata

                    WHERE key = ?
                    """,
                    ("schema_version",),
                ).fetchone()

                if row is not None:

                    current_version = int(
                        row["value"]
                    )

                    if (
                        current_version
                        > PAPER_HISTORY_SCHEMA_VERSION
                    ):
                        raise RuntimeError(
                            "Paper history database schema "
                            "is newer than this application."
                        )

                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS
                    paper_simulation_runs (

                        run_id TEXT PRIMARY KEY,

                        created_at TEXT NOT NULL,

                        symbol TEXT NOT NULL,

                        timeframe TEXT NOT NULL,

                        candle_count INTEGER NOT NULL,

                        order_count INTEGER NOT NULL,

                        trade_count INTEGER NOT NULL,

                        first_timestamp TEXT NOT NULL,

                        last_timestamp TEXT NOT NULL,

                        initial_equity REAL NOT NULL,

                        final_equity REAL NOT NULL,

                        net_pnl REAL NOT NULL,

                        return_pct REAL NOT NULL,

                        drawdown_pct REAL NOT NULL,

                        report_bytes INTEGER NOT NULL,

                        report_json TEXT NOT NULL
                    )
                    """
                )

                connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS
                    idx_paper_runs_created_at

                    ON paper_simulation_runs (
                        created_at DESC,
                        run_id DESC
                    )
                    """
                )

                connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS
                    idx_paper_runs_instrument

                    ON paper_simulation_runs (
                        symbol,
                        timeframe,
                        created_at DESC
                    )
                    """
                )

                connection.execute(
                    """
                    INSERT INTO paper_simulation_metadata (
                        key,
                        value
                    )

                    VALUES (?, ?)

                    ON CONFLICT(key)

                    DO UPDATE SET
                        value = excluded.value
                    """,
                    (
                        "schema_version",
                        str(PAPER_HISTORY_SCHEMA_VERSION),
                    ),
                )

        finally:
            connection.close()

    # ========================================================
    # SAVE SIMULATION
    # ========================================================

    def save_run(
        self,
        report: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Validate and persist a completed simulation report.

        Returns a unique run ID and summary metadata.

        The full report is stored as JSON. JSON NaN and infinity
        values are rejected rather than saved as non-standard JSON.
        """

        summary = _validate_report(report)

        try:

            report_json = json.dumps(
                report,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )

        except (
            TypeError,
            ValueError,
            OverflowError,
        ) as exc:

            raise ValueError(
                "Simulation report cannot be safely serialised."
            ) from exc

        report_bytes = len(
            report_json.encode("utf-8")
        )

        if report_bytes > MAX_REPORT_SIZE_BYTES:
            raise ValueError(
                "Simulation report exceeds the storage size limit."
            )

        run_id = uuid.uuid4().hex

        created_at = datetime.now(
            timezone.utc
        ).isoformat()

        connection = self._connect()

        try:

            with connection:

                connection.execute(
                    """
                    INSERT INTO paper_simulation_runs (

                        run_id,

                        created_at,

                        symbol,

                        timeframe,

                        candle_count,

                        order_count,

                        trade_count,

                        first_timestamp,

                        last_timestamp,

                        initial_equity,

                        final_equity,

                        net_pnl,

                        return_pct,

                        drawdown_pct,

                        report_bytes,

                        report_json

                    )

                    VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        run_id,
                        created_at,
                        summary["symbol"],
                        summary["timeframe"],
                        summary["candle_count"],
                        summary["order_count"],
                        summary["trade_count"],
                        summary["first_timestamp"],
                        summary["last_timestamp"],
                        summary["initial_equity"],
                        summary["final_equity"],
                        summary["net_pnl"],
                        summary["return_pct"],
                        summary["drawdown_pct"],
                        report_bytes,
                        report_json,
                    ),
                )

        finally:
            connection.close()

        return {
            "run_id": run_id,
            "created_at": created_at,
            "symbol": summary["symbol"],
            "timeframe": summary["timeframe"],
            "candle_count": summary["candle_count"],
            "order_count": summary["order_count"],
            "trade_count": summary["trade_count"],
            "report_bytes": report_bytes,
            "persisted": True,
        }

    # ========================================================
    # LIST SIMULATION HISTORY
    # ========================================================

    def list_runs(
        self,
        *,
        limit: int = DEFAULT_PAGE_SIZE,
        offset: int = 0,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Return paginated simulation history.

        Optional filters:
            symbol
            timeframe

        Reports are not loaded in this operation.
        """

        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= MAX_PAGE_SIZE
        ):
            raise ValueError(
                f"limit must be between 1 and {MAX_PAGE_SIZE}."
            )

        if (
            not isinstance(offset, int)
            or isinstance(offset, bool)
            or offset < 0
        ):
            raise ValueError(
                "offset must be a non-negative integer."
            )

        conditions = []
        parameters = []

        if symbol is not None:

            conditions.append("symbol = ?")

            parameters.append(
                _normalise_symbol(symbol)
            )

        if timeframe is not None:

            conditions.append("timeframe = ?")

            parameters.append(
                _normalise_timeframe(timeframe)
            )

        where_clause = (
            "WHERE " + " AND ".join(conditions)
            if conditions
            else ""
        )

        connection = self._connect()

        try:

            total_count = connection.execute(
                f"""
                SELECT COUNT(*)

                FROM paper_simulation_runs

                {where_clause}
                """,
                parameters,
            ).fetchone()[0]

            rows = connection.execute(
                f"""
                SELECT

                    run_id,

                    created_at,

                    symbol,

                    timeframe,

                    candle_count,

                    order_count,

                    trade_count,

                    first_timestamp,

                    last_timestamp,

                    initial_equity,

                    final_equity,

                    net_pnl,

                    return_pct,

                    drawdown_pct,

                    report_bytes

                FROM paper_simulation_runs

                {where_clause}

                ORDER BY
                    created_at DESC,
                    run_id DESC

                LIMIT ?
                OFFSET ?
                """,
                parameters + [
                    limit,
                    offset,
                ],
            ).fetchall()

            runs = [
                dict(row)
                for row in rows
            ]

            return {
                "status": "SUCCESS",
                "total_count": total_count,
                "limit": limit,
                "offset": offset,
                "returned_count": len(runs),
                "runs": runs,
            }

        finally:
            connection.close()

    # ========================================================
    # RETRIEVE ONE SIMULATION
    # ========================================================

    def get_run(
        self,
        run_id: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve one complete simulation report.

        Returns None when the run ID does not exist.
        """

        run_id = _normalise_run_id(
            run_id
        )

        connection = self._connect()

        try:

            row = connection.execute(
                """
                SELECT *

                FROM paper_simulation_runs

                WHERE run_id = ?

                LIMIT 1
                """,
                (run_id,),
            ).fetchone()

            if row is None:
                return None

            try:

                report = json.loads(
                    row["report_json"]
                )

            except (
                json.JSONDecodeError,
                TypeError,
            ) as exc:

                raise RuntimeError(
                    "Stored simulation report is corrupted."
                ) from exc

            return {

                "status": "SUCCESS",

                "history": {

                    "run_id": row["run_id"],

                    "created_at": row["created_at"],

                    "symbol": row["symbol"],

                    "timeframe": row["timeframe"],

                    "candle_count": row["candle_count"],

                    "order_count": row["order_count"],

                    "trade_count": row["trade_count"],

                    "report_bytes": row["report_bytes"],

                    "persisted": True,
                },

                "report": report,
            }

        finally:
            connection.close()


# ============================================================
# MODULE EXPORTS
# ============================================================

__all__ = [
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "PAPER_HISTORY_SCHEMA_VERSION",
    "MAX_REPORT_SIZE_BYTES",
    "PaperSimulationStore",
]
