"""
PLAYBOY EA - Historical Performance Analytics API
Version: 1.0.1

Descriptive analytics for completed historical paper simulations.
No broker connectivity, live market feed, or real-money execution.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from typing import List

from fastapi import APIRouter, HTTPException, Query

from backend.core.performance_analytics import (
    ENGINE_NAME as ANALYTICS_ENGINE_NAME,
    ENGINE_VERSION as ANALYTICS_ENGINE_VERSION,
    MAX_COMPARISON_REPORTS,
    analyse_simulation_performance,
    compare_simulation_performance,
)

from backend.paper_api import get_history_store


API_NAME = "PLAYBOY EA Historical Performance Analytics API"
API_VERSION = "1.0.1"

RUN_ID_PATTERN = re.compile(r"^[a-fA-F0-9]{32}$")

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/paper/analytics",
    tags=["Historical Performance Analytics"],
)


def _normalise_run_id(run_id: str) -> str:
    if not isinstance(run_id, str):
        raise HTTPException(
            status_code=422,
            detail="A valid simulation run ID is required.",
        )

    value = run_id.strip()

    if not RUN_ID_PATTERN.fullmatch(value):
        raise HTTPException(
            status_code=422,
            detail=(
                "run_id must be a 32-character "
                "hexadecimal simulation ID."
            ),
        )

    return value.lower()


def _load_saved_run(run_id: str) -> dict:
    try:
        result = get_history_store().get_run(run_id)

    except HTTPException:
        raise

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail="The supplied simulation ID is invalid.",
        ) from exc

    except (
        OSError,
        sqlite3.Error,
        RuntimeError,
    ) as exc:
        logger.exception(
            "Could not load saved simulation for analytics."
        )

        raise HTTPException(
            status_code=503,
            detail="Simulation history is temporarily unavailable.",
        ) from exc

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Simulation run was not found.",
        )

    if (
        not isinstance(result, dict)
        or result.get("status") != "SUCCESS"
        or not isinstance(result.get("report"), dict)
        or not isinstance(result.get("history"), dict)
    ):
        logger.error(
            "History store returned an invalid saved-run record."
        )

        raise HTTPException(
            status_code=500,
            detail="The stored simulation record is invalid.",
        )

    return result


def _analyse_saved_record(saved_record: dict) -> dict:
    try:
        return analyse_simulation_performance(saved_record)

    except (ValueError, TypeError, KeyError) as exc:
        logger.exception(
            "Saved simulation failed analytics validation."
        )

        raise HTTPException(
            status_code=422,
            detail=(
                "The saved simulation does not satisfy "
                "the performance analytics requirements."
            ),
        ) from exc


# ============================================================
# CAPABILITIES
# ============================================================

@router.get("/capabilities")
def analytics_capabilities() -> dict:
    return {
        "api": API_NAME,
        "api_version": API_VERSION,
        "engine": ANALYTICS_ENGINE_NAME,
        "engine_version": ANALYTICS_ENGINE_VERSION,
        "status": "AVAILABLE",
        "scope": "HISTORICAL_PAPER_ANALYTICS_ONLY",
        "endpoints": {
            "capabilities": (
                "GET /api/paper/analytics/capabilities"
            ),
            "single_run": (
                "GET /api/paper/analytics/{run_id}"
            ),
            "compare_runs": (
                "GET /api/paper/analytics/compare"
            ),
        },
        "features": [
            "historical_trade_statistics",
            "win_and_loss_rates",
            "profit_factor",
            "trade_expectancy",
            "average_win_and_loss",
            "long_and_short_breakdown",
            "exit_reason_breakdown",
            "trade_holding_period_statistics",
            "monthly_equity_returns",
            "yearly_equity_returns",
            "drawdown_episodes",
            "historical_risk_metrics",
            "order_execution_summary",
            "saved_simulation_comparison",
        ],
        "comparison_limit": MAX_COMPARISON_REPORTS,
        "limitations": [
            "Descriptive historical analysis only.",
            "No future performance prediction.",
            "No investment recommendations.",
            "No automatic strategy ranking.",
            "No broker connectivity.",
            "No live order execution.",
        ],
        "live_execution_enabled": False,
        "broker_connected": False,
    }


# ============================================================
# COMPARE SAVED SIMULATIONS
# IMPORTANT: This static route must precede /{run_id}.
# ============================================================

@router.get("/compare")
def compare_saved_simulations(
    run_ids: List[str] = Query(
        ...,
        min_items=2,
        max_items=MAX_COMPARISON_REPORTS,
        description=(
            "Repeat run_ids to compare multiple saved simulations."
        ),
    ),
) -> dict:

    if not 2 <= len(run_ids) <= MAX_COMPARISON_REPORTS:
        raise HTTPException(
            status_code=422,
            detail=(
                "Comparison requires between 2 and "
                f"{MAX_COMPARISON_REPORTS} simulation IDs."
            ),
        )

    normalised_ids = [
        _normalise_run_id(run_id)
        for run_id in run_ids
    ]

    if len(set(normalised_ids)) != len(normalised_ids):
        raise HTTPException(
            status_code=422,
            detail="Duplicate simulation IDs are not allowed.",
        )

    saved_records = [
        _load_saved_run(run_id)
        for run_id in normalised_ids
    ]

    try:
        comparison = compare_simulation_performance(
            saved_records
        )

    except (ValueError, TypeError, KeyError) as exc:
        logger.exception(
            "Saved simulations failed comparison validation."
        )

        raise HTTPException(
            status_code=422,
            detail=(
                "One or more saved simulations do not "
                "satisfy the comparison requirements."
            ),
        ) from exc

    return {
        "status": "SUCCESS",
        "api": API_NAME,
        "api_version": API_VERSION,
        "selected_run_ids": normalised_ids,
        "comparison": comparison,
        "live_execution_enabled": False,
        "broker_connected": False,
    }


# ============================================================
# ANALYSE ONE SAVED SIMULATION
# Keep this dynamic route after the static routes.
# ============================================================

@router.get("/{run_id}")
def analyse_saved_simulation(run_id: str) -> dict:

    normalised_id = _normalise_run_id(run_id)

    saved_record = _load_saved_run(normalised_id)

    analytics = _analyse_saved_record(saved_record)

    return {
        "status": "SUCCESS",
        "api": API_NAME,
        "api_version": API_VERSION,
        "history": saved_record["history"],
        "analytics": analytics,
        "live_execution_enabled": False,
        "broker_connected": False,
    }


__all__ = [
    "router",
    "API_NAME",
    "API_VERSION",
    "analytics_capabilities",
    "compare_saved_simulations",
    "analyse_saved_simulation",
]