"""
PLAYBOY EA - Historical Strategy Evaluation Engine
Version: 1.0.0

Evaluates externally supplied historical exposure events on
chronological walk-forward test windows.

Uses:
    - Historical walk-forward partitioning.
    - Existing historical backtesting engine.
    - Transaction-cost assumptions.
    - Fold-level and pooled trade statistics.
    - Out-of-sample event accounting.

Important:
    This engine does not generate strategy signals.
    Exposure events must be calculated externally using
    information available at the relevant historical timestamp.

    Training and validation windows are not backtested here.
    Only the non-overlapping test windows are evaluated.

Scope:
    Offline historical research only.
    No broker connections or live order execution.
"""

from __future__ import annotations

from math import isfinite
from statistics import mean, median
from typing import Any, Dict, List, Mapping, Sequence

from backend.core.backtesting import (
    ENGINE_NAME as BACKTEST_ENGINE_NAME,
    ENGINE_VERSION as BACKTEST_ENGINE_VERSION,
    BacktestConfig,
    ExposureEvent,
    run_backtest,
)

from backend.core.market_data import Candle

from backend.core.walk_forward import (
    ENGINE_NAME as WALK_FORWARD_ENGINE_NAME,
    ENGINE_VERSION as WALK_FORWARD_ENGINE_VERSION,
    WalkForwardConfig,
    generate_walk_forward_validation,
)


# ============================================================
# ENGINE CONFIGURATION
# ============================================================

ENGINE_NAME = "PLAYBOY EA Historical Strategy Evaluation Engine"
ENGINE_VERSION = "1.0.0"

MAX_WALK_FORWARD_FOLDS = 1_000

MAX_EVALUATION_CANDLES = 100_000


# ============================================================
# NUMERIC VALIDATION
# ============================================================

def _finite_number(
    value: Any,
    name: str,
) -> float:

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
    ):
        raise ValueError(
            f"{name} must be a finite number."
        )

    return float(value)


def _optional_number(
    value: Any,
    name: str,
):
    if value is None:
        return None

    return _finite_number(value, name)


# ============================================================
# EXPOSURE EVENT VALIDATION
# ============================================================

def _normalise_events(
    events: Sequence[ExposureEvent],
    candle_count: int,
) -> Dict[int, ExposureEvent]:
    """
    Validate externally supplied exposure events.

    Each event:
        signal_index:
            Full historical candle index at which the decision
            is considered known.

        target_position:
            1  = hypothetical long exposure
            0  = flat exposure
            -1 = hypothetical short exposure.

    An event is eligible for evaluation only when its signal
    candle belongs to a walk-forward testing window and a
    following candle exists inside that same testing window.
    """

    if isinstance(events, (str, bytes)):
        raise ValueError(
            "events must be a sequence of ExposureEvent objects."
        )

    if not isinstance(events, Sequence):
        raise ValueError(
            "events must be a sequence."
        )

    indexed = {}

    for position, event in enumerate(events):

        if not isinstance(event, ExposureEvent):
            raise ValueError(
                f"Event {position} must be an ExposureEvent."
            )

        signal_index = event.signal_index
        target_position = event.target_position

        if (
            isinstance(signal_index, bool)
            or not isinstance(signal_index, int)
        ):
            raise ValueError(
                f"Event {position} has an invalid signal_index."
            )

        if not 0 <= signal_index < candle_count - 1:
            raise ValueError(
                f"Event {position} must reference a candle "
                "with a following historical candle."
            )

        if (
            isinstance(target_position, bool)
            or not isinstance(target_position, int)
            or target_position not in (-1, 0, 1)
        ):
            raise ValueError(
                f"Event {position} has an invalid target_position."
            )

        if signal_index in indexed:
            raise ValueError(
                "Only one exposure event is allowed per candle index."
            )

        indexed[signal_index] = event

    return indexed


# ============================================================
# TRADE STATISTICS
# ============================================================

def _trade_statistics(
    trades: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Calculate pooled statistics from completed test-fold trades."""

    pnls = []
    returns = []

    winning_trades = 0
    losing_trades = 0
    break_even_trades = 0

    for position, trade in enumerate(trades):

        if not isinstance(trade, Mapping):
            raise ValueError(
                f"Trade {position} must be a mapping."
            )

        pnl = _finite_number(
            trade.get("net_pnl"),
            f"trades[{position}].net_pnl",
        )

        pnls.append(pnl)

        if pnl > 0:
            winning_trades += 1

        elif pnl < 0:
            losing_trades += 1

        else:
            break_even_trades += 1

        trade_return = _optional_number(
            trade.get("net_return_on_entry_notional_pct"),
            f"trades[{position}].net_return_on_entry_notional_pct",
        )

        if trade_return is not None:
            returns.append(trade_return)

    total_trades = len(pnls)

    gross_profit = sum(
        value for value in pnls
        if value > 0
    )

    gross_loss = abs(
        sum(
            value for value in pnls
            if value < 0
        )
    )

    if total_trades == 0:
        profit_factor = None
        profit_factor_status = "NO_TRADES"

    elif gross_loss == 0:
        profit_factor = None
        profit_factor_status = "NO_LOSING_TRADES"

    else:
        profit_factor = gross_profit / gross_loss
        profit_factor_status = "DEFINED"

    return {
        "trade_count": total_trades,

        "winning_trades": winning_trades,

        "losing_trades": losing_trades,

        "break_even_trades": break_even_trades,

        "win_rate_pct": (
            winning_trades / total_trades * 100.0
            if total_trades else None
        ),

        "loss_rate_pct": (
            losing_trades / total_trades * 100.0
            if total_trades else None
        ),

        "net_pnl": sum(pnls),

        "gross_profit": gross_profit,

        "gross_loss": gross_loss,

        "profit_factor": profit_factor,

        "profit_factor_status": profit_factor_status,

        "expectancy_net_pnl_per_trade": (
            mean(pnls) if pnls else None
        ),

        "median_net_pnl_per_trade": (
            median(pnls) if pnls else None
        ),

        "trade_return_distribution": {
            "count": len(returns),

            "mean": mean(returns) if returns else None,

            "median": median(returns) if returns else None,

            "minimum": min(returns) if returns else None,

            "maximum": max(returns) if returns else None,
        },
    }


# ============================================================
# FOLD STATISTICS
# ============================================================

def _fold_statistics(
    backtest_report: Mapping[str, Any],
) -> Dict[str, Any]:

    if not isinstance(backtest_report, Mapping):
        raise ValueError(
            "Backtest engine returned an invalid report."
        )

    if backtest_report.get("status") != "COMPLETED":
        raise ValueError(
            "Backtest engine did not complete the fold."
        )

    summary = backtest_report.get("summary", {})
    performance = backtest_report.get("performance", {})

    if not isinstance(summary, Mapping):
        raise ValueError(
            "Backtest summary is invalid."
        )

    if not isinstance(performance, Mapping):
        raise ValueError(
            "Backtest performance report is invalid."
        )

    return {
        "initial_equity": _finite_number(
            summary.get("initial_equity"),
            "fold.initial_equity",
        ),

        "final_equity": _finite_number(
            summary.get("final_equity"),
            "fold.final_equity",
        ),

        "net_pnl": _finite_number(
            summary.get("total_net_pnl"),
            "fold.total_net_pnl",
        ),

        "total_return_pct": _finite_number(
            performance.get("total_return_pct"),
            "fold.total_return_pct",
        ),

        "maximum_drawdown_pct": _finite_number(
            performance.get("maximum_drawdown_pct"),
            "fold.maximum_drawdown_pct",
        ),

        "trade_count": len(
            backtest_report.get("trades", [])
        ),

        "win_rate_pct": _optional_number(
            performance.get("win_rate_pct"),
            "fold.win_rate_pct",
        ),

        "profit_factor": _optional_number(
            performance.get("net_profit_factor"),
            "fold.net_profit_factor",
        ),
    }


# ============================================================
# MAIN STRATEGY EVALUATION ENGINE
# ============================================================

def evaluate_walk_forward_strategy(
    candles: Sequence[Candle],
    events: Sequence[ExposureEvent],
    walk_forward_config: WalkForwardConfig,
    backtest_config: BacktestConfig | None = None,
) -> Dict[str, Any]:
    """
    Evaluate externally generated historical exposure events.

    Process:
        1. Validate historical candles and exposure events.
        2. Create chronological walk-forward folds.
        3. Identify events belonging to each test window.
        4. Convert full-data indexes to fold-local indexes.
        5. Backtest each test window independently.
        6. Aggregate test-fold and trade-level statistics.

    Each test fold starts with a fresh virtual account using
    the same BacktestConfig.

    No position is carried between folds.

    The resulting aggregate PnL is the sum of independent
    fold outcomes, not a compounded single-account result.
    """

    if isinstance(candles, (str, bytes)):
        raise ValueError(
            "candles must be a sequence of Candle objects."
        )

    if not isinstance(candles, Sequence):
        raise ValueError(
            "candles must be a sequence."
        )

    data = list(candles)

    if len(data) < 2:
        raise ValueError(
            "At least two historical candles are required."
        )

    if len(data) > MAX_EVALUATION_CANDLES:
        raise ValueError(
            f"Evaluation cannot exceed "
            f"{MAX_EVALUATION_CANDLES} candles."
        )

    if backtest_config is None:
        backtest_config = BacktestConfig()

    indexed_events = _normalise_events(
        events=events,
        candle_count=len(data),
    )

    # --------------------------------------------------------
    # Create chronological walk-forward partitions.
    # --------------------------------------------------------

    partition_report = generate_walk_forward_validation(
        candles=data,
        config=walk_forward_config,
    )

    folds = partition_report.get("folds")

    if not isinstance(folds, list):
        raise ValueError(
            "Walk-forward engine returned an invalid fold list."
        )

    if len(folds) > MAX_WALK_FORWARD_FOLDS:
        raise ValueError(
            f"Evaluation cannot exceed "
            f"{MAX_WALK_FORWARD_FOLDS} folds."
        )

    symbol = data[0].symbol.strip().upper()
    timeframe = data[0].timeframe.strip().upper()

    if not folds:

        return {
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,

            "status": "INSUFFICIENT_HISTORY",

            "scope": "HISTORICAL_WALK_FORWARD_EVALUATION_ONLY",

            "instrument": {
                "symbol": symbol,
                "timeframe": timeframe,
                "historical_candle_count": len(data),
            },

            "summary": {
                "fold_count": 0,
                "completed_fold_count": 0,
                "total_test_candles": 0,
                "total_evaluated_events": 0,
                "total_test_trades": 0,
            },

            "folds": [],

            "limitations": [
                "Insufficient history for the selected walk-forward configuration.",
                "No future performance prediction is provided.",
                "No broker connection or live execution is available.",
            ],

            "live_execution_enabled": False,
            "broker_connected": False,
        }

    if not partition_report.get("integrity", {}).get(
        "test_windows_non_overlapping",
        False,
    ):
        raise ValueError(
            "Walk-forward test windows must not overlap."
        )

    # --------------------------------------------------------
    # Evaluate test windows independently.
    # --------------------------------------------------------

    fold_reports = []
    all_test_trades = []

    evaluated_event_indices = set()
    excluded_final_boundary_events = set()

    total_test_candles = 0
    total_test_events = 0

    for fold in folds:

        fold_number = fold.get("fold")

        testing = fold.get("testing")

        integrity = fold.get("integrity")

        if not isinstance(testing, Mapping):
            raise ValueError(
                "Walk-forward testing window is invalid."
            )

        if not isinstance(integrity, Mapping):
            raise ValueError(
                "Walk-forward integrity report is invalid."
            )

        if not integrity.get("chronological_order_valid", False):
            raise ValueError(
                "A walk-forward fold failed chronological validation."
            )

        start_index = testing.get("start_index")
        end_index = testing.get("end_index_exclusive")

        if (
            isinstance(start_index, bool)
            or not isinstance(start_index, int)
            or isinstance(end_index, bool)
            or not isinstance(end_index, int)
            or not 0 <= start_index < end_index <= len(data)
        ):
            raise ValueError(
                "Walk-forward testing boundaries are invalid."
            )

        test_candles = testing.get("candles")

        if not isinstance(test_candles, list) or not test_candles:
            raise ValueError(
                "Walk-forward test window contains no candles."
            )

        if len(test_candles) != end_index - start_index:
            raise ValueError(
                "Test-window candle count does not match its indexes."
            )

        total_test_candles += len(test_candles)

        local_events = []

        boundary_events = 0

        for global_index, event in indexed_events.items():

            if not start_index <= global_index < end_index:
                continue

            if global_index == end_index - 1:
                boundary_events += 1

                excluded_final_boundary_events.add(
                    global_index
                )

                continue

            local_index = global_index - start_index

            local_events.append(
                ExposureEvent(
                    signal_index=local_index,
                    target_position=event.target_position,
                )
            )

            evaluated_event_indices.add(global_index)

        total_test_events += len(local_events)

        # Each fold starts from the configured initial equity.
        # Events are applied only inside the relevant test window.
        backtest_report = run_backtest(
            candles=test_candles,
            events=local_events,
            config=backtest_config,
        )

        fold_metrics = _fold_statistics(
            backtest_report
        )

        fold_trades = backtest_report.get("trades", [])

        if not isinstance(fold_trades, list):
            raise ValueError(
                "Backtest returned an invalid trade list."
            )

        all_test_trades.extend(fold_trades)

        first_timestamp = testing.get("first_timestamp")
        last_timestamp = testing.get("last_timestamp")

        fold_reports.append({
            "fold": fold_number,

            "test_window": {
                "start_index": start_index,
                "end_index_exclusive": end_index,
                "candle_count": len(test_candles),
                "first_timestamp": first_timestamp,
                "last_timestamp": last_timestamp,
            },

            "event_accounting": {
                "eligible_events": len(local_events),
                "events_without_following_test_candle": (
                    boundary_events
                ),
            },

            "performance": fold_metrics,

            "simulation_costs": backtest_report.get(
                "costs",
                {},
            ),
        })

    # --------------------------------------------------------
    # Aggregate independent fold outcomes.
    # --------------------------------------------------------

    fold_returns = [
        fold["performance"]["total_return_pct"]
        for fold in fold_reports
    ]

    fold_pnls = [
        fold["performance"]["net_pnl"]
        for fold in fold_reports
    ]

    fold_drawdowns = [
        fold["performance"]["maximum_drawdown_pct"]
        for fold in fold_reports
    ]

    positive_folds = sum(
        value > 0
        for value in fold_returns
    )

    negative_folds = sum(
        value < 0
        for value in fold_returns
    )

    flat_folds = sum(
        value == 0
        for value in fold_returns
    )

    total_fold_count = len(fold_reports)

    pooled_trade_statistics = _trade_statistics(
        all_test_trades
    )

    excluded_events = (
        len(indexed_events)
        - len(evaluated_event_indices)
    )

    evaluated_events = len(
        evaluated_event_indices
    )

    if (
        evaluated_events
        + excluded_events
        != len(indexed_events)
    ):
        raise ValueError(
            "Exposure event accounting failed reconciliation."
        )

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,

        "status": "COMPLETED",

        "scope": "HISTORICAL_WALK_FORWARD_EVALUATION_ONLY",

        "instrument": {
            "symbol": symbol,
            "timeframe": timeframe,
            "historical_candle_count": len(data),
            "first_timestamp": data[0].timestamp,
            "last_timestamp": data[-1].timestamp,
        },

        "engines": {
            "backtesting": {
                "name": BACKTEST_ENGINE_NAME,
                "version": BACKTEST_ENGINE_VERSION,
            },

            "walk_forward": {
                "name": WALK_FORWARD_ENGINE_NAME,
                "version": WALK_FORWARD_ENGINE_VERSION,
            },
        },

        "summary": {
            "fold_count": total_fold_count,

            "completed_fold_count": total_fold_count,

            "total_test_candles": total_test_candles,

            "total_exposure_events_supplied": len(
                indexed_events
            ),

            "total_evaluated_events": evaluated_events,

            "excluded_events_outside_test_windows": (
                excluded_events
                - len(excluded_final_boundary_events)
            ),

            "excluded_events_without_following_test_candle": (
                len(excluded_final_boundary_events)
            ),

            "total_test_trades": len(all_test_trades),

            "sum_of_independent_fold_net_pnl": sum(
                fold_pnls
            ),

            "mean_fold_return_pct": mean(
                fold_returns
            ),

            "median_fold_return_pct": median(
                fold_returns
            ),

            "best_fold_return_pct": max(
                fold_returns
            ),

            "worst_fold_return_pct": min(
                fold_returns
            ),

            "positive_fold_rate_pct": (
                positive_folds / total_fold_count * 100.0
            ),

            "negative_fold_rate_pct": (
                negative_folds / total_fold_count * 100.0
            ),

            "flat_fold_rate_pct": (
                flat_folds / total_fold_count * 100.0
            ),

            "mean_fold_drawdown_pct": mean(
                fold_drawdowns
            ),

            "maximum_fold_drawdown_pct": max(
                fold_drawdowns
            ),
        },

        "pooled_test_trade_statistics": (
            pooled_trade_statistics
        ),

        "folds": fold_reports,

        "walk_forward_configuration": (
            partition_report.get("configuration", {})
        ),

        "walk_forward_integrity": (
            partition_report.get("integrity", {})
        ),

        "event_integrity": {
            "duplicate_signal_indexes_rejected": True,

            "invalid_signal_indexes_rejected": True,

            "events_outside_test_windows_excluded": True,

            "test_window_boundary_events_excluded": True,

            "full_dataset_indexes_converted_to_fold_local_indexes": True,

            "event_generation_point_in_time_validated": False,
        },

        "accounting": {
            "each_fold_starts_with_fresh_initial_equity": True,

            "positions_carried_between_folds": False,

            "fold_net_pnl_is_compounded": False,

            "aggregate_pnl_is_sum_of_independent_fold_results": True,
        },

        "limitations": [
            "Exposure events are supplied externally.",
            "The engine does not generate trading signals.",
            "The engine cannot independently prove that supplied events were generated without look-ahead bias.",
            "Only walk-forward testing windows are backtested.",
            "Training and validation windows are not included in performance calculations.",
            "Each fold uses an independent virtual account.",
            "The aggregate PnL is not a compounded account return.",
            "No positions are carried between folds.",
            "Spread, slippage and commission use simplified historical assumptions.",
            "No margin, leverage, financing or broker liquidation model is included.",
            "Historical evaluation does not establish future performance.",
            "No broker connection or live order execution exists.",
        ],

        "live_execution_enabled": False,
        "broker_connected": False,
    }


# ============================================================
# DESCRIPTIVE ALIAS
# ============================================================

analyse_walk_forward_strategy = evaluate_walk_forward_strategy


# ============================================================
# MODULE EXPORTS
# ============================================================

__all__ = [
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "MAX_WALK_FORWARD_FOLDS",
    "MAX_EVALUATION_CANDLES",
    "evaluate_walk_forward_strategy",
    "analyse_walk_forward_strategy",
]