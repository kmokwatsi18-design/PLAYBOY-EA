
"""
PLAYBOY EA - Historical Performance Analytics Engine
Version: 1.0.0

Descriptive analytics for completed historical paper simulations.
No forecasting, broker connections, live feeds, or order execution.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from math import isfinite, sqrt
from statistics import mean, median
from typing import Any, Dict, List, Mapping, Optional, Sequence

from backend.core.risk_metrics import analyse_risk_metrics


ENGINE_NAME = "PLAYBOY EA Historical Performance Analytics Engine"
ENGINE_VERSION = "1.0.0"
MAX_COMPARISON_REPORTS = 100


def _finite_number(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def _positive_number(value: Any, name: str) -> float:
    number = _finite_number(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be greater than zero.")
    return number


def _parse_timestamp(value: Any, name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty ISO-8601 timestamp.")

    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"

    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(
            f"{name} must be a valid ISO-8601 timestamp."
        ) from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{name} must include timezone information.")

    return parsed.astimezone(timezone.utc)


def _percentile(
    values: Sequence[float],
    percentile: float,
) -> Optional[float]:
    if not values:
        return None
    if not 0.0 <= percentile <= 1.0:
        raise ValueError("percentile must be between 0 and 1.")

    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower

    return (
        ordered[lower] * (1.0 - weight)
        + ordered[upper] * weight
    )


def _distribution(values: Sequence[float]) -> Dict[str, Any]:
    sample = [
        _finite_number(value, "distribution value")
        for value in values
    ]

    if not sample:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "sample_standard_deviation": None,
            "minimum": None,
            "maximum": None,
            "percentile_25": None,
            "percentile_75": None,
        }

    standard_deviation = None

    if len(sample) >= 2:
        average = mean(sample)
        variance = sum(
            (value - average) ** 2
            for value in sample
        ) / (len(sample) - 1)

        standard_deviation = sqrt(max(variance, 0.0))

    return {
        "count": len(sample),
        "mean": mean(sample),
        "median": median(sample),
        "sample_standard_deviation": standard_deviation,
        "minimum": min(sample),
        "maximum": max(sample),
        "percentile_25": _percentile(sample, 0.25),
        "percentile_75": _percentile(sample, 0.75),
    }


def _unwrap_report(report: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(report, Mapping):
        raise ValueError("Simulation report must be a mapping.")

    nested = report.get("report")

    if report.get("status") == "SUCCESS" and isinstance(nested, Mapping):
        return nested

    return report


def _normalise_report(report: Mapping[str, Any]) -> Dict[str, Any]:
    source = _unwrap_report(report)

    if source.get("status") != "COMPLETED":
        raise ValueError(
            "Only completed historical simulations can be analysed."
        )

    if source.get("scope") != "HISTORICAL_PAPER_SIMULATION_ONLY":
        raise ValueError(
            "Report is not marked as a historical paper simulation."
        )

    if source.get("live_execution_enabled") is not False:
        raise ValueError(
            "Report must explicitly confirm live execution is disabled."
        )

    instrument = source.get("instrument")
    account = source.get("account")
    trades = source.get("trades")
    equity_curve = source.get("equity_curve")
    orders = source.get("orders")

    if not isinstance(instrument, Mapping):
        raise ValueError("Report instrument metadata is missing.")

    if not isinstance(account, Mapping):
        raise ValueError("Report account metadata is missing.")

    if not isinstance(trades, list):
        raise ValueError("Report trades must be a list.")

    if not isinstance(equity_curve, list) or len(equity_curve) < 2:
        raise ValueError(
            "At least two timestamped equity observations are required."
        )

    if not isinstance(orders, list):
        raise ValueError("Report orders must be a list.")

    symbol = instrument.get("symbol")
    timeframe = instrument.get("timeframe")

    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("Report instrument symbol is missing.")

    if not isinstance(timeframe, str) or not timeframe.strip():
        raise ValueError("Report instrument timeframe is missing.")

    initial_equity = _positive_number(
        account.get("initial_equity"),
        "initial_equity",
    )

    final_equity = _finite_number(
        account.get("final_equity"),
        "final_equity",
    )

    points = []
    previous_timestamp = None
    previous_index = None

    for position, raw_point in enumerate(equity_curve):
        if not isinstance(raw_point, Mapping):
            raise ValueError(
                f"Equity observation {position} must be a mapping."
            )

        timestamp = _parse_timestamp(
            raw_point.get("timestamp"),
            f"equity_curve[{position}].timestamp",
        )

        equity = _finite_number(
            raw_point.get("equity"),
            f"equity_curve[{position}].equity",
        )

        index_value = raw_point.get("index", position)

        if (
            isinstance(index_value, bool)
            or not isinstance(index_value, int)
            or index_value < 0
        ):
            raise ValueError(
                f"Equity observation {position} has an invalid index."
            )

        if previous_timestamp is not None and timestamp <= previous_timestamp:
            raise ValueError(
                "Equity timestamps must be strictly chronological."
            )

        if previous_index is not None and index_value <= previous_index:
            raise ValueError(
                "Equity observation indexes must be strictly increasing."
            )

        points.append({
            "timestamp": timestamp,
            "timestamp_text": timestamp.isoformat(),
            "equity": equity,
            "index": index_value,
        })

        previous_timestamp = timestamp
        previous_index = index_value

    normalised_trades = []

    for position, raw_trade in enumerate(trades):
        if not isinstance(raw_trade, Mapping):
            raise ValueError(f"Trade {position} must be a mapping.")

        side = raw_trade.get("side")

        if (
            not isinstance(side, str)
            or side.strip().upper() not in {"LONG", "SHORT"}
        ):
            raise ValueError(f"Trade {position} has an invalid side.")

        net_pnl = _finite_number(
            raw_trade.get("net_pnl"),
            f"trades[{position}].net_pnl",
        )

        net_return = _finite_number(
            raw_trade.get("net_return_on_entry_notional_pct"),
            f"trades[{position}].net_return_on_entry_notional_pct",
        )

        entry_timestamp = _parse_timestamp(
            raw_trade.get("entry_timestamp"),
            f"trades[{position}].entry_timestamp",
        )

        exit_timestamp = _parse_timestamp(
            raw_trade.get("exit_timestamp"),
            f"trades[{position}].exit_timestamp",
        )

        if exit_timestamp < entry_timestamp:
            raise ValueError(
                f"Trade {position} exits before its entry timestamp."
            )

        if (
            entry_timestamp < points[0]["timestamp"]
            or exit_timestamp > points[-1]["timestamp"]
        ):
            raise ValueError(
                f"Trade {position} falls outside the equity-curve window."
            )

        entry_index = raw_trade.get("entry_index")
        exit_index = raw_trade.get("exit_index")

        if (
            isinstance(entry_index, bool)
            or not isinstance(entry_index, int)
            or entry_index < 0
            or isinstance(exit_index, bool)
            or not isinstance(exit_index, int)
            or exit_index < entry_index
        ):
            raise ValueError(
                f"Trade {position} has invalid entry/exit indexes."
            )

        commission = _finite_number(
            raw_trade.get("total_commission", 0.0),
            f"trades[{position}].total_commission",
        )

        friction = _finite_number(
            raw_trade.get("total_friction_cost", 0.0),
            f"trades[{position}].total_friction_cost",
        )

        exit_reason = raw_trade.get("exit_reason", "UNSPECIFIED")

        if not isinstance(exit_reason, str) or not exit_reason.strip():
            exit_reason = "UNSPECIFIED"

        normalised_trades.append({
            "side": side.strip().upper(),
            "net_pnl": net_pnl,
            "net_return_pct": net_return,
            "entry_timestamp": entry_timestamp,
            "exit_timestamp": exit_timestamp,
            "entry_index": entry_index,
            "exit_index": exit_index,
            "holding_bars": exit_index - entry_index,
            "commission": commission,
            "friction": friction,
            "exit_reason": exit_reason.strip().upper(),
        })

    return {
        "source": source,
        "symbol": symbol.strip().upper(),
        "timeframe": timeframe.strip().upper(),
        "initial_equity": initial_equity,
        "final_equity": final_equity,
        "points": points,
        "trades": normalised_trades,
        "orders": orders,
    }


def _trade_streaks(
    trades: Sequence[Mapping[str, Any]],
) -> Dict[str, int]:
    max_wins = 0
    max_losses = 0
    current_wins = 0
    current_losses = 0

    for trade in trades:
        pnl = float(trade["net_pnl"])

        if pnl > 0:
            current_wins += 1
            current_losses = 0
        elif pnl < 0:
            current_losses += 1
            current_wins = 0
        else:
            current_wins = 0
            current_losses = 0

        max_wins = max(max_wins, current_wins)
        max_losses = max(max_losses, current_losses)

    return {
        "maximum_consecutive_wins": max_wins,
        "maximum_consecutive_losses": max_losses,
    }


def _trade_group(
    trades: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    pnls = [float(trade["net_pnl"]) for trade in trades]
    returns = [float(trade["net_return_pct"]) for trade in trades]

    wins = [value for value in pnls if value > 0]
    losses = [value for value in pnls if value < 0]
    flats = [value for value in pnls if value == 0]

    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))

    if not trades:
        profit_factor = None
        profit_factor_status = "NO_TRADES"
    elif gross_loss == 0:
        profit_factor = None
        profit_factor_status = "NO_LOSING_TRADES"
    else:
        profit_factor = gross_profit / gross_loss
        profit_factor_status = "DEFINED"

    average_win = mean(wins) if wins else None
    average_loss = mean(losses) if losses else None

    payoff_ratio = None

    if (
        average_win is not None
        and average_loss is not None
        and average_loss != 0
    ):
        payoff_ratio = average_win / abs(average_loss)

    return {
        "trade_count": len(trades),
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "break_even_trades": len(flats),
        "win_rate_pct": (
            len(wins) / len(trades) * 100.0
            if trades else None
        ),
        "loss_rate_pct": (
            len(losses) / len(trades) * 100.0
            if trades else None
        ),
        "net_pnl": sum(pnls),
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": profit_factor,
        "profit_factor_status": profit_factor_status,
        "expectancy_net_pnl_per_trade": (
            mean(pnls) if pnls else None
        ),
        "average_winning_trade": average_win,
        "average_losing_trade": average_loss,
        "payoff_ratio": payoff_ratio,
        "net_pnl_distribution": _distribution(pnls),
        "net_return_pct_distribution": _distribution(returns),
        **_trade_streaks(trades),
    }


def _breakdown(
    trades: Sequence[Mapping[str, Any]],
    field: str,
) -> Dict[str, Any]:
    buckets = defaultdict(list)

    for trade in trades:
        buckets[str(trade[field])].append(trade)

    return {
        name: _trade_group(group)
        for name, group in sorted(buckets.items())
    }


def _period_equity_returns(
    points: Sequence[Mapping[str, Any]],
    initial_equity: float,
    period: str,
) -> List[Dict[str, Any]]:
    if period not in {"month", "year"}:
        raise ValueError("period must be 'month' or 'year'.")

    groups = defaultdict(list)

    for point in points:
        dt = point["timestamp"]

        key = (
            dt.strftime("%Y-%m")
            if period == "month"
            else dt.strftime("%Y")
        )

        groups[key].append(point)

    results = []
    previous_period_end = initial_equity
    previous_period_key = None
    previous_period_timestamp = points[0]["timestamp_text"]

    for key in sorted(groups):
        observations = groups[key]
        first = observations[0]
        last = observations[-1]

        end_equity = float(last["equity"])
        change = end_equity - previous_period_end

        return_pct = None
        status = "DEFINED"

        if previous_period_end > 0:
            return_pct = (
                end_equity / previous_period_end - 1.0
            ) * 100.0
        else:
            status = "NON_POSITIVE_BASE_EQUITY"

        periods_since_previous = 1

        if previous_period_key is not None:
            if period == "month":
                previous_dt = datetime.strptime(
                    previous_period_key,
                    "%Y-%m",
                )
                current_dt = datetime.strptime(key, "%Y-%m")

                periods_since_previous = (
                    (current_dt.year - previous_dt.year) * 12
                    + current_dt.month - previous_dt.month
                )
            else:
                periods_since_previous = (
                    int(key) - int(previous_period_key)
                )

            if periods_since_previous > 1 and status == "DEFINED":
                status = "SPANS_MISSING_PERIODS"

        results.append({
            "period": key,
            "first_observation_timestamp": first["timestamp_text"],
            "last_observation_timestamp": last["timestamp_text"],
            "return_window_start_timestamp": previous_period_timestamp,
            "starting_equity": previous_period_end,
            "ending_equity": end_equity,
            "net_change": change,
            "return_pct": return_pct,
            "return_status": status,
            "periods_since_previous_observed_period": periods_since_previous,
            "observation_count": len(observations),
        })

        previous_period_end = end_equity
        previous_period_key = key
        previous_period_timestamp = last["timestamp_text"]

    return results


def _realised_monthly_pnl(
    trades: Sequence[Mapping[str, Any]],
) -> Dict[str, float]:
    totals = defaultdict(float)

    for trade in trades:
        key = trade["exit_timestamp"].strftime("%Y-%m")
        totals[key] += float(trade["net_pnl"])

    return {
        key: totals[key]
        for key in sorted(totals)
    }


def _drawdown_episodes(
    points: Sequence[Mapping[str, Any]],
    initial_equity: float,
) -> Dict[str, Any]:
    peak_equity = initial_equity
    peak_timestamp = None
    peak_index = -1
    active = None
    episodes = []

    for point in points:
        equity = float(point["equity"])
        timestamp = point["timestamp_text"]
        observation_index = int(point["index"])

        if equity >= peak_equity:
            if active is not None:
                active["recovery_timestamp"] = timestamp
                active["recovery_index"] = observation_index
                active["duration_observations"] = max(
                    0,
                    observation_index - active["peak_index"],
                )
                active["status"] = "RECOVERED"
                episodes.append(active)
                active = None

            peak_equity = equity
            peak_timestamp = timestamp
            peak_index = observation_index
            continue

        if peak_equity <= 0:
            depth_pct = None
        else:
            depth_pct = (
                (peak_equity - equity) / peak_equity
            ) * 100.0

        if active is None:
            active = {
                "peak_timestamp": peak_timestamp,
                "peak_index": peak_index,
                "peak_equity": peak_equity,
                "start_timestamp": timestamp,
                "start_index": observation_index,
                "trough_timestamp": timestamp,
                "trough_index": observation_index,
                "trough_equity": equity,
                "maximum_depth_pct": depth_pct,
                "recovery_timestamp": None,
                "recovery_index": None,
                "duration_observations": None,
                "status": "OPEN",
            }
        elif equity < float(active["trough_equity"]):
            active["trough_timestamp"] = timestamp
            active["trough_index"] = observation_index
            active["trough_equity"] = equity
            active["maximum_depth_pct"] = depth_pct

    if active is not None:
        final_index = int(points[-1]["index"])

        active["duration_observations"] = max(
            0,
            final_index - active["peak_index"],
        )

        active["status"] = "OPEN_AT_END_OF_DATA"
        episodes.append(active)

    defined_depths = [
        float(item["maximum_depth_pct"])
        for item in episodes
        if item["maximum_depth_pct"] is not None
    ]

    return {
        "episode_count": len(episodes),
        "recovered_episode_count": sum(
            item["status"] == "RECOVERED"
            for item in episodes
        ),
        "open_episode_count": sum(
            item["status"] != "RECOVERED"
            for item in episodes
        ),
        "maximum_drawdown_pct": (
            max(defined_depths) if defined_depths else None
        ),
        "average_episode_depth_pct": (
            mean(defined_depths) if defined_depths else None
        ),
        "episodes": episodes,
    }


def analyse_simulation_performance(
    report: Mapping[str, Any],
) -> Dict[str, Any]:
    data = _normalise_report(report)

    trades = data["trades"]
    points = data["points"]
    source = data["source"]

    overall = _trade_group(trades)

    side_breakdown = _breakdown(trades, "side")
    exit_breakdown = _breakdown(trades, "exit_reason")

    monthly_returns = _period_equity_returns(
        points,
        data["initial_equity"],
        "month",
    )

    yearly_returns = _period_equity_returns(
        points,
        data["initial_equity"],
        "year",
    )

    valid_months = [
        item for item in monthly_returns
        if (
            item["return_pct"] is not None
            and item["return_status"] == "DEFINED"
        )
    ]

    best_month = (
        max(valid_months, key=lambda item: item["return_pct"])
        if valid_months else None
    )

    worst_month = (
        min(valid_months, key=lambda item: item["return_pct"])
        if valid_months else None
    )

    durations = [
        float(trade["holding_bars"])
        for trade in trades
    ]

    elapsed_hours = [
        (
            trade["exit_timestamp"]
            - trade["entry_timestamp"]
        ).total_seconds() / 3600.0
        for trade in trades
    ]

    total_commission = sum(
        float(trade["commission"])
        for trade in trades
    )

    total_friction = sum(
        float(trade["friction"])
        for trade in trades
    )

    risk_metrics = analyse_risk_metrics(
        equity_curve=[
            {
                "timestamp": point["timestamp_text"],
                "equity": point["equity"],
            }
            for point in points
        ],
        initial_equity=data["initial_equity"],
        periods_per_year=None,
    )

    performance = source.get("performance", {})

    if not isinstance(performance, Mapping):
        performance = {}

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "status": "COMPLETED",
        "scope": "HISTORICAL_PAPER_ANALYTICS_ONLY",

        "instrument": {
            "symbol": data["symbol"],
            "timeframe": data["timeframe"],
            "first_timestamp": points[0]["timestamp_text"],
            "last_timestamp": points[-1]["timestamp_text"],
            "equity_observation_count": len(points),
        },

        "account": {
            "initial_equity": data["initial_equity"],
            "final_equity": data["final_equity"],
            "net_change": (
                data["final_equity"] - data["initial_equity"]
            ),
            "total_return_pct": (
                (
                    data["final_equity"]
                    / data["initial_equity"] - 1.0
                ) * 100.0
            ),
            "total_trade_net_pnl": overall["net_pnl"],
            "trade_costs": {
                "total_commission": total_commission,
                "total_friction_estimate": total_friction,
                "cost_data_status": "REPORTED_BY_EXECUTION_ENGINE",
            },
        },

        "trade_performance": {
            **overall,
            "holding_period_bars": _distribution(durations),
            "holding_period_hours": _distribution(elapsed_hours),
            "by_side": side_breakdown,
            "by_exit_reason": exit_breakdown,
        },

        "equity_performance": {
            "maximum_drawdown_pct": (
                risk_metrics.get("maximum_drawdown_pct")
            ),
            "drawdown_episodes": _drawdown_episodes(
                points,
                data["initial_equity"],
            ),
            "monthly_returns": monthly_returns,
            "yearly_returns": yearly_returns,
            "best_month": best_month,
            "worst_month": worst_month,
            "positive_month_rate_pct": (
                sum(
                    item["return_pct"] > 0
                    for item in valid_months
                ) / len(valid_months) * 100.0
                if valid_months else None
            ),
            "realised_trade_net_pnl_by_exit_month": (
                _realised_monthly_pnl(trades)
            ),
            "risk_metrics": risk_metrics,
        },

        "order_execution_summary": {
            "total_orders": performance.get("total_orders"),
            "filled_orders": performance.get("filled_orders"),
            "rejected_orders": performance.get("rejected_orders"),
            "expired_orders": performance.get("expired_orders"),
            "unfilled_at_end": performance.get("unfilled_at_end"),
        },

        "limitations": [
            "Descriptive analysis of one supplied historical simulation; not a forecast.",
            "Calendar-period returns use the final observed equity value in each represented period.",
            "Missing calendar periods are not fabricated as zero-return periods.",
            "Annualised risk statistics are omitted because observation frequency is not inferred.",
            "Results inherit the execution engine's OHLC fill assumptions and historical data limitations.",
        ],

        "live_execution_enabled": False,
        "broker_connected": False,
    }


def compare_simulation_performance(
    reports: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    if (
        isinstance(reports, (str, bytes))
        or not isinstance(reports, Sequence)
    ):
        raise ValueError(
            "reports must be a sequence of simulation reports."
        )

    if not 2 <= len(reports) <= MAX_COMPARISON_REPORTS:
        raise ValueError(
            f"Comparison requires between 2 and "
            f"{MAX_COMPARISON_REPORTS} reports."
        )

    comparisons = []

    for index, report in enumerate(reports):
        analysed = analyse_simulation_performance(report)

        account = analysed["account"]
        trades = analysed["trade_performance"]
        equity = analysed["equity_performance"]
        instrument = analysed["instrument"]

        source = _unwrap_report(report)

        outer_history = (
            report.get("history", {})
            if isinstance(report, Mapping) else {}
        )

        source_history = source.get("history", {})

        history = (
            outer_history
            if isinstance(outer_history, Mapping) and outer_history
            else source_history
        )

        run_id = (
            history.get("run_id")
            if isinstance(history, Mapping) else None
        )

        comparisons.append({
            "input_index": index,
            "run_id": run_id,
            "symbol": instrument["symbol"],
            "timeframe": instrument["timeframe"],
            "start_timestamp": instrument["first_timestamp"],
            "end_timestamp": instrument["last_timestamp"],
            "initial_equity": account["initial_equity"],
            "final_equity": account["final_equity"],
            "total_return_pct": account["total_return_pct"],
            "maximum_drawdown_pct": equity["maximum_drawdown_pct"],
            "trade_count": trades["trade_count"],
            "win_rate_pct": trades["win_rate_pct"],
            "profit_factor": trades["profit_factor"],
            "profit_factor_status": trades["profit_factor_status"],
            "expectancy_net_pnl_per_trade": (
                trades["expectancy_net_pnl_per_trade"]
            ),
        })

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "status": "COMPLETED",
        "scope": "HISTORICAL_PAPER_ANALYTICS_ONLY",
        "comparison_count": len(comparisons),
        "comparisons": comparisons,
        "interpretation_warning": (
            "This is a descriptive comparison, not a ranking or selection. "
            "Different instruments, date ranges, sample sizes, costs and "
            "market regimes can make headline metrics non-comparable."
        ),
        "live_execution_enabled": False,
        "broker_connected": False,
    }


analyze_simulation_performance = analyse_simulation_performance


__all__ = [
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "MAX_COMPARISON_REPORTS",
    "analyse_simulation_performance",
    "analyze_simulation_performance",
    "compare_simulation_performance",
]
