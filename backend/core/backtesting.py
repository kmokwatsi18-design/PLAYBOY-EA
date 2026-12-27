"""
PLAYBOY EA - Historical Backtesting Engine
Version: 1.0.0

Purpose:
    Evaluate supplied hypothetical historical exposure events
    against validated historical OHLCV candle data.

Execution model:
    - A hypothetical event is recorded at a candle close.
    - The event is applied at the NEXT candle open.
    - Entry and exit prices include configurable spread and slippage.
    - Commissions are charged on both entry and exit.
    - Only one position can be open at a time.
    - Positions are closed at the end of the dataset.

Safety and scope:
    - Historical simulation only.
    - No broker integration.
    - No live order execution.
    - No signal generation or trading recommendations.
    - Exposure is capped at 100% of simulated equity.
    - No leverage is modelled.

Important limitations:
    - This is not a broker-specific fill simulator.
    - Intrabar execution paths are not reconstructed.
    - Overnight financing, swaps, margin calls, taxes and exchange fees
      are not modelled.
    - Results depend on the supplied historical data and assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from typing import Any, Dict, List, Sequence

from backend.core.market_data import Candle, validate_candles


ENGINE_NAME = "PLAYBOY EA Historical Backtesting Engine"
ENGINE_VERSION = "1.0.0"


# ---------------------------------------------------------------------
# DATA STRUCTURES
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class ExposureEvent:
    """
    A hypothetical exposure change based on historical information.

    signal_index:
        Index of the candle whose CLOSE makes the hypothetical decision.

    target_position:
        1  = hypothetical long exposure
        0  = flat exposure
        -1 = hypothetical short exposure

    The exposure change is applied at the NEXT candle open.
    """

    signal_index: int
    target_position: int


@dataclass(frozen=True)
class BacktestConfig:
    """
    Configuration for historical simulation.

    initial_equity:
        Starting simulated account value.

    exposure_fraction:
        Fraction of current simulated equity allocated to each
        hypothetical position. Must be greater than zero and
        cannot exceed 1.0.

    spread_bps:
        Assumed full bid/ask spread in basis points.

    slippage_bps:
        Assumed adverse slippage per execution in basis points.

    commission_bps:
        Commission charged per execution in basis points.
    """

    initial_equity: float = 10000.0
    exposure_fraction: float = 1.0
    spread_bps: float = 1.0
    slippage_bps: float = 0.5
    commission_bps: float = 0.0


# ---------------------------------------------------------------------
# NUMERIC VALIDATION
# ---------------------------------------------------------------------

def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
    )


def _validate_config(
    config: BacktestConfig,
) -> Dict[str, float]:

    if not isinstance(config, BacktestConfig):
        raise ValueError(
            "config must be a BacktestConfig instance."
        )

    numeric_values = {
        "initial_equity": config.initial_equity,
        "exposure_fraction": config.exposure_fraction,
        "spread_bps": config.spread_bps,
        "slippage_bps": config.slippage_bps,
        "commission_bps": config.commission_bps,
    }

    for name, value in numeric_values.items():

        if not _is_finite_number(value):
            raise ValueError(
                f"{name} must be a finite number."
            )

    if config.initial_equity <= 0:
        raise ValueError(
            "initial_equity must be greater than zero."
        )

    if not 0 < config.exposure_fraction <= 1:
        raise ValueError(
            "exposure_fraction must be greater than zero "
            "and cannot exceed 1.0."
        )

    if config.spread_bps < 0:
        raise ValueError(
            "spread_bps cannot be negative."
        )

    if config.slippage_bps < 0:
        raise ValueError(
            "slippage_bps cannot be negative."
        )

    if config.commission_bps < 0:
        raise ValueError(
            "commission_bps cannot be negative."
        )

    # Ensure simulated execution prices cannot become
    # zero or negative due to the configured friction.
    friction_rate = (
        config.spread_bps / 20000.0
        + config.slippage_bps / 10000.0
    )

    if friction_rate >= 1.0:
        raise ValueError(
            "Combined spread and slippage assumptions are too large."
        )

    return {
        "initial_equity": float(config.initial_equity),
        "exposure_fraction": float(config.exposure_fraction),
        "spread_bps": float(config.spread_bps),
        "slippage_bps": float(config.slippage_bps),
        "commission_bps": float(config.commission_bps),
    }


# ---------------------------------------------------------------------
# HISTORICAL DATA VALIDATION
# ---------------------------------------------------------------------

def _normalise_candles(
    candles: Sequence[Candle],
) -> List[Candle]:

    if isinstance(candles, (str, bytes)):
        raise ValueError(
            "candles must contain Candle objects."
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

    validate_candles(data)

    return data


def _timestamp_to_utc(
    timestamp: str,
) -> str:

    raw = timestamp.strip()

    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"

    parsed = datetime.fromisoformat(raw)

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            "Candle timestamp must include timezone information."
        )

    return parsed.astimezone(timezone.utc).isoformat()


# ---------------------------------------------------------------------
# EXPOSURE EVENT VALIDATION
# ---------------------------------------------------------------------

def _normalise_events(
    events: Sequence[ExposureEvent],
    candle_count: int,
) -> Dict[int, ExposureEvent]:

    if isinstance(events, (str, bytes)):
        raise ValueError(
            "events must contain ExposureEvent objects."
        )

    if not isinstance(events, Sequence):
        raise ValueError(
            "events must be a sequence."
        )

    indexed_events: Dict[int, ExposureEvent] = {}

    for event in events:

        if not isinstance(event, ExposureEvent):
            raise ValueError(
                "Every event must be an ExposureEvent instance."
            )

        if (
            not isinstance(event.signal_index, int)
            or isinstance(event.signal_index, bool)
        ):
            raise ValueError(
                "signal_index must be an integer."
            )

        if (
            not isinstance(event.target_position, int)
            or isinstance(event.target_position, bool)
        ):
            raise ValueError(
                "target_position must be an integer."
            )

        if event.target_position not in (-1, 0, 1):
            raise ValueError(
                "target_position must be -1, 0, or 1."
            )

        # The signal must have a following candle for execution.
        if not 0 <= event.signal_index < candle_count - 1:
            raise ValueError(
                "signal_index must identify a candle with "
                "a following execution candle."
            )

        if event.signal_index in indexed_events:
            raise ValueError(
                "Only one exposure event is permitted per signal index."
            )

        indexed_events[event.signal_index] = event

    return indexed_events


# ---------------------------------------------------------------------
# EXECUTION PRICE MODEL
# ---------------------------------------------------------------------

def _execution_friction_rate(
    config: Dict[str, float],
) -> float:

    half_spread = config["spread_bps"] / 20000.0

    slippage = config["slippage_bps"] / 10000.0

    return half_spread + slippage


def _commission_rate(
    config: Dict[str, float],
) -> float:

    return config["commission_bps"] / 10000.0


def _entry_fill_price(
    market_price: float,
    direction: int,
    friction_rate: float,
) -> float:
    """
    Apply adverse execution friction.

    Long entry:
        Price increases.

    Short entry:
        Price decreases.
    """

    fill = market_price * (
        1.0 + direction * friction_rate
    )

    if not _is_finite_number(fill) or fill <= 0:
        raise ValueError(
            "Calculated entry fill price is invalid."
        )

    return float(fill)


def _exit_fill_price(
    market_price: float,
    direction: int,
    friction_rate: float,
) -> float:
    """
    Apply adverse execution friction.

    Long exit:
        Price decreases.

    Short exit:
        Price increases.
    """

    fill = market_price * (
        1.0 - direction * friction_rate
    )

    if not _is_finite_number(fill) or fill <= 0:
        raise ValueError(
            "Calculated exit fill price is invalid."
        )

    return float(fill)


# ---------------------------------------------------------------------
# TRADE RECORDING
# ---------------------------------------------------------------------

def _build_trade_record(
    position: Dict[str, Any],
    exit_fill: float,
    exit_commission: float,
    exit_timestamp: str,
    exit_index: int,
    exit_reason: str,
) -> Dict[str, Any]:

    direction = position["direction"]

    quantity = position["quantity"]

    gross_pnl = (
        direction
        * (exit_fill - position["entry_price"])
        * quantity
    )

    net_pnl = (
        gross_pnl
        - position["entry_commission"]
        - exit_commission
    )

    entry_notional = position["entry_notional"]

    return {
        "side": (
            "LONG"
            if direction == 1
            else "SHORT"
        ),

        "signal_index": position["signal_index"],

        "entry_index": position["entry_index"],

        "exit_index": exit_index,

        "entry_timestamp": position["entry_timestamp"],

        "exit_timestamp": exit_timestamp,

        "entry_price": position["entry_price"],

        "exit_price": exit_fill,

        "quantity": quantity,

        "entry_notional": entry_notional,

        "gross_pnl": gross_pnl,

        "entry_commission": position["entry_commission"],

        "exit_commission": exit_commission,

        "net_pnl": net_pnl,

        "net_return_on_entry_notional_pct": (
            net_pnl / entry_notional * 100.0
            if entry_notional > 0
            else None
        ),

        "exit_reason": exit_reason,
    }


# ---------------------------------------------------------------------
# EQUITY CURVE
# ---------------------------------------------------------------------

def _calculate_mark_to_market(
    realized_equity: float,
    position: Dict[str, Any] | None,
    candle_close: float,
    friction_rate: float,
    commission_rate: float,
) -> Dict[str, float]:

    if position is None:
        return {
            "equity": realized_equity,
            "unrealized_pnl": 0.0,
        }

    direction = position["direction"]

    quantity = position["quantity"]

    estimated_exit = _exit_fill_price(
        market_price=candle_close,
        direction=direction,
        friction_rate=friction_rate,
    )

    unrealized_pnl = (
        direction
        * (estimated_exit - position["entry_price"])
        * quantity
    )

    estimated_exit_commission = (
        abs(quantity * estimated_exit)
        * commission_rate
    )

    # Estimate liquidation value after expected exit costs.
    equity = (
        realized_equity
        + unrealized_pnl
        - estimated_exit_commission
    )

    return {
        "equity": equity,
        "unrealized_pnl": (
            unrealized_pnl - estimated_exit_commission
        ),
    }


# ---------------------------------------------------------------------
# PERFORMANCE METRICS
# ---------------------------------------------------------------------

def _calculate_max_drawdown(
    equity_values: Sequence[float],
) -> float:

    if not equity_values:
        return 0.0

    peak = equity_values[0]

    maximum_drawdown = 0.0

    for equity in equity_values:

        if equity > peak:
            peak = equity

        if peak <= 0:
            continue

        drawdown = (
            (peak - equity)
            / peak
            * 100.0
        )

        maximum_drawdown = max(
            maximum_drawdown,
            drawdown,
        )

    return maximum_drawdown


def _calculate_performance(
    initial_equity: float,
    final_equity: float,
    trades: Sequence[Dict[str, Any]],
    equity_curve: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:

    winning_trades = [
        trade
        for trade in trades
        if trade["net_pnl"] > 0
    ]

    losing_trades = [
        trade
        for trade in trades
        if trade["net_pnl"] < 0
    ]

    break_even_trades = [
        trade
        for trade in trades
        if trade["net_pnl"] == 0
    ]

    total_trades = len(trades)

    net_wins = sum(
        trade["net_pnl"]
        for trade in winning_trades
    )

    net_losses = sum(
        trade["net_pnl"]
        for trade in losing_trades
    )

    if net_losses < 0:

        net_profit_factor = (
            net_wins / abs(net_losses)
        )

    else:

        net_profit_factor = None

    average_trade = (
        sum(trade["net_pnl"] for trade in trades)
        / total_trades
        if total_trades
        else 0.0
    )

    total_return_pct = (
        (final_equity - initial_equity)
        / initial_equity
        * 100.0
    )

    equity_values = [
        point["equity"]
        for point in equity_curve
    ]

    return {
        "total_trades": total_trades,

        "winning_trades": len(winning_trades),

        "losing_trades": len(losing_trades),

        "break_even_trades": len(break_even_trades),

        "win_rate_pct": (
            len(winning_trades) / total_trades * 100.0
            if total_trades
            else 0.0
        ),

        "net_profit_factor": net_profit_factor,

        "net_profit_factor_status": (
            "CALCULATED"
            if net_losses < 0
            else (
                "NO_TRADES"
                if total_trades == 0
                else "NO_NET_LOSING_TRADES"
            )
        ),

        "average_net_trade_pnl": average_trade,

        "total_net_pnl": final_equity - initial_equity,

        "total_return_pct": total_return_pct,

        "maximum_drawdown_pct": _calculate_max_drawdown(
            equity_values
        ),

        "final_equity": final_equity,
    }


# ---------------------------------------------------------------------
# MAIN HISTORICAL BACKTEST ENGINE
# ---------------------------------------------------------------------

def run_backtest(
    candles: Sequence[Candle],
    events: Sequence[ExposureEvent],
    config: BacktestConfig | None = None,
) -> Dict[str, Any]:
    """
    Run an offline historical simulation.

    Event timing:
        An event at candle index N is applied at candle N+1 OPEN.

    Exposure:
        Only one hypothetical position may be open at a time.

    Position changes:
        Existing exposure is closed before a new exposure is opened.

    End of dataset:
        Any remaining position is closed at the final candle CLOSE.

    The engine does not generate the exposure events itself.
    """

    if config is None:
        config = BacktestConfig()

    settings = _validate_config(config)

    data = _normalise_candles(candles)

    event_map = _normalise_events(
        events,
        len(data),
    )

    symbol = data[0].symbol.strip().upper()

    timeframe = data[0].timeframe.strip().upper()

    friction_rate = _execution_friction_rate(
        settings
    )

    commission_rate = _commission_rate(
        settings
    )

    realized_equity = settings["initial_equity"]

    current_position: Dict[str, Any] | None = None

    trades: List[Dict[str, Any]] = []

    equity_curve: List[Dict[str, Any]] = []

    total_entry_commission = 0.0

    total_exit_commission = 0.0

    total_spread_slippage_cost = 0.0

    # Map events to the NEXT candle's opening index.
    execution_events = {
        signal_index + 1: event
        for signal_index, event in event_map.items()
    }

    # -------------------------------------------------------------
    # Position closing function
    # -------------------------------------------------------------

    def close_position(
        market_price: float,
        candle: Candle,
        exit_index: int,
        exit_reason: str,
    ) -> None:

        nonlocal current_position
        nonlocal realized_equity
        nonlocal total_exit_commission
        nonlocal total_spread_slippage_cost

        if current_position is None:
            return

        direction = current_position["direction"]

        quantity = current_position["quantity"]

        exit_fill = _exit_fill_price(
            market_price=market_price,
            direction=direction,
            friction_rate=friction_rate,
        )

        exit_notional = abs(
            quantity * exit_fill
        )

        exit_commission = (
            exit_notional * commission_rate
        )

        gross_pnl = (
            direction
            * (
                exit_fill
                - current_position["entry_price"]
            )
            * quantity
        )

        realized_equity += (
            gross_pnl - exit_commission
        )

        total_exit_commission += exit_commission

        total_spread_slippage_cost += (
            quantity
            * abs(exit_fill - market_price)
        )

        trade = _build_trade_record(
            position=current_position,
            exit_fill=exit_fill,
            exit_commission=exit_commission,
            exit_timestamp=_timestamp_to_utc(
                candle.timestamp
            ),
            exit_index=exit_index,
            exit_reason=exit_reason,
        )

        trades.append(trade)

        current_position = None

    # -------------------------------------------------------------
    # Position opening function
    # -------------------------------------------------------------

    def open_position(
        direction: int,
        market_price: float,
        candle: Candle,
        signal_index: int,
        entry_index: int,
    ) -> None:

        nonlocal current_position
        nonlocal realized_equity
        nonlocal total_entry_commission
        nonlocal total_spread_slippage_cost

        if direction not in (-1, 1):
            raise ValueError(
                "New position direction must be -1 or 1."
            )

        if realized_equity <= 0:
            return

        entry_fill = _entry_fill_price(
            market_price=market_price,
            direction=direction,
            friction_rate=friction_rate,
        )

        allocated_notional = (
            realized_equity
            * settings["exposure_fraction"]
        )

        quantity = (
            allocated_notional / entry_fill
        )

        entry_notional = abs(
            quantity * entry_fill
        )

        entry_commission = (
            entry_notional * commission_rate
        )

        realized_equity -= entry_commission

        total_entry_commission += entry_commission

        total_spread_slippage_cost += (
            quantity
            * abs(entry_fill - market_price)
        )

        current_position = {
            "direction": direction,

            "signal_index": signal_index,

            "entry_index": entry_index,

            "entry_timestamp": _timestamp_to_utc(
                candle.timestamp
            ),

            "entry_price": entry_fill,

            "quantity": quantity,

            "entry_notional": entry_notional,

            "entry_commission": entry_commission,
        }

    # -------------------------------------------------------------
    # Main historical loop
    # -------------------------------------------------------------

    for index, candle in enumerate(data):

        # Apply only events generated by the previous candle.
        event = execution_events.get(index)

        if event is not None:

            target_position = event.target_position

            current_direction = (
                current_position["direction"]
                if current_position is not None
                else 0
            )

            if target_position != current_direction:

                # Close existing hypothetical exposure first.
                if current_position is not None:

                    close_position(
                        market_price=float(candle.open),
                        candle=candle,
                        exit_index=index,
                        exit_reason="EXPOSURE_CHANGED",
                    )

                # Open new exposure only when the target is non-zero.
                if target_position != 0:

                    open_position(
                        direction=target_position,
                        market_price=float(candle.open),
                        candle=candle,
                        signal_index=event.signal_index,
                        entry_index=index,
                    )

        # Close any remaining position at the final candle close.
        if index == len(data) - 1 and current_position is not None:

            close_position(
                market_price=float(candle.close),
                candle=candle,
                exit_index=index,
                exit_reason="END_OF_DATA",
            )

        # Record equity after all events for this candle.
        mark = _calculate_mark_to_market(
            realized_equity=realized_equity,
            position=current_position,
            candle_close=float(candle.close),
            friction_rate=friction_rate,
            commission_rate=commission_rate,
        )

        equity_curve.append({
            "index": index,

            "timestamp": _timestamp_to_utc(
                candle.timestamp
            ),

            "equity": mark["equity"],

            "realized_equity": realized_equity,

            "unrealized_net_pnl": mark["unrealized_pnl"],
        })

    # -------------------------------------------------------------
    # Final reporting
    # -------------------------------------------------------------

    final_equity = realized_equity

    performance = _calculate_performance(
        initial_equity=settings["initial_equity"],
        final_equity=final_equity,
        trades=trades,
        equity_curve=equity_curve,
    )

    return {
        "engine": ENGINE_NAME,

        "version": ENGINE_VERSION,

        "status": "COMPLETED",

        "simulation_type": "HISTORICAL_OFFLINE",

        "instrument": symbol,

        "timeframe": timeframe,

        "summary": {
            "historical_candles": len(data),

            "exposure_events_received": len(event_map),

            "exposure_events_executed": len(execution_events),

            "initial_equity": settings["initial_equity"],

            "final_equity": final_equity,

            "total_net_pnl": (
                final_equity - settings["initial_equity"]
            ),

            "total_trades": len(trades),
        },

        "performance": performance,

        "costs": {
            "spread_and_slippage_cost": (
                total_spread_slippage_cost
            ),

            "entry_commission": total_entry_commission,

            "exit_commission": total_exit_commission,

            "total_commission": (
                total_entry_commission
                + total_exit_commission
            ),
        },

        "trades": trades,

        "equity_curve": equity_curve,

        "configuration": {
            "initial_equity": settings["initial_equity"],

            "exposure_fraction": settings["exposure_fraction"],

            "maximum_exposure_fraction": 1.0,

            "leverage_enabled": False,

            "spread_bps": settings["spread_bps"],

            "slippage_bps": settings["slippage_bps"],

            "commission_bps_per_execution": (
                settings["commission_bps"]
            ),

            "signal_timing": "CANDLE_CLOSE",

            "execution_timing": "NEXT_CANDLE_OPEN",

            "final_position_handling": "CLOSE_AT_FINAL_CANDLE_CLOSE",

            "intrabar_execution": False,
        },

        "limitations": [
            "Historical simulation only.",

            "Exposure events are supplied externally.",

            "The engine does not generate trading signals.",

            "No broker connection or live execution exists.",

            "No leverage or margin model is included.",

            "No overnight financing or swap charges are included.",

            "No taxes or exchange-specific fees are included.",

            "Spread and slippage are simplified assumptions.",

            "Intrabar execution paths are not reconstructed.",

            "Historical results do not establish future performance.",

            "Results depend on the quality and completeness of input data.",

            "This engine does not provide trading recommendations.",
        ],
    }


# ---------------------------------------------------------------------
# DESCRIPTIVE ALIAS
# ---------------------------------------------------------------------

def simulate_historical_exposure(
    candles: Sequence[Candle],
    events: Sequence[ExposureEvent],
    config: BacktestConfig | None = None,
) -> Dict[str, Any]:

    return run_backtest(
        candles=candles,
        events=events,
        config=config,
    )