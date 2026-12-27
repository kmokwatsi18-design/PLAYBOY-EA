
"""
PLAYBOY EA - Historical Paper Execution Engine
Version: 1.1.0

PURPOSE
-------
Replay hypothetical orders against historical OHLCV candles.
Maintain a virtual account, simulate order fills, manage
protective exits, and calculate performance statistics.

EXECUTION MODEL
---------------
1. An order submitted after candle N can first execute on N+1.
2. MARKET orders execute at the next eligible candle open.
3. LIMIT orders use candle OHLC prices and honour their limit cap.
4. STOP entry orders trigger when their stop level is reached.
5. Spread and slippage are modelled as adverse price friction.
6. Commissions are charged on entry and exit.
7. Only one virtual position may be open at a time.
8. Stop-loss and take-profit checks start after the entry candle.
9. If both protective levels are touched in one candle,
   stop-loss is assumed to execute first.
10. Existing positions are closed at the end of the dataset.
11. New orders are not opened on the final candle because
    there is no following candle to monitor the position.

ACCOUNT MODEL
-------------
- Simulated starting balance.
- Maximum virtual exposure capped by configuration.
- No leverage or margin model.
- Quantity is expressed in generic instrument units,
  not broker lots.
- Entry commission is deducted when a position opens.
- Exit PnL and exit commission are applied when it closes.
- Equity includes estimated liquidation costs.

SCOPE
-----
Historical paper simulation only.

No broker integration.
No live market feed.
No real order routing.
No real-money execution.

LIMITATIONS
-----------
OHLC candles cannot reconstruct the exact intrabar price path.
Contract sizes, currency conversion, swaps, financing, margin,
taxes and broker-specific rules are not modelled.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from typing import Any, Dict, List, Optional, Sequence

from backend.core.market_data import Candle, validate_candles


ENGINE_NAME = "PLAYBOY EA Historical Paper Execution Engine"
ENGINE_VERSION = "1.1.0"

MAX_SIMULATION_CANDLES = 250_000
MAX_SIMULATION_ORDERS = 10_000


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass(frozen=True)
class PaperOrder:
    """
    Hypothetical order submitted after a historical candle.

    order_id:
        Unique identifier.

    side:
        LONG or SHORT.

    order_type:
        MARKET, LIMIT or STOP.

    quantity:
        Generic instrument units, not broker lots.

    submitted_index:
        Index of the candle after whose close the order
        is considered submitted.

    limit_price:
        Required for LIMIT orders.

    stop_price:
        Required for STOP entry orders.

    stop_loss:
        Optional protective exit level.

    take_profit:
        Optional protective exit level.

    expires_after_bars:
        Optional number of eligible candles before expiry.
        Expiry advances even while another position is open.
    """

    order_id: str
    side: str
    order_type: str
    quantity: float
    submitted_index: int

    limit_price: Optional[float] = None
    stop_price: Optional[float] = None

    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None

    expires_after_bars: Optional[int] = None


@dataclass(frozen=True)
class PaperExecutionConfig:
    """
    Virtual account and transaction-cost configuration.

    initial_equity:
        Initial simulated balance.

    max_exposure_fraction:
        Maximum position notional as a fraction of account
        balance. Must be greater than zero and no greater
        than 1.0.

    spread_bps:
        Assumed full bid/ask spread in basis points.

    slippage_bps:
        Adverse slippage per simulated fill in basis points.

    commission_bps:
        Commission per fill in basis points.

    The model does not represent broker margin requirements.
    """

    initial_equity: float = 10_000.0
    max_exposure_fraction: float = 0.25

    spread_bps: float = 1.0
    slippage_bps: float = 0.5
    commission_bps: float = 0.0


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


def _positive_number(
    value: Any,
    name: str,
) -> float:

    number = _finite_number(value, name)

    if number <= 0:
        raise ValueError(
            f"{name} must be greater than zero."
        )

    return number


def _non_negative_number(
    value: Any,
    name: str,
) -> float:

    number = _finite_number(value, name)

    if number < 0:
        raise ValueError(
            f"{name} cannot be negative."
        )

    return number


def _validate_config(
    config: PaperExecutionConfig,
) -> Dict[str, float]:

    if not isinstance(config, PaperExecutionConfig):
        raise ValueError(
            "config must be a PaperExecutionConfig instance."
        )

    initial_equity = _positive_number(
        config.initial_equity,
        "initial_equity",
    )

    exposure = _positive_number(
        config.max_exposure_fraction,
        "max_exposure_fraction",
    )

    spread = _non_negative_number(
        config.spread_bps,
        "spread_bps",
    )

    slippage = _non_negative_number(
        config.slippage_bps,
        "slippage_bps",
    )

    commission = _non_negative_number(
        config.commission_bps,
        "commission_bps",
    )

    if exposure > 1.0:
        raise ValueError(
            "max_exposure_fraction cannot exceed 1.0."
        )

    friction_rate = (
        spread / 20_000.0
        + slippage / 10_000.0
    )

    if friction_rate >= 1.0:
        raise ValueError(
            "Combined spread and slippage assumptions are too large."
        )

    return {
        "initial_equity": initial_equity,
        "max_exposure_fraction": exposure,
        "spread_bps": spread,
        "slippage_bps": slippage,
        "commission_bps": commission,
        "friction_rate": friction_rate,
        "commission_rate": commission / 10_000.0,
    }


# ============================================================
# TIMESTAMP HANDLING
# ============================================================

def _normalise_timestamp(value: str) -> str:

    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            "Candle timestamp must be non-empty text."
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

    return parsed.astimezone(timezone.utc).isoformat()


# ============================================================
# ORDER VALIDATION AND NORMALISATION
# ============================================================

def _normalise_order(
    order: PaperOrder,
    candle_count: int,
) -> PaperOrder:

    if not isinstance(order, PaperOrder):
        raise ValueError(
            "Every order must be a PaperOrder instance."
        )

    if not isinstance(order.order_id, str):
        raise ValueError(
            "order_id must be text."
        )

    order_id = order.order_id.strip()

    if not order_id or len(order_id) > 64:
        raise ValueError(
            "order_id must contain 1 to 64 characters."
        )

    if not isinstance(order.side, str):
        raise ValueError(
            "Order side must be text."
        )

    if not isinstance(order.order_type, str):
        raise ValueError(
            "Order type must be text."
        )

    side = order.side.strip().upper()
    order_type = order.order_type.strip().upper()

    if side not in ("LONG", "SHORT"):
        raise ValueError(
            "Order side must be LONG or SHORT."
        )

    if order_type not in ("MARKET", "LIMIT", "STOP"):
        raise ValueError(
            "Order type must be MARKET, LIMIT or STOP."
        )

    quantity = _positive_number(
        order.quantity,
        "order quantity",
    )

    if (
        not isinstance(order.submitted_index, int)
        or isinstance(order.submitted_index, bool)
    ):
        raise ValueError(
            "submitted_index must be an integer."
        )

    if not 0 <= order.submitted_index < candle_count - 1:
        raise ValueError(
            "submitted_index must identify a candle "
            "with a following candle."
        )

    limit_price = (
        _positive_number(
            order.limit_price,
            "limit_price",
        )
        if order.limit_price is not None
        else None
    )

    stop_price = (
        _positive_number(
            order.stop_price,
            "stop_price",
        )
        if order.stop_price is not None
        else None
    )

    stop_loss = (
        _positive_number(
            order.stop_loss,
            "stop_loss",
        )
        if order.stop_loss is not None
        else None
    )

    take_profit = (
        _positive_number(
            order.take_profit,
            "take_profit",
        )
        if order.take_profit is not None
        else None
    )

    if order_type == "LIMIT":

        if limit_price is None:
            raise ValueError(
                "LIMIT orders require limit_price."
            )

        if stop_price is not None:
            raise ValueError(
                "LIMIT orders cannot define stop_price."
            )

    elif order_type == "STOP":

        if stop_price is None:
            raise ValueError(
                "STOP orders require stop_price."
            )

        if limit_price is not None:
            raise ValueError(
                "STOP orders cannot define limit_price."
            )

    else:

        if limit_price is not None or stop_price is not None:
            raise ValueError(
                "MARKET orders cannot define limit_price "
                "or stop_price."
            )

    expiry = order.expires_after_bars

    if expiry is not None:

        if (
            not isinstance(expiry, int)
            or isinstance(expiry, bool)
            or expiry < 1
        ):
            raise ValueError(
                "expires_after_bars must be a positive integer."
            )

    return PaperOrder(
        order_id=order_id,
        side=side,
        order_type=order_type,
        quantity=quantity,
        submitted_index=order.submitted_index,
        limit_price=limit_price,
        stop_price=stop_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
        expires_after_bars=expiry,
    )


def _validate_orders(
    orders: Sequence[PaperOrder],
    candle_count: int,
) -> List[PaperOrder]:

    if isinstance(orders, (str, bytes)):
        raise ValueError(
            "orders must be a sequence of PaperOrder objects."
        )

    if not isinstance(orders, Sequence):
        raise ValueError(
            "orders must be a sequence."
        )

    if len(orders) > MAX_SIMULATION_ORDERS:
        raise ValueError(
            "Order count exceeds the configured maximum."
        )

    result = []
    identifiers = set()

    for order in orders:

        normalised = _normalise_order(
            order,
            candle_count,
        )

        if normalised.order_id in identifiers:
            raise ValueError(
                f"Duplicate order_id: {normalised.order_id}"
            )

        identifiers.add(normalised.order_id)
        result.append(normalised)

    # Stable sorting gives older orders priority.
    # Original input order is preserved for equal submission indices.
    result.sort(
        key=lambda item: item.submitted_index
    )

    return result


# ============================================================
# ENTRY PRICE MODEL
# ============================================================

def _adverse_entry_fill(
    market_price: float,
    direction: int,
    friction_rate: float,
) -> float:

    fill = market_price * (
        1.0 + direction * friction_rate
    )

    if not isfinite(fill) or fill <= 0:
        raise ValueError(
            "Calculated entry fill price is invalid."
        )

    return float(fill)


def _calculate_entry_fill(
    order: PaperOrder,
    market_price: float,
    friction_rate: float,
) -> float:
    """
    Apply adverse friction to a simulated entry.

    LIMIT orders are capped at their submitted limit:
        LONG limit fill cannot exceed the limit.
        SHORT limit fill cannot be below the limit.

    This is a modelling convention, not a guarantee of
    real-world order execution.
    """

    direction = (
        1 if order.side == "LONG" else -1
    )

    fill = _adverse_entry_fill(
        market_price=market_price,
        direction=direction,
        friction_rate=friction_rate,
    )

    if order.order_type == "LIMIT":

        limit = float(order.limit_price)

        if order.side == "LONG":
            fill = min(fill, limit)

        else:
            fill = max(fill, limit)

    if not isfinite(fill) or fill <= 0:
        raise ValueError(
            "Final simulated entry price is invalid."
        )

    return float(fill)


def _exit_fill_price(
    market_price: float,
    direction: int,
    friction_rate: float,
) -> float:

    fill = market_price * (
        1.0 - direction * friction_rate
    )

    if not isfinite(fill) or fill <= 0:
        raise ValueError(
            "Calculated exit fill price is invalid."
        )

    return float(fill)


# ============================================================
# ORDER TRIGGER LOGIC
# ============================================================

def _entry_trigger(
    order: PaperOrder,
    candle: Candle,
) -> Optional[float]:
    """
    Determine whether an entry order is touched.

    Returns the assumed raw market price or None.

    Opening gaps:
        A market order uses the opening price.

        A limit order opening through its level uses the
        opening price, which is the better available level.

        A stop order opening through its trigger uses the
        opening price, which may be worse than the stop.
    """

    opening = float(candle.open)
    high = float(candle.high)
    low = float(candle.low)

    if order.order_type == "MARKET":
        return opening

    if order.order_type == "LIMIT":

        limit = float(order.limit_price)

        if order.side == "LONG":

            if opening <= limit:
                return opening

            if low <= limit:
                return limit

        else:

            if opening >= limit:
                return opening

            if high >= limit:
                return limit

        return None

    stop = float(order.stop_price)

    if order.side == "LONG":

        if opening >= stop:
            return opening

        if high >= stop:
            return stop

    else:

        if opening <= stop:
            return opening

        if low <= stop:
            return stop

    return None


# ============================================================
# PROTECTIVE PRICE VALIDATION
# ============================================================

def _validate_protective_levels(
    order: PaperOrder,
    entry_price: float,
) -> Optional[str]:

    if order.side == "LONG":

        if (
            order.stop_loss is not None
            and order.stop_loss >= entry_price
        ):
            return "LONG_STOP_LOSS_MUST_BE_BELOW_ENTRY"

        if (
            order.take_profit is not None
            and order.take_profit <= entry_price
        ):
            return "LONG_TAKE_PROFIT_MUST_BE_ABOVE_ENTRY"

    else:

        if (
            order.stop_loss is not None
            and order.stop_loss <= entry_price
        ):
            return "SHORT_STOP_LOSS_MUST_BE_ABOVE_ENTRY"

        if (
            order.take_profit is not None
            and order.take_profit >= entry_price
        ):
            return "SHORT_TAKE_PROFIT_MUST_BE_BELOW_ENTRY"

    return None


# ============================================================
# PROTECTIVE EXIT LOGIC
# ============================================================

def _exit_trigger(
    position: Dict[str, Any],
    candle: Candle,
) -> Optional[Dict[str, Any]]:
    """
    Evaluate protective exits for an existing position.

    A gap through a stop uses the opening price rather than
    pretending the stop level was filled.

    When both stop-loss and take-profit are touched within
    one candle, stop-loss is assumed first.
    """

    direction = position["direction"]

    opening = float(candle.open)
    high = float(candle.high)
    low = float(candle.low)

    stop_loss = position["stop_loss"]
    take_profit = position["take_profit"]

    stop_hit = False
    target_hit = False

    stop_price = None
    target_price = None

    if direction == 1:

        if stop_loss is not None and low <= stop_loss:

            stop_hit = True

            stop_price = (
                opening
                if opening <= stop_loss
                else stop_loss
            )

        if take_profit is not None and high >= take_profit:

            target_hit = True

            target_price = (
                opening
                if opening >= take_profit
                else take_profit
            )

    else:

        if stop_loss is not None and high >= stop_loss:

            stop_hit = True

            stop_price = (
                opening
                if opening >= stop_loss
                else stop_loss
            )

        if take_profit is not None and low <= take_profit:

            target_hit = True

            target_price = (
                opening
                if opening <= take_profit
                else take_profit
            )

    if stop_hit:

        return {
            "reason": "STOP_LOSS",
            "market_price": stop_price,
            "intrabar_ambiguity": target_hit,
        }

    if target_hit:

        return {
            "reason": "TAKE_PROFIT",
            "market_price": target_price,
            "intrabar_ambiguity": False,
        }

    return None


# ============================================================
# TRADE ACCOUNTING
# ============================================================

def _close_position(
    position: Dict[str, Any],
    market_price: float,
    candle: Candle,
    exit_index: int,
    exit_reason: str,
    friction_rate: float,
    commission_rate: float,
) -> Dict[str, Any]:

    direction = position["direction"]
    quantity = position["quantity"]

    exit_price = _exit_fill_price(
        market_price=market_price,
        direction=direction,
        friction_rate=friction_rate,
    )

    exit_notional = abs(
        quantity * exit_price
    )

    gross_pnl = (
        direction
        * (exit_price - position["entry_price"])
        * quantity
    )

    exit_commission = (
        exit_notional * commission_rate
    )

    net_pnl = (
        gross_pnl
        - position["entry_commission"]
        - exit_commission
    )

    exit_friction_cost = (
        quantity * abs(exit_price - market_price)
    )

    return {
        "order_id": position["order_id"],

        "side": position["side"],

        "quantity": quantity,

        "entry_index": position["entry_index"],

        "exit_index": exit_index,

        "entry_timestamp": position["entry_timestamp"],

        "exit_timestamp": _normalise_timestamp(
            candle.timestamp
        ),

        "raw_entry_price": position["raw_entry_price"],

        "entry_price": position["entry_price"],

        "exit_market_price": market_price,

        "exit_price": exit_price,

        "entry_notional": position["entry_notional"],

        "gross_pnl": gross_pnl,

        "entry_commission": position["entry_commission"],

        "exit_commission": exit_commission,

        "total_commission": (
            position["entry_commission"]
            + exit_commission
        ),

        "entry_friction_cost": (
            position["entry_friction_cost"]
        ),

        "exit_friction_cost": exit_friction_cost,

        "total_friction_cost": (
            position["entry_friction_cost"]
            + exit_friction_cost
        ),

        "net_pnl": net_pnl,

        "net_return_on_entry_notional_pct": (
            net_pnl / position["entry_notional"] * 100.0
        ),

        "exit_reason": exit_reason,
    }


# ============================================================
# EQUITY VALUATION
# ============================================================

def _mark_to_market(
    cash_balance: float,
    position: Optional[Dict[str, Any]],
    candle_close: float,
    friction_rate: float,
    commission_rate: float,
) -> Dict[str, float]:

    if position is None:

        return {
            "equity": cash_balance,
            "unrealised_pnl": 0.0,
        }

    direction = position["direction"]
    quantity = position["quantity"]

    estimated_exit = _exit_fill_price(
        market_price=candle_close,
        direction=direction,
        friction_rate=friction_rate,
    )

    gross_unrealised = (
        direction
        * (estimated_exit - position["entry_price"])
        * quantity
    )

    estimated_exit_commission = (
        abs(quantity * estimated_exit)
        * commission_rate
    )

    unrealised_pnl = (
        gross_unrealised - estimated_exit_commission
    )

    return {
        "equity": cash_balance + unrealised_pnl,
        "unrealised_pnl": unrealised_pnl,
    }


# ============================================================
# PERFORMANCE METRICS
# ============================================================

def _maximum_drawdown_pct(
    equity_values: Sequence[float],
) -> float:

    peak = None
    maximum_drawdown = 0.0

    for equity in equity_values:

        if peak is None or equity > peak:
            peak = equity

        if peak is None or peak <= 0:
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
    trades: Sequence[Dict[str, Any]],
    equity_curve: Sequence[Dict[str, Any]],
    initial_equity: float,
    final_equity: float,
) -> Dict[str, Any]:

    winners = [
        trade
        for trade in trades
        if trade["net_pnl"] > 0
    ]

    losers = [
        trade
        for trade in trades
        if trade["net_pnl"] < 0
    ]

    break_even = [
        trade
        for trade in trades
        if trade["net_pnl"] == 0
    ]

    net_wins = sum(
        trade["net_pnl"]
        for trade in winners
    )

    net_losses = abs(sum(
        trade["net_pnl"]
        for trade in losers
    ))

    if net_losses > 0:
        profit_factor = net_wins / net_losses
        profit_factor_status = "CALCULATED"

    elif not trades:
        profit_factor = None
        profit_factor_status = "NO_TRADES"

    else:
        profit_factor = None
        profit_factor_status = "NO_NET_LOSING_TRADES"

    total_trades = len(trades)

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

        "winning_trades": len(winners),

        "losing_trades": len(losers),

        "break_even_trades": len(break_even),

        "win_rate_pct": (
            len(winners) / total_trades * 100.0
            if total_trades
            else 0.0
        ),

        "net_profit_factor": profit_factor,

        "profit_factor_status": profit_factor_status,

        "average_net_trade_pnl": (
            sum(trade["net_pnl"] for trade in trades)
            / total_trades
            if total_trades
            else 0.0
        ),

        "total_net_pnl": final_equity - initial_equity,

        "total_return_pct": total_return_pct,

        "maximum_drawdown_pct": (
            _maximum_drawdown_pct(equity_values)
        ),

        "final_equity": final_equity,
    }


# ============================================================
# MAIN PAPER EXECUTION ENGINE
# ============================================================

def run_paper_simulation(
    candles: Sequence[Candle],
    orders: Sequence[PaperOrder],
    config: Optional[PaperExecutionConfig] = None,
) -> Dict[str, Any]:
    """
    Run a historical paper simulation.

    Orders submitted at candle N close can first fill at
    candle N+1.

    Only one virtual position can be open at a time.

    Existing positions are closed before any new position
    can be opened, and no new entry is opened on the same
    candle that closes an existing position.

    No order can open on the final candle because the engine
    needs a following candle to monitor protective exits.
    """

    if config is None:
        config = PaperExecutionConfig()

    settings = _validate_config(config)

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
            "At least two candles are required."
        )

    if len(data) > MAX_SIMULATION_CANDLES:
        raise ValueError(
            "Dataset exceeds the simulation candle limit."
        )

    validate_candles(data)

    validated_orders = _validate_orders(
        orders,
        len(data),
    )

    symbol = data[0].symbol.strip().upper()
    timeframe = data[0].timeframe.strip().upper()

    friction_rate = settings["friction_rate"]
    commission_rate = settings["commission_rate"]

    initial_equity = settings["initial_equity"]
    cash_balance = initial_equity

    current_position = None

    trades: List[Dict[str, Any]] = []
    equity_curve: List[Dict[str, Any]] = []

    order_states: Dict[str, Dict[str, Any]] = {}

    total_entry_commission = 0.0
    total_exit_commission = 0.0
    total_entry_friction = 0.0
    total_exit_friction = 0.0

    final_index = len(data) - 1

    # --------------------------------------------------------
    # Create initial order states
    # --------------------------------------------------------

    for order in validated_orders:

        order_states[order.order_id] = {
            "order_id": order.order_id,
            "side": order.side,
            "order_type": order.order_type,
            "status": "PENDING",
            "submitted_index": order.submitted_index,
            "active_from_index": order.submitted_index + 1,
            "fill_index": None,
            "fill_timestamp": None,
            "fill_price": None,
            "reason": None,
        }

    # --------------------------------------------------------
    # Historical candle replay
    # --------------------------------------------------------

    for index, candle in enumerate(data):

        closed_this_bar = False

        # 1. Check protective exits for positions opened
        #    on an earlier candle.
        if (
            current_position is not None
            and index > current_position["entry_index"]
        ):

            exit_event = _exit_trigger(
                current_position,
                candle,
            )

            if exit_event is not None:

                market_exit_price = float(
                    exit_event["market_price"]
                )

                trade = _close_position(
                    position=current_position,
                    market_price=market_exit_price,
                    candle=candle,
                    exit_index=index,
                    exit_reason=exit_event["reason"],
                    friction_rate=friction_rate,
                    commission_rate=commission_rate,
                )

                cash_balance += (
                    trade["gross_pnl"]
                    - trade["exit_commission"]
                )

                total_exit_commission += (
                    trade["exit_commission"]
                )

                total_exit_friction += (
                    trade["exit_friction_cost"]
                )

                trade["intrabar_ambiguity"] = (
                    exit_event["intrabar_ambiguity"]
                )

                trades.append(trade)

                current_position = None
                closed_this_bar = True

        # 2. Process new orders only when flat.
        #    A position cannot be opened on the same candle
        #    that closed another position.
        #
        #    Do not open new positions on the final candle:
        #    there is no subsequent candle to monitor them.
        if (
            current_position is None
            and not closed_this_bar
            and index < final_index
        ):

            for order in validated_orders:

                state = order_states[order.order_id]

                if state["status"] != "PENDING":
                    continue

                if index < state["active_from_index"]:
                    continue

                raw_entry_price = _entry_trigger(
                    order,
                    candle,
                )

                if raw_entry_price is None:
                    continue

                entry_price = _calculate_entry_fill(
                    order=order,
                    market_price=raw_entry_price,
                    friction_rate=friction_rate,
                )

                protective_error = _validate_protective_levels(
                    order,
                    entry_price,
                )

                if protective_error is not None:

                    state["status"] = "REJECTED"
                    state["reason"] = protective_error

                    continue

                direction = (
                    1 if order.side == "LONG" else -1
                )

                quantity = float(order.quantity)

                entry_notional = abs(
                    quantity * entry_price
                )

                if cash_balance <= 0:

                    state["status"] = "REJECTED"
                    state["reason"] = "NON_POSITIVE_ACCOUNT_BALANCE"

                    continue

                permitted_notional = (
                    cash_balance
                    * settings["max_exposure_fraction"]
                )

                if entry_notional > permitted_notional:

                    state["status"] = "REJECTED"
                    state["reason"] = "MAX_EXPOSURE_EXCEEDED"

                    continue

                entry_commission = (
                    entry_notional * commission_rate
                )

                if entry_commission >= cash_balance:

                    state["status"] = "REJECTED"
                    state["reason"] = "INSUFFICIENT_SIMULATED_BALANCE"

                    continue

                entry_friction_cost = (
                    quantity
                    * abs(entry_price - raw_entry_price)
                )

                # Charge entry commission once.
                cash_balance -= entry_commission

                total_entry_commission += entry_commission
                total_entry_friction += entry_friction_cost

                current_position = {

                    "order_id": order.order_id,

                    "side": order.side,

                    "direction": direction,

                    "quantity": quantity,

                    "entry_index": index,

                    "entry_timestamp": _normalise_timestamp(
                        candle.timestamp
                    ),

                    "raw_entry_price": raw_entry_price,

                    "entry_price": entry_price,

                    "entry_notional": entry_notional,

                    "entry_commission": entry_commission,

                    "entry_friction_cost": entry_friction_cost,

                    "stop_loss": order.stop_loss,

                    "take_profit": order.take_profit,
                }

                state["status"] = "FILLED"

                state["fill_index"] = index

                state["fill_timestamp"] = (
                    current_position["entry_timestamp"]
                )

                state["fill_price"] = entry_price

                state["reason"] = "SIMULATED_FILL"

                # One position at a time: one fill per candle.
                break

        # 3. Advance expiry for pending orders.
        #    Expiry continues while another position is open.
        for order in validated_orders:

            state = order_states[order.order_id]

            if state["status"] != "PENDING":
                continue

            if index < state["active_from_index"]:
                continue

            active_bars = (
                index - state["active_from_index"] + 1
            )

            if (
                order.expires_after_bars is not None
                and active_bars >= order.expires_after_bars
            ):

                state["status"] = "EXPIRED"
                state["reason"] = "TIME_LIMIT_REACHED"

        # 4. Close any remaining position at the dataset end.
        if (
            index == final_index
            and current_position is not None
        ):

            market_exit_price = float(candle.close)

            trade = _close_position(
                position=current_position,
                market_price=market_exit_price,
                candle=candle,
                exit_index=index,
                exit_reason="END_OF_DATA",
                friction_rate=friction_rate,
                commission_rate=commission_rate,
            )

            cash_balance += (
                trade["gross_pnl"]
                - trade["exit_commission"]
            )

            total_exit_commission += (
                trade["exit_commission"]
            )

            total_exit_friction += (
                trade["exit_friction_cost"]
            )

            trade["intrabar_ambiguity"] = False

            trades.append(trade)

            current_position = None

        # 5. Mark account equity after this candle.
        valuation = _mark_to_market(
            cash_balance=cash_balance,
            position=current_position,
            candle_close=float(candle.close),
            friction_rate=friction_rate,
            commission_rate=commission_rate,
        )

        equity_curve.append({

            "index": index,

            "timestamp": _normalise_timestamp(
                candle.timestamp
            ),

            "balance": cash_balance,

            "equity": valuation["equity"],

            "unrealised_pnl": valuation["unrealised_pnl"],
        })

    # --------------------------------------------------------
    # Finalise orders that remain unfilled
    # --------------------------------------------------------

    for state in order_states.values():

        if state["status"] == "PENDING":

            state["status"] = "UNFILLED_END_OF_DATA"

            state["reason"] = (
                "NO_ELIGIBLE_FILL_BEFORE_DATASET_END"
            )

    order_report = [
        order_states[order.order_id]
        for order in validated_orders
    ]

    # --------------------------------------------------------
    # Account and performance metrics
    # --------------------------------------------------------

    final_equity = cash_balance

    total_commission = (
        total_entry_commission
        + total_exit_commission
    )

    total_friction = (
        total_entry_friction
        + total_exit_friction
    )

    gross_trade_pnl = sum(
        trade["gross_pnl"]
        for trade in trades
    )

    performance = _calculate_performance(
        trades=trades,
        equity_curve=equity_curve,
        initial_equity=initial_equity,
        final_equity=final_equity,
    )

    filled_orders = sum(
        1
        for state in order_report
        if state["status"] == "FILLED"
    )

    rejected_orders = sum(
        1
        for state in order_report
        if state["status"] == "REJECTED"
    )

    expired_orders = sum(
        1
        for state in order_report
        if state["status"] == "EXPIRED"
    )

    unfilled_orders = sum(
        1
        for state in order_report
        if state["status"] == "UNFILLED_END_OF_DATA"
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    return {

        "engine": ENGINE_NAME,

        "version": ENGINE_VERSION,

        "status": "COMPLETED",

        "scope": "HISTORICAL_PAPER_SIMULATION_ONLY",

        "live_execution_enabled": False,

        "broker_connected": False,

        "instrument": {

            "symbol": symbol,

            "timeframe": timeframe,

            "candle_count": len(data),

            "first_timestamp": _normalise_timestamp(
                data[0].timestamp
            ),

            "last_timestamp": _normalise_timestamp(
                data[-1].timestamp
            ),
        },

        "account": {

            "initial_equity": initial_equity,

            "final_equity": final_equity,

            "net_pnl": final_equity - initial_equity,

            "gross_trade_pnl": gross_trade_pnl,

            "total_commission": total_commission,

            "entry_commission": total_entry_commission,

            "exit_commission": total_exit_commission,

            "entry_friction_estimate": total_entry_friction,

            "exit_friction_estimate": total_exit_friction,

            "total_friction_estimate": total_friction,

            "total_return_pct": performance["total_return_pct"],

            "maximum_drawdown_pct": (
                performance["maximum_drawdown_pct"]
            ),

            "balance_currency": (
                "UNSPECIFIED_INSTRUMENT_CURRENCY"
            ),
        },

        "performance": {

            "total_orders": len(validated_orders),

            "filled_orders": filled_orders,

            "rejected_orders": rejected_orders,

            "expired_orders": expired_orders,

            "unfilled_at_end": unfilled_orders,

            "total_trades": performance["total_trades"],

            "winning_trades": performance["winning_trades"],

            "losing_trades": performance["losing_trades"],

            "break_even_trades": performance["break_even_trades"],

            "win_rate_pct": performance["win_rate_pct"],

            "net_profit_factor": (
                performance["net_profit_factor"]
            ),

            "profit_factor_status": (
                performance["profit_factor_status"]
            ),

            "average_net_trade_pnl": (
                performance["average_net_trade_pnl"]
            ),

            "total_net_pnl": performance["total_net_pnl"],

            "total_return_pct": performance["total_return_pct"],

            "maximum_drawdown_pct": (
                performance["maximum_drawdown_pct"]
            ),
        },

        "orders": order_report,

        "trades": trades,

        "equity_curve": equity_curve,

        "configuration": {

            "initial_equity": initial_equity,

            "max_exposure_fraction": (
                settings["max_exposure_fraction"]
            ),

            "spread_bps": settings["spread_bps"],

            "slippage_bps": settings["slippage_bps"],

            "commission_bps": settings["commission_bps"],

            "one_position_at_a_time": True,

            "same_bar_exit_and_entry": False,

            "final_bar_entries_allowed": False,

            "same_bar_stop_target_policy": "STOP_LOSS_FIRST",

            "limit_order_price_cap": True,
        },

        "limitations": [

            "Historical candle replay only; not live execution.",

            "No broker connection, account access or real order routing.",

            "OHLC candles cannot establish the exact intrabar price path.",

            "When stop-loss and take-profit are both touched in one candle, stop-loss is assumed first.",

            "Protective exits are evaluated starting after the entry candle.",

            "New positions are not opened on the final candle.",

            "Limit order price caps are simulation conventions, not fill guarantees.",

            "Quantity is expressed in generic units, not broker lots.",

            "Contract sizes and instrument-specific point values are not modelled.",

            "Currency conversion, margin, financing, swaps, taxes and broker fees are not modelled.",

            "Maximum virtual notional exposure does not guarantee a maximum possible loss.",

            "Short-position losses can exceed initial notional exposure.",

            "Historical simulation results do not establish future performance.",
        ],
    }


# ============================================================
# MODULE EXPORTS
# ============================================================

__all__ = [
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "PaperOrder",
    "PaperExecutionConfig",
    "run_paper_simulation",
]
