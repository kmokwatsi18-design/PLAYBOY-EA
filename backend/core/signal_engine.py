"""
PLAYBOY EA - Automatic Historical Signal Engine
Version: 1.1.0

Generates BUY, SELL and WAIT signal candidates from validated
historical candles, using EMA 20/50 trend, MACD, RSI, candle
direction, confirmed structure breaks and ATR-based stops.

IMPORTANT:
- The latest candle must be confirmed closed.
- Evidence scores are not probabilities or win rates.
- Entry prices use the supplied candle close.
- Spread, slippage, commission and broker rules are not included.
- This engine cannot connect to a broker or execute orders.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from typing import Any

from .indicators import calculate_indicators
from .market_data import Candle, validate_candles
from .market_structure import find_structure_breaks


ENGINE_NAME = "PLAYBOY EA AUTOMATIC SIGNAL ENGINE"
ENGINE_VERSION = "1.1.0"

MAX_SIGNAL_CANDLES = 10_000
MAX_EVIDENCE_SCORE = 6


@dataclass(frozen=True)
class SignalConfig:
    """Configuration for the historical signal engine."""

    minimum_history: int = 60
    minimum_score: int = 4
    reward_risk_ratio: float = 2.0
    stop_lookback: int = 7
    structure_lookback: int = 8
    stop_atr_buffer: float = 0.20
    minimum_stop_atr: float = 1.0
    maximum_stop_atr: float = 3.5
    bullish_rsi_minimum: float = 50.0
    bullish_rsi_maximum: float = 68.0
    bearish_rsi_minimum: float = 32.0
    bearish_rsi_maximum: float = 50.0


# ---------------------------------------------------------
# Validation
# ---------------------------------------------------------

def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(float(value))
    )


def _validate_config(config: SignalConfig) -> None:

    if not isinstance(config, SignalConfig):
        raise ValueError("config must be a SignalConfig instance.")

    integer_ranges = {
        "minimum_history": (50, MAX_SIGNAL_CANDLES),
        "minimum_score": (3, MAX_EVIDENCE_SCORE),
        "stop_lookback": (2, 100),
        "structure_lookback": (1, 100),
    }

    for name, (low, high) in integer_ranges.items():
        value = getattr(config, name)

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not low <= value <= high
        ):
            raise ValueError(f"{name} must be between {low} and {high}.")

    if (
        not _finite_number(config.reward_risk_ratio)
        or not 1.0 <= config.reward_risk_ratio <= 10.0
    ):
        raise ValueError("reward_risk_ratio must be between 1 and 10.")

    for name in (
        "stop_atr_buffer",
        "minimum_stop_atr",
        "maximum_stop_atr",
        "bullish_rsi_minimum",
        "bullish_rsi_maximum",
        "bearish_rsi_minimum",
        "bearish_rsi_maximum",
    ):
        value = getattr(config, name)

        if not _finite_number(value) or value < 0:
            raise ValueError(f"{name} must be a finite non-negative number.")

    if config.stop_atr_buffer > 2.0:
        raise ValueError("stop_atr_buffer cannot exceed 2.")

    if config.minimum_stop_atr <= 0:
        raise ValueError("minimum_stop_atr must be greater than zero.")

    if config.maximum_stop_atr <= config.minimum_stop_atr:
        raise ValueError("maximum_stop_atr must exceed minimum_stop_atr.")

    if not (
        config.bearish_rsi_minimum
        < config.bearish_rsi_maximum
        < config.bullish_rsi_maximum
        <= 100
    ):
        raise ValueError("RSI thresholds are not correctly ordered.")

    if config.bullish_rsi_minimum != config.bearish_rsi_maximum:
        raise ValueError("The bullish and bearish RSI boundary must match.")


def _validate_candles(candles: Sequence[Candle]) -> list[Candle]:

    if isinstance(candles, (str, bytes)) or not isinstance(candles, Sequence):
        raise ValueError("candles must be a sequence of Candle objects.")

    data = list(candles)

    if len(data) > MAX_SIGNAL_CANDLES:
        raise ValueError(f"Maximum candle count is {MAX_SIGNAL_CANDLES}.")

    if not all(isinstance(candle, Candle) for candle in data):
        raise ValueError("Every item must be a Candle object.")

    if data:
        validate_candles(data)

    return data


# ---------------------------------------------------------
# Result helpers
# ---------------------------------------------------------

def _instrument(candle: Candle) -> dict:
    return {
        "symbol": candle.symbol.strip().upper(),
        "timeframe": candle.timeframe.strip().upper(),
        "timestamp": candle.timestamp,
        "latest_close": float(candle.close),
    }


def _wait_result(
    reason: str,
    candles: list[Candle] | None = None,
    diagnostics: dict | None = None,
) -> dict:

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "status": "NO_SETUP",
        "action": "WAIT",
        "direction": "NONE",
        "instrument": _instrument(candles[-1]) if candles else None,
        "entry_price": None,
        "stop_loss": None,
        "take_profit": None,
        "risk_distance": None,
        "reward_distance": None,
        "reward_risk_ratio": None,
        "evidence_score": 0,
        "maximum_evidence_score": MAX_EVIDENCE_SCORE,
        "evidence": [],
        "reasons": [reason],
        "diagnostics": diagnostics or {},
        "execution_enabled": False,
        "execution_authorized": False,
        "scope": "HISTORICAL_SIGNAL_RESEARCH_ONLY",
    }


def _make_signal_id(
    symbol: str,
    timeframe: str,
    timestamp: str,
    direction: str,
) -> str:

    raw = f"{symbol}|{timeframe}|{timestamp}|{direction}"

    return sha256(raw.encode("utf-8")).hexdigest()[:20]


# ---------------------------------------------------------
# Strategy
# ---------------------------------------------------------

def _structure_state(
    candles: list[Candle],
    lookback: int,
) -> tuple[set[str], str | None]:
    """
    Return the directions that broke structure recently, and the
    direction of the newest break. Computed once per signal.
    """

    breaks = list(find_structure_breaks(candles, left=2, right=2))
    latest_index = len(candles) - 1

    recent = {
        event.direction
        for event in breaks
        if latest_index - event.break_index < lookback
    }

    newest = max(breaks, key=lambda e: e.break_index, default=None)

    return recent, newest.direction if newest else None


def _score(
    trend: bool,
    macd: bool,
    rsi: bool,
    candle: bool,
    structure: bool,
) -> dict:

    return {
        "ema_trend_alignment": 2 if trend else 0,
        "macd_momentum": 1 if macd else 0,
        "rsi_zone": 1 if rsi else 0,
        "candle_direction": 1 if candle else 0,
        "recent_structure_break": 1 if structure else 0,
    }


def _calculate_levels(
    candles: list[Candle],
    direction: str,
    atr_value: float,
    config: SignalConfig,
) -> dict:

    if direction not in ("BULLISH", "BEARISH"):
        raise ValueError("Unsupported signal direction.")

    # +1 for a buy, -1 for a sell.
    side = 1 if direction == "BULLISH" else -1
    entry = float(candles[-1].close)
    recent = candles[-config.stop_lookback:]

    swing = (
        min(c.low for c in recent)
        if side == 1
        else max(c.high for c in recent)
    )

    risk = max(
        side * (entry - swing) + atr_value * config.stop_atr_buffer,
        atr_value * config.minimum_stop_atr,
    )

    if risk > atr_value * config.maximum_stop_atr:
        return {
            "valid": False,
            "reason": (
                "Protective stop distance exceeds the "
                "configured ATR limit."
            ),
        }

    reward = risk * config.reward_risk_ratio
    stop_loss = entry - side * risk
    take_profit = entry + side * reward

    if min(entry, stop_loss, take_profit) <= 0:
        return {"valid": False, "reason": "Calculated price levels are invalid."}

    return {
        "valid": True,
        "entry_price": entry,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "risk_distance": risk,
        "reward_distance": reward,
        "reward_risk_ratio": config.reward_risk_ratio,
    }


def generate_trade_signal(
    candles: Sequence[Candle],
    config: SignalConfig | None = None,
    *,
    last_candle_is_closed: bool = False,
) -> dict:
    """
    Generate a historical BUY, SELL or WAIT candidate.

    The final candle must be explicitly confirmed closed.
    No order is submitted and no execution is authorised.
    """

    config = SignalConfig() if config is None else config
    _validate_config(config)

    if not isinstance(last_candle_is_closed, bool):
        raise ValueError("last_candle_is_closed must be a boolean.")

    data = _validate_candles(candles)

    if len(data) < config.minimum_history:
        return _wait_result(
            f"Insufficient history: {config.minimum_history} candles required.",
            data,
        )

    if not last_candle_is_closed:
        return _wait_result(
            "The latest candle has not been confirmed closed.", data
        )

    latest = data[-1]
    indicators = calculate_indicators(data)

    values = [
        indicators["ema_20"][-1],
        indicators["ema_50"][-1],
        indicators["ema_20"][-2],
        indicators["rsi_14"][-1],
        indicators["atr_14"][-1],
        indicators["macd_histogram"][-1],
        indicators["macd_histogram"][-2],
    ]

    if any(value is None for value in values):
        return _wait_result(
            "Required technical indicators are unavailable.", data
        )

    if not all(_finite_number(value) for value in values):
        return _wait_result(
            "Technical indicators contain invalid values.", data
        )

    ema20, ema50, previous_ema20, rsi, atr, hist, previous_hist = map(
        float, values
    )

    if atr <= 0:
        return _wait_result(
            "ATR is zero or invalid; no signal can be calculated.", data
        )

    entry = float(latest.close)
    recent_breaks, newest_break = _structure_state(
        data, config.structure_lookback
    )

    bullish_trend = entry > ema20 > ema50 and ema20 > previous_ema20
    bearish_trend = entry < ema20 < ema50 and ema20 < previous_ema20

    bullish = _score(
        bullish_trend,
        hist > 0 and hist >= previous_hist,
        config.bullish_rsi_minimum < rsi <= config.bullish_rsi_maximum,
        latest.close > latest.open,
        "BULLISH" in recent_breaks,
    )
    bearish = _score(
        bearish_trend,
        hist < 0 and hist <= previous_hist,
        config.bearish_rsi_minimum <= rsi < config.bearish_rsi_maximum,
        latest.close < latest.open,
        "BEARISH" in recent_breaks,
    )

    bullish_score = sum(bullish.values())
    bearish_score = sum(bearish.values())

    # The two trends are mutually exclusive, so only one can qualify.
    if bullish_trend and bullish_score >= config.minimum_score:
        direction, action = "BULLISH", "BUY"
        score, evidence = bullish_score, bullish

    elif bearish_trend and bearish_score >= config.minimum_score:
        direction, action = "BEARISH", "SELL"
        score, evidence = bearish_score, bearish

    else:
        reasons = []

        if not bullish_trend and not bearish_trend:
            reasons.append("EMA trend alignment is not confirmed.")

        if max(bullish_score, bearish_score) < config.minimum_score:
            reasons.append("Minimum evidence score was not reached.")

        if not reasons:
            reasons.append("No sufficiently aligned setup was identified.")

        return {
            **_wait_result(reasons[0], data),
            "evidence": {"bullish": bullish, "bearish": bearish},
            "diagnostics": {
                "bullish_score": bullish_score,
                "bearish_score": bearish_score,
                "minimum_required_score": config.minimum_score,
                "rsi": rsi,
                "atr": atr,
                "latest_structure_break": newest_break,
            },
            "reasons": reasons,
        }

    levels = _calculate_levels(data, direction, atr, config)

    if not levels.pop("valid"):
        return _wait_result(
            levels["reason"],
            data,
            {
                "selected_direction": direction,
                "evidence_score": score,
                "evidence": evidence,
                "atr": atr,
            },
        )

    instrument = _instrument(latest)

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "status": "SIGNAL_CANDIDATE",
        "action": action,
        "direction": direction,
        "signal_id": _make_signal_id(
            instrument["symbol"],
            instrument["timeframe"],
            latest.timestamp,
            direction,
        ),
        "instrument": instrument,
        **levels,
        "evidence_score": score,
        "maximum_evidence_score": MAX_EVIDENCE_SCORE,
        "minimum_required_score": config.minimum_score,
        "evidence": evidence,
        "diagnostics": {
            "ema_20": ema20,
            "ema_50": ema50,
            "rsi": rsi,
            "macd_histogram": hist,
            "atr": atr,
            "recent_structure_break": direction in recent_breaks,
            "latest_structure_break": newest_break,
            "stop_distance_in_atr": levels["risk_distance"] / atr,
        },
        "limitations": [
            "This is a historical-data signal candidate, not a guaranteed prediction.",
            "The evidence score is not a probability or win rate.",
            "The entry price is based on the supplied candle close.",
            "Spread, slippage, commission and broker execution are not included.",
            "Instrument-specific position sizing is not calculated here.",
            "A signal does not authorise an order.",
        ],
        "execution_enabled": False,
        "execution_authorized": False,
        "scope": "HISTORICAL_SIGNAL_RESEARCH_ONLY",
    }
