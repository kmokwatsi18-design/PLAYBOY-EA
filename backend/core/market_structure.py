
"""PLAYBOY EA - Market Structure Engine"""

from dataclasses import dataclass
from .market_data import Candle, validate_candles


@dataclass
class Swing:
    index: int
    kind: str
    price: float


@dataclass
class StructureBreak:
    direction: str
    level: float
    pivot_index: int
    break_index: int


def find_confirmed_swings(
    candles: list[Candle],
    left: int = 2,
    right: int = 2
):
    if left < 1 or right < 1:
        raise ValueError("Invalid swing settings")

    validate_candles(candles)
    swings = []

    for i in range(left, len(candles) - right):
        current = candles[i]

        neighbours = (
            candles[i-left:i] +
            candles[i+1:i+right+1]
        )

        if all(current.high > c.high for c in neighbours):
            swings.append(Swing(i, "HIGH", current.high))

        if all(current.low < c.low for c in neighbours):
            swings.append(Swing(i, "LOW", current.low))

    return swings


def find_structure_breaks(
    candles: list[Candle],
    left: int = 2,
    right: int = 2
):
    validate_candles(candles)

    swings = find_confirmed_swings(candles, left, right)

    swing_map = {s.index: s for s in swings}

    active_high = None
    active_low = None
    breaks = []

    for i in range(1, len(candles)):
        confirmed_index = i - right
        swing = swing_map.get(confirmed_index)

        if swing:
            if swing.kind == "HIGH":
                active_high = swing
            else:
                active_low = swing

        previous = candles[i - 1].close
        current = candles[i].close

        if active_high and previous <= active_high.price < current:
            breaks.append(
                StructureBreak(
                    "BULLISH",
                    active_high.price,
                    active_high.index,
                    i
                )
            )
            active_high = None

        if active_low and previous >= active_low.price > current:
            breaks.append(
                StructureBreak(
                    "BEARISH",
                    active_low.price,
                    active_low.index,
                    i
                )
            )
            active_low = None

    return breaks
