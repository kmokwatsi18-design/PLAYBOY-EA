
"""PLAYBOY EA - Market Data Validation"""

from dataclasses import dataclass
from math import isfinite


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
        if not self.symbol or not self.timeframe:
            raise ValueError("Missing market information")

        prices = (
            self.open,
            self.high,
            self.low,
            self.close,
            self.volume
        )

        if not all(isfinite(x) for x in prices):
            raise ValueError("Invalid numerical data")

        if min(prices[:4]) <= 0:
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

    for candle in candles:
        candle.validate()

        if previous and candle.timestamp <= previous:
            raise ValueError("Invalid candle sequence")

        previous = candle.timestamp

    return candles
