
"""PLAYBOY EA - Liquidity Analysis Engine"""

from dataclasses import dataclass
from math import isfinite
from typing import Sequence

from .market_data import Candle, validate_candles


@dataclass(frozen=True)
class SwingPoint:
    index: int
    kind: str
    price: float


@dataclass(frozen=True)
class LiquidityLevel:
    kind: str
    price: float
    touch_indices: tuple[int, ...]
    confirmed_at: int

    @property
    def touches(self) -> int:
        return len(self.touch_indices)


@dataclass(frozen=True)
class LiquiditySweep:
    kind: str
    bias: str
    level: float
    candle_index: int
    penetration: float
    touch_count: int


def _validate_settings(
    left: int,
    right: int,
    tolerance: float,
    minimum_touches: int
):
    if not isinstance(left, int) or left < 1:
        raise ValueError("Left must be a positive integer")

    if not isinstance(right, int) or right < 1:
        raise ValueError("Right must be a positive integer")

    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be non-negative")

    if not isinstance(minimum_touches, int) or minimum_touches < 2:
        raise ValueError("Minimum touches must be at least 2")


def find_confirmed_pivots(
    candles: Sequence[Candle],
    left: int = 2,
    right: int = 2
) -> list[SwingPoint]:
    """Find historical swing highs and lows using confirmed candles."""
    if left < 1 or right < 1:
        raise ValueError("Invalid pivot settings")

    validate_candles(candles)

    points = []

    for i in range(left, len(candles) - right):
        current = candles[i]

        previous = candles[i-left:i]
        following = candles[i+1:i+right+1]

        neighbours = previous + following

        if all(current.high > c.high for c in neighbours):
            points.append(
                SwingPoint(i, "HIGH", current.high)
            )

        if all(current.low < c.low for c in neighbours):
            points.append(
                SwingPoint(i, "LOW", current.low)
            )

    return points


def _cluster_points(
    points: list[SwingPoint],
    kind: str,
    tolerance: float,
    right: int,
    minimum_touches: int
) -> list[LiquidityLevel]:
    """Group nearby swing points into potential liquidity levels."""
    selected = sorted(
        (p for p in points if p.kind == kind),
        key=lambda point: point.price
    )

    levels = []
    position = 0

    while position < len(selected):
        anchor = selected[position].price
        cluster = []

        while position < len(selected):
            point = selected[position]

            if point.price - anchor > tolerance:
                break

            cluster.append(point)
            position += 1

        if len(cluster) < minimum_touches:
            continue

        average_price = sum(
            point.price for point in cluster
        ) / len(cluster)

        latest_confirmation = max(
            point.index + right for point in cluster
        )

        levels.append(
            LiquidityLevel(
                kind=kind,
                price=average_price,
                touch_indices=tuple(
                    sorted(point.index for point in cluster)
                ),
                confirmed_at=latest_confirmation
            )
        )

    return levels


def detect_liquidity_levels(
    candles: Sequence[Candle],
    tolerance: float,
    left: int = 2,
    right: int = 2,
    minimum_touches: int = 2
) -> list[LiquidityLevel]:
    """
    Detect equal-high and equal-low liquidity clusters.

    Tolerance is an absolute price distance and should be
    configured for the instrument being analysed.
    """
    _validate_settings(
        left, right, tolerance, minimum_touches
    )

    validate_candles(candles)

    points = find_confirmed_pivots(
        candles,
        left=left,
        right=right
    )

    buy_side = _cluster_points(
        points,
        "HIGH",
        tolerance,
        right,
        minimum_touches
    )

    sell_side = _cluster_points(
        points,
        "LOW",
        tolerance,
        right,
        minimum_touches
    )

    return sorted(
        buy_side + sell_side,
        key=lambda level: level.confirmed_at
    )


def detect_liquidity_sweeps(
    candles: Sequence[Candle],
    levels: Sequence[LiquidityLevel],
    minimum_penetration: float = 0.0
) -> list[LiquiditySweep]:
    """
    Detect historical wick sweeps followed by a close
    back inside the identified liquidity level.

    Buy-side sweep:
        Price moves above a high level and closes below it.

    Sell-side sweep:
        Price moves below a low level and closes above it.
    """
    if (
        not isfinite(minimum_penetration)
        or minimum_penetration < 0
    ):
        raise ValueError(
            "Minimum penetration must be non-negative"
        )

    validate_candles(candles)

    sweeps = []

    for level in levels:
        if level.kind not in ("HIGH", "LOW"):
            raise ValueError("Unknown liquidity level type")

        if level.confirmed_at >= len(candles):
            continue

        # Start only after the level has been confirmed.
        for i in range(level.confirmed_at + 1, len(candles)):
            candle = candles[i]

            if level.kind == "HIGH":
                penetration = candle.high - level.price

                swept = (
                    penetration > minimum_penetration
                    and candle.close < level.price
                )

                if swept:
                    sweeps.append(
                        LiquiditySweep(
                            kind="BUY_SIDE",
                            bias="BEARISH",
                            level=level.price,
                            candle_index=i,
                            penetration=penetration,
                            touch_count=level.touches
                        )
                    )
                    break

            else:
                penetration = level.price - candle.low

                swept = (
                    penetration > minimum_penetration
                    and candle.close > level.price
                )

                if swept:
                    sweeps.append(
                        LiquiditySweep(
                            kind="SELL_SIDE",
                            bias="BULLISH",
                            level=level.price,
                            candle_index=i,
                            penetration=penetration,
                            touch_count=level.touches
                        )
                    )
                    break

    return sorted(
        sweeps,
        key=lambda sweep: sweep.candle_index
    )


def analyse_liquidity(
    candles: Sequence[Candle],
    tolerance: float,
    left: int = 2,
    right: int = 2,
    minimum_touches: int = 2,
    minimum_penetration: float = 0.0
) -> dict:
    """Run the complete historical liquidity analysis."""
    validate_candles(candles)

    levels = detect_liquidity_levels(
        candles,
        tolerance=tolerance,
        left=left,
        right=right,
        minimum_touches=minimum_touches
    )

    sweeps = detect_liquidity_sweeps(
        candles,
        levels,
        minimum_penetration=minimum_penetration
    )

    return {
        "levels": levels,
        "sweeps": sweeps,
        "buy_side_levels": [
            level for level in levels
            if level.kind == "HIGH"
        ],
        "sell_side_levels": [
            level for level in levels
            if level.kind == "LOW"
        ],
        "total_levels": len(levels),
        "total_sweeps": len(sweeps)
    }
