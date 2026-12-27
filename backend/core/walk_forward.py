"""
PLAYBOY EA - Walk-Forward Validation Engine
Version: 1.0.0

Purpose:
    Divide historical candle data into chronological training,
    validation and testing windows.

Features:
    - Rolling-window validation.
    - Expanding-window validation.
    - Strict chronological separation.
    - Configurable embargo gaps.
    - Non-overlapping test windows.
    - Timestamp and index reporting.
    - No random shuffling.
    - No fabricated candles.

Important:
    This module partitions historical data only.
    It does not train models, generate signals, recommend trades
    or execute orders.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Sequence

from backend.core.market_data import (
    Candle,
    validate_candles,
)


ENGINE_NAME = "PLAYBOY EA Walk-Forward Validation Engine"
ENGINE_VERSION = "1.0.0"


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class WalkForwardConfig:
    """
    Historical data partition configuration.

    train_size:
        Number of candles in the initial training window.

    validation_size:
        Number of candles in each validation window.

    test_size:
        Number of candles in each out-of-sample test window.

    step_size:
        Number of candles by which the next fold advances.
        Defaults to test_size.

    gap_size:
        Number of excluded candles between training and validation,
        and between validation and testing.

    mode:
        rolling:
            Fixed-size training window that advances.

        expanding:
            Training window starts at the beginning and grows.
    """

    train_size: int
    validation_size: int
    test_size: int

    step_size: int | None = None

    gap_size: int = 0

    mode: str = "rolling"


# ---------------------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------------------

def _validate_integer(
    value: Any,
    name: str,
    minimum: int = 1,
) -> None:

    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < minimum
    ):
        raise ValueError(
            f"{name} must be an integer greater than "
            f"or equal to {minimum}."
        )


def _validate_config(
    config: WalkForwardConfig,
) -> Dict[str, Any]:

    if not isinstance(config, WalkForwardConfig):
        raise ValueError(
            "config must be a WalkForwardConfig instance."
        )

    _validate_integer(
        config.train_size,
        "train_size",
    )

    _validate_integer(
        config.validation_size,
        "validation_size",
    )

    _validate_integer(
        config.test_size,
        "test_size",
    )

    _validate_integer(
        config.gap_size,
        "gap_size",
        minimum=0,
    )

    step_size = (
        config.test_size
        if config.step_size is None
        else config.step_size
    )

    _validate_integer(
        step_size,
        "step_size",
    )

    if step_size < config.test_size:
        raise ValueError(
            "step_size must be greater than or equal to "
            "test_size to prevent overlapping test windows."
        )

    if not isinstance(config.mode, str):
        raise ValueError(
            "mode must be text."
        )

    mode = config.mode.strip().lower()

    if mode not in ("rolling", "expanding"):
        raise ValueError(
            "mode must be either 'rolling' or 'expanding'."
        )

    return {
        "train_size": config.train_size,
        "validation_size": config.validation_size,
        "test_size": config.test_size,
        "step_size": step_size,
        "gap_size": config.gap_size,
        "mode": mode,
    }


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

    if not data:
        raise ValueError(
            "At least one historical candle is required."
        )

    validate_candles(data)

    return data


# ---------------------------------------------------------------------
# TIMESTAMP NORMALISATION
# ---------------------------------------------------------------------

def _normalise_timestamp(
    value: str,
) -> str:

    raw = value.strip()

    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"

    parsed = datetime.fromisoformat(raw)

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            "Candle timestamp must include timezone information."
        )

    return parsed.astimezone(timezone.utc).isoformat()


# ---------------------------------------------------------------------
# WINDOW REPORTING
# ---------------------------------------------------------------------

def _build_window(
    candles: Sequence[Candle],
    start_index: int,
    end_index: int,
) -> Dict[str, Any]:
    """
    Build one half-open historical window.

    The start index is included.
    The end index is excluded.
    """

    if not 0 <= start_index <= end_index <= len(candles):
        raise ValueError(
            "Invalid historical window boundaries."
        )

    selected = list(
        candles[start_index:end_index]
    )

    if selected:

        first_timestamp = _normalise_timestamp(
            selected[0].timestamp
        )

        last_timestamp = _normalise_timestamp(
            selected[-1].timestamp
        )

    else:

        first_timestamp = None
        last_timestamp = None

    return {
        "start_index": start_index,

        "end_index_exclusive": end_index,

        "candle_count": len(selected),

        "first_timestamp": first_timestamp,

        "last_timestamp": last_timestamp,

        "candles": selected,
    }


# ---------------------------------------------------------------------
# FOLD GENERATION
# ---------------------------------------------------------------------

def _build_fold(
    candles: Sequence[Candle],
    fold_number: int,
    train_start: int,
    train_end: int,
    validation_start: int,
    validation_end: int,
    test_start: int,
    test_end: int,
) -> Dict[str, Any]:

    # Strict chronological order is mandatory.
    if not (
        train_start < train_end
        <= validation_start
        < validation_end
        <= test_start
        < test_end
    ):
        raise ValueError(
            "Walk-forward fold contains invalid chronological boundaries."
        )

    training = _build_window(
        candles,
        train_start,
        train_end,
    )

    validation = _build_window(
        candles,
        validation_start,
        validation_end,
    )

    testing = _build_window(
        candles,
        test_start,
        test_end,
    )

    training_gap = {
        "start_index": train_end,
        "end_index_exclusive": validation_start,
        "excluded_candles": validation_start - train_end,
    }

    validation_gap = {
        "start_index": validation_end,
        "end_index_exclusive": test_start,
        "excluded_candles": test_start - validation_end,
    }

    return {
        "fold": fold_number,

        "training": training,

        "training_validation_gap": training_gap,

        "validation": validation,

        "validation_test_gap": validation_gap,

        "testing": testing,

        "integrity": {
            "chronological_order_valid": True,

            "training_precedes_validation": (
                train_end <= validation_start
            ),

            "validation_precedes_testing": (
                validation_end <= test_start
            ),

            "training_overlaps_validation": False,

            "validation_overlaps_testing": False,
        },
    }


# ---------------------------------------------------------------------
# MAIN ENGINE
# ---------------------------------------------------------------------

def create_walk_forward_splits(
    candles: Sequence[Candle],
    config: WalkForwardConfig,
) -> Dict[str, Any]:
    """
    Create chronological historical data partitions.

    Rolling mode:
        Training window remains fixed in size and advances.

    Expanding mode:
        Training starts at index zero and grows with each fold.

    Both modes:
        Validation and test windows move forward chronologically.
        Test windows cannot overlap.
        Embargo gaps exclude candles between partitions.

    Returns:
        A report containing fold windows, their candle data,
        indexes, timestamps and integrity checks.
    """

    settings = _validate_config(config)

    data = _normalise_candles(candles)

    total_candles = len(data)

    train_size = settings["train_size"]

    validation_size = settings["validation_size"]

    test_size = settings["test_size"]

    step_size = settings["step_size"]

    gap_size = settings["gap_size"]

    mode = settings["mode"]

    folds: List[Dict[str, Any]] = []

    fold_number = 0

    # Each iteration advances the out-of-sample period.
    while True:

        if mode == "rolling":

            train_start = (
                fold_number * step_size
            )

            train_end = (
                train_start + train_size
            )

        else:

            train_start = 0

            train_end = (
                train_size
                + fold_number * step_size
            )

        validation_start = (
            train_end + gap_size
        )

        validation_end = (
            validation_start + validation_size
        )

        test_start = (
            validation_end + gap_size
        )

        test_end = (
            test_start + test_size
        )

        # Stop when a complete test window is unavailable.
        if test_end > total_candles:
            break

        fold = _build_fold(
            candles=data,
            fold_number=fold_number + 1,
            train_start=train_start,
            train_end=train_end,
            validation_start=validation_start,
            validation_end=validation_end,
            test_start=test_start,
            test_end=test_end,
        )

        folds.append(fold)

        fold_number += 1

    # -------------------------------------------------------------
    # SUMMARY
    # -------------------------------------------------------------

    tested_indices = []

    for fold in folds:

        tested_indices.extend(
            range(
                fold["testing"]["start_index"],
                fold["testing"]["end_index_exclusive"],
            )
        )

    unique_tested_indices = sorted(
        set(tested_indices)
    )

    overlapping_test_indices = (
        len(tested_indices)
        != len(unique_tested_indices)
    )

    if folds:

        first_test_index = (
            folds[0]["testing"]["start_index"]
        )

        final_test_index = (
            folds[-1]["testing"]["end_index_exclusive"]
            - 1
        )

        first_test_timestamp = _normalise_timestamp(
            data[first_test_index].timestamp
        )

        final_test_timestamp = _normalise_timestamp(
            data[final_test_index].timestamp
        )

    else:

        first_test_timestamp = None
        final_test_timestamp = None

    status = (
        "READY"
        if folds
        else "INSUFFICIENT_HISTORY"
    )

    return {
        "engine": ENGINE_NAME,

        "version": ENGINE_VERSION,

        "status": status,

        "instrument": data[0].symbol.strip().upper(),

        "timeframe": data[0].timeframe.strip().upper(),

        "summary": {
            "historical_candles": total_candles,

            "folds_created": len(folds),

            "mode": mode,

            "training_window_size": train_size,

            "validation_window_size": validation_size,

            "test_window_size": test_size,

            "step_size": step_size,

            "embargo_gap_size": gap_size,

            "unique_test_candles": len(
                unique_tested_indices
            ),

            "test_windows_overlap": overlapping_test_indices,

            "first_test_timestamp": first_test_timestamp,

            "final_test_timestamp": final_test_timestamp,
        },

        "folds": folds,

        "configuration": {
            "shuffle_enabled": False,

            "chronological_partitioning": True,

            "training_validation_gap": gap_size,

            "validation_testing_gap": gap_size,

            "overlapping_test_windows_allowed": False,

            "historical_data_only": True,
        },

        "integrity": {
            "folds_created": len(folds),

            "all_folds_chronological": all(
                fold["integrity"]["chronological_order_valid"]
                for fold in folds
            ),

            "test_windows_non_overlapping": (
                not overlapping_test_indices
            ),

            "future_data_used_for_training": False,
        },

        "limitations": [
            "This engine partitions data but does not train models.",

            "Validation data must not be treated as unseen final test data.",

            "Test windows are chronological and non-overlapping.",

            "Embargo gaps do not automatically eliminate every form of leakage.",

            "Feature calculations must still use only information available at each timestamp.",

            "The gap should account for the information horizon of the evaluation process.",

            "Results depend on the supplied historical data.",

            "No signals, trading instructions or predictions are generated.",

            "No broker connection or live execution is included.",
        ],
    }


# ---------------------------------------------------------------------
# DESCRIPTIVE ALIAS
# ---------------------------------------------------------------------

def generate_walk_forward_validation(
    candles: Sequence[Candle],
    config: WalkForwardConfig,
) -> Dict[str, Any]:

    return create_walk_forward_splits(
        candles=candles,
        config=config,
    )