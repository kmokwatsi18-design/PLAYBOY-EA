
"""PLAYBOY EA - Historical CSV Import Tests."""

import pytest

from backend.core.market_data import (
    parse_csv_candles,
    load_candles_csv,
    validate_candles,
)


VALID_CSV = """timestamp,open,high,low,close,volume
2026-01-01T00:00:00Z,100,105,98,103,120
2026-01-01T00:05:00Z,103,108,101,106,150
"""


def test_valid_csv_import():
    candles = parse_csv_candles(
        VALID_CSV,
        "EURUSD",
        "M5",
    )

    assert len(candles) == 2
    assert candles[0].symbol == "EURUSD"
    assert candles[0].timeframe == "M5"
    assert candles[0].open == 100
    assert candles[0].high == 105
    assert candles[0].low == 98
    assert candles[0].close == 103
    assert candles[0].volume == 120


def test_timestamp_is_normalized_to_utc():
    candles = parse_csv_candles(
        VALID_CSV,
        "EURUSD",
        "M5",
    )

    assert candles[0].timestamp.endswith("+00:00")


def test_csv_without_volume_defaults_to_zero():
    data = """timestamp,open,high,low,close
2026-01-01T00:00:00Z,100,105,98,103
"""

    candles = parse_csv_candles(data, "XAUUSD", "M1")

    assert candles[0].volume == 0.0


def test_blank_volume_defaults_to_zero():
    data = """timestamp,open,high,low,close,volume
2026-01-01T00:00:00Z,100,105,98,103,
"""

    candles = parse_csv_candles(data, "XAUUSD", "M1")

    assert candles[0].volume == 0.0


def test_empty_csv_is_rejected():
    with pytest.raises(ValueError):
        parse_csv_candles("", "EURUSD", "M5")


def test_missing_required_column_is_rejected():
    data = """timestamp,open,high,low,close
2026-01-01T00:00:00Z,100,105,98,103
"""

    with pytest.raises(ValueError, match="missing required columns"):
        parse_csv_candles(
            "timestamp,open,high,close\n"
            "2026-01-01T00:00:00Z,100,105,103\n",
            "EURUSD",
            "M5",
        )


def test_duplicate_columns_are_rejected():
    data = """timestamp,open,high,low,close,close
2026-01-01T00:00:00Z,100,105,98,103,103
"""

    with pytest.raises(ValueError, match="duplicate"):
        parse_csv_candles(data, "EURUSD", "M5")


def test_invalid_price_data_is_rejected():
    data = """timestamp,open,high,low,close
2026-01-01T00:00:00Z,100,95,98,103
"""

    with pytest.raises(ValueError, match="Invalid CSV row"):
        parse_csv_candles(data, "EURUSD", "M5")


def test_non_finite_prices_are_rejected():
    data = """timestamp,open,high,low,close
2026-01-01T00:00:00Z,nan,105,98,103
"""

    with pytest.raises(ValueError, match="Invalid CSV row"):
        parse_csv_candles(data, "EURUSD", "M5")


def test_timezone_free_timestamp_is_rejected():
    data = """timestamp,open,high,low,close
2026-01-01T00:00:00,100,105,98,103
"""

    with pytest.raises(ValueError, match="timezone"):
        parse_csv_candles(data, "EURUSD", "M5")


def test_out_of_order_candles_are_rejected():
    data = """timestamp,open,high,low,close
2026-01-01T00:05:00Z,100,105,98,103
2026-01-01T00:00:00Z,103,108,101,106
"""

    with pytest.raises(ValueError, match="chronological"):
        parse_csv_candles(data, "EURUSD", "M5")


def test_equivalent_utc_timestamps_are_rejected():
    data = """timestamp,open,high,low,close
2026-01-01T00:00:00Z,100,105,98,103
2026-01-01T02:00:00+02:00,103,108,101,106
"""

    with pytest.raises(ValueError, match="chronological"):
        parse_csv_candles(data, "EURUSD", "M5")


def test_unsupported_timeframe_is_rejected():
    with pytest.raises(ValueError, match="Unsupported timeframe"):
        parse_csv_candles(VALID_CSV, "EURUSD", "M2")


def test_invalid_symbol_is_rejected():
    with pytest.raises(ValueError, match="Invalid symbol"):
        parse_csv_candles(VALID_CSV, "EUR/USD!", "M5")


def test_extra_csv_fields_are_rejected():
    data = """timestamp,open,high,low,close
2026-01-01T00:00:00Z,100,105,98,103,EXTRA
"""

    with pytest.raises(ValueError, match="too many fields"):
        parse_csv_candles(data, "EURUSD", "M5")


def test_empty_candle_dataset_is_rejected():
    data = "timestamp,open,high,low,close\n"

    with pytest.raises(ValueError, match="no candle records"):
        parse_csv_candles(data, "EURUSD", "M5")


def test_mixed_market_series_is_rejected():
    from backend.core.market_data import Candle

    candles = [
        Candle(
            "EURUSD", "M5",
            "2026-01-01T00:00:00Z",
            100, 105, 98, 103, 100,
        ),
        Candle(
            "GBPUSD", "M5",
            "2026-01-01T00:05:00Z",
            100, 105, 98, 103, 100,
        ),
    ]

    with pytest.raises(ValueError, match="one symbol and timeframe"):
        validate_candles(candles)


def test_csv_file_loading(tmp_path):
    csv_file = tmp_path / "historical_data.csv"
    csv_file.write_text(VALID_CSV, encoding="utf-8")

    candles = load_candles_csv(
        csv_file,
        "XAUUSD",
        "M15",
    )

    assert len(candles) == 2
    assert candles[0].symbol == "XAUUSD"
    assert candles[0].timeframe == "M15"
