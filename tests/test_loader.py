"""
Unit tests for the hftbacktest loader.

Builds minimal synthetic Parquet files (one trade, one depth snapshot, one
ticker row) and verifies that build_npz produces a valid event array with
the correct dtype, event types, and timestamp ordering.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hftbacktest.data.utils.tardis import (
    DEPTH_EVENT,
    TRADE_EVENT,
    event_dtype,
)

from data.collectors._parquet import BOOK_TICKER_SCHEMA, DEPTH_SCHEMA, TRADE_SCHEMA
from data.loaders.hftbacktest_loader import build_npz

SYMBOL = "BTCUSDT"
DATE = "2024-06-01"
EXCH_TS_US = 1_717_200_000_000_000  # 2024-06-01 00:00:00 UTC in μs
LOCAL_TS_US = EXCH_TS_US + 1_000  # 1 ms later


def _write_parquet(tmp_path: Path) -> None:
    day = tmp_path / "bybit" / SYMBOL / DATE
    day.mkdir(parents=True)

    # ── trades ────────────────────────────────────────────────────────────
    trades = pa.Table.from_pylist(
        [
            {
                "exchange": "bybit",
                "symbol": SYMBOL,
                "timestamp": EXCH_TS_US,
                "local_timestamp": LOCAL_TS_US,
                "id": "trade-001",
                "side": "buy",
                "price": 29000.0,
                "amount": 0.001,
            }
        ],
        schema=TRADE_SCHEMA,
    )
    pq.write_table(trades, day / "trades.parquet")

    # ── depth (snapshot at time T, one bid + one ask) ─────────────────────
    depth_rows = [
        {
            "exchange": "bybit",
            "symbol": SYMBOL,
            "timestamp": EXCH_TS_US + 500_000,  # 0.5s later
            "local_timestamp": LOCAL_TS_US + 500_000,
            "is_snapshot": True,
            "side": "bid",
            "price": 28999.0,
            "amount": 1.5,
        },
        {
            "exchange": "bybit",
            "symbol": SYMBOL,
            "timestamp": EXCH_TS_US + 500_000,
            "local_timestamp": LOCAL_TS_US + 500_000,
            "is_snapshot": True,
            "side": "ask",
            "price": 29001.0,
            "amount": 0.5,
        },
    ]
    pq.write_table(pa.Table.from_pylist(depth_rows, schema=DEPTH_SCHEMA), day / "depth.parquet")

    # ── book_ticker ───────────────────────────────────────────────────────
    ticker = pa.Table.from_pylist(
        [
            {
                "exchange": "bybit",
                "symbol": SYMBOL,
                "timestamp": EXCH_TS_US + 1_000_000,
                "local_timestamp": LOCAL_TS_US + 1_000_000,
                "ask_amount": 0.5,
                "ask_price": 29001.0,
                "bid_price": 28999.0,
                "bid_amount": 1.5,
            }
        ],
        schema=BOOK_TICKER_SCHEMA,
    )
    pq.write_table(ticker, day / "book_ticker.parquet")


def test_build_npz_returns_ndarray(tmp_path):
    _write_parquet(tmp_path)
    arr = build_npz(tmp_path, SYMBOL, DATE)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == event_dtype


def test_build_npz_nonempty(tmp_path):
    _write_parquet(tmp_path)
    arr = build_npz(tmp_path, SYMBOL, DATE)
    assert len(arr) > 0


def test_build_npz_contains_trade_event(tmp_path):
    _write_parquet(tmp_path)
    arr = build_npz(tmp_path, SYMBOL, DATE)
    trade_mask = (arr["ev"] & 0x0F) == TRADE_EVENT
    assert trade_mask.any(), "No TRADE_EVENT found in output"


def test_build_npz_contains_depth_event(tmp_path):
    # convert_fuse's FuseMarketDepth emits DEPTH_EVENT (1) for all depth
    # levels (snapshot and incremental alike) in the fused output.
    _write_parquet(tmp_path)
    arr = build_npz(tmp_path, SYMBOL, DATE)
    depth_mask = (arr["ev"] & 0x0F) == DEPTH_EVENT
    assert depth_mask.any(), "No DEPTH_EVENT found in output"


def test_build_npz_timestamps_ordered(tmp_path):
    _write_parquet(tmp_path)
    arr = build_npz(tmp_path, SYMBOL, DATE)
    assert np.all(arr["exch_ts"][1:] >= arr["exch_ts"][:-1]), "exch_ts not monotone"


def test_build_npz_saves_file(tmp_path):
    _write_parquet(tmp_path)
    out = tmp_path / "test_out.npz"
    build_npz(tmp_path, SYMBOL, DATE, output=out)
    assert out.exists()
    loaded = np.load(str(out))
    assert "data" in loaded or len(loaded.files) > 0


def test_build_npz_missing_file_raises(tmp_path):
    # Don't write any parquet — should raise FileNotFoundError
    with pytest.raises(FileNotFoundError):
        build_npz(tmp_path, SYMBOL, DATE)


def test_build_npz_base_latency_no_effect_when_feed_latency_positive(tmp_path):
    # correct_local_timestamp only fires when min(local_ts - exch_ts) < 0.
    # In our synthetic data local_ts is always ahead of exch_ts, so the
    # clock-skew branch never triggers and both calls produce identical arrays.
    # This test documents that expected no-op behaviour.
    _write_parquet(tmp_path)
    arr_default = build_npz(tmp_path, SYMBOL, DATE)  # base_latency=-30_000_000
    arr_zero = build_npz(tmp_path, SYMBOL, DATE, base_latency=0)
    np.testing.assert_array_equal(arr_default["local_ts"], arr_zero["local_ts"])
