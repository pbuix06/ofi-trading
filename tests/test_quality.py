"""
Tests for the Phase-1 data-quality report.

The critical regression these guard: the streaming collector writes part files
(``depth-<session>-NNN.parquet``), not a single ``depth.parquet``.  The report
must read the stream via glob, or it silently reports 0 rows and fails every
real collection.
"""

from __future__ import annotations

import polars as pl

from data.quality import report

_T0_US = 1_700_000_000_000_000  # base exchange time (μs)


def _depth_row(ts_us: int, is_snap: bool, side: str, px: float, qty: float) -> dict:
    return {
        "exchange": "bybit",
        "symbol": "BTCUSDT",
        "timestamp": ts_us,
        "local_timestamp": ts_us + 1000,
        "is_snapshot": is_snap,
        "side": side,
        "price": px,
        "amount": qty,
    }


def _trade_row(ts_us: int, i: int) -> dict:
    return {
        "exchange": "bybit",
        "symbol": "BTCUSDT",
        "timestamp": ts_us,
        "local_timestamp": ts_us + 1000,
        "id": f"t{i}",
        "side": "buy",
        "price": 100.0,
        "amount": 0.1,
    }


def _ticker_row(ts_us: int) -> dict:
    return {
        "exchange": "bybit",
        "symbol": "BTCUSDT",
        "timestamp": ts_us,
        "local_timestamp": ts_us + 1000,
        "ask_amount": 1.0,
        "ask_price": 101.0,
        "bid_price": 100.0,
        "bid_amount": 1.0,
    }


def _write_day(day_dir, *, snapshot_bids, snapshot_asks):
    day_dir.mkdir(parents=True)
    # Depth split across two part files, named out of order on purpose.
    snap = [_depth_row(_T0_US, True, "bid", px, q) for px, q in snapshot_bids]
    snap += [_depth_row(_T0_US, True, "ask", px, q) for px, q in snapshot_asks]
    pl.DataFrame(snap).write_parquet(day_dir / "depth-S-000000.parquet")
    deltas = [_depth_row(_T0_US + k * 100_000, False, "bid", 100.0, 1.0 + k) for k in range(1, 6)]
    pl.DataFrame(deltas).write_parquet(day_dir / "depth-S-000001.parquet")
    # Trades + tickers, also as parts.
    pl.DataFrame([_trade_row(_T0_US + k, k) for k in range(5)]).write_parquet(
        day_dir / "trades-S-000000.parquet"
    )
    pl.DataFrame([_ticker_row(_T0_US + k) for k in range(5)]).write_parquet(
        day_dir / "book_ticker-S-000000.parquet"
    )


class TestQualityReadsPartFiles:
    def test_counts_rows_across_parts(self, tmp_path):
        day_dir = tmp_path / "bybit" / "BTCUSDT" / "2024-06-01"
        _write_day(
            day_dir,
            snapshot_bids=[(100.0, 1.0), (99.0, 2.0)],
            snapshot_asks=[(101.0, 1.0), (102.0, 2.0)],
        )
        r = report(str(tmp_path), "BTCUSDT", "2024-06-01")
        # 4 snapshot rows + 5 delta rows = 9 depth rows; both parts must be read.
        assert r.depth_rows == 9
        assert r.trade_rows == 5
        assert r.ticker_rows == 5
        assert "depth stream missing" not in r.warnings

    def test_crossed_book_flagged(self, tmp_path):
        day_dir = tmp_path / "bybit" / "BTCUSDT" / "2024-06-01"
        # best_bid 105 >= best_ask 101 → crossed snapshot.
        _write_day(
            day_dir,
            snapshot_bids=[(105.0, 1.0)],
            snapshot_asks=[(101.0, 1.0)],
        )
        r = report(str(tmp_path), "BTCUSDT", "2024-06-01")
        assert r.crossed_book_count == 1

    def test_missing_streams_fail_gracefully(self, tmp_path):
        day_dir = tmp_path / "bybit" / "BTCUSDT" / "2024-06-01"
        day_dir.mkdir(parents=True)  # empty day
        r = report(str(tmp_path), "BTCUSDT", "2024-06-01")
        assert r.depth_rows == 0
        assert not r.ok
        assert "depth stream missing" in r.warnings
