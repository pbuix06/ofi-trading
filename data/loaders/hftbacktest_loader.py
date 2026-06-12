"""
Convert self-collected Bybit Parquet data → hftbacktest npz.

Strategy: write temporary gzip CSVs in Tardis schema, then call
hftbacktest.data.utils.tardis.convert_fuse so we share the library's
tested event-ordering and snapshot logic.

Usage:
    from data.loaders.hftbacktest_loader import build_npz

    arr = build_npz(
        base_dir="data/parquet",
        symbol="BTCUSDT",
        date="2024-06-01",
        output="data/npz/bybit_BTCUSDT_2024-06-01.npz",
        tick_size=0.1,
        lot_size=0.001,
        base_latency=-30_000_000,   # ns; only fires if Tardis clock is ahead of exch
    )
"""

from __future__ import annotations

import gzip
import io
import logging
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from hftbacktest.data.utils.tardis import convert_fuse

from data.collectors._parquet import read_stream

log = logging.getLogger(__name__)

# Tardis CSV headers (must match schema exactly)
_TRADE_HEADER = "exchange,symbol,timestamp,local_timestamp,id,side,price,amount\n"
_DEPTH_HEADER = "exchange,symbol,timestamp,local_timestamp,is_snapshot,side,price,amount\n"
_TICKER_HEADER = (
    "exchange,symbol,timestamp,local_timestamp,ask_amount,ask_price,bid_price,bid_amount\n"
)


def _stream_to_gz_csv(df: pl.DataFrame, header: str, tmp_dir: Path, name: str) -> Path:
    """Write a Tardis-compatible gzipped CSV from a stream DataFrame."""
    out = tmp_dir / f"{name}.csv.gz"
    # Sort by exchange timestamp ascending (required by convert_fuse)
    df = df.sort("timestamp")

    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        gz.write(header.encode())
        for row in df.iter_rows():
            gz.write((",".join(str(v) for v in row) + "\n").encode())

    out.write_bytes(buf.getvalue())
    return out


def build_npz(
    base_dir: str | Path,
    symbol: str,
    date: str,
    output: str | Path | None = None,
    tick_size: float = 0.1,
    lot_size: float = 0.001,
    base_latency: float = -30_000_000,
    snapshot_mode: str = "ignore_sod",
) -> np.ndarray:
    """
    Load one day of self-collected Parquet data for *symbol* on *date*,
    convert to hftbacktest event array, optionally save as npz.

    Args:
        base_dir:      Root of the Parquet tree (e.g. "data/parquet").
        symbol:        Instrument symbol, e.g. "BTCUSDT".
        date:          Date string "YYYY-MM-DD".
        output:        If given, save the npz to this path.
        tick_size:     Minimum price increment (0.1 for BTCUSDT).
        lot_size:      Minimum quantity increment (0.001 for BTCUSDT).
        base_latency:  Nanosecond clock-skew correction passed to
                       correct_local_timestamp. Only takes effect when at least one
                       event has local_ts < exch_ts (Tardis machine clock ahead of
                       exchange). For typical Bybit Tardis data (positive feed latency)
                       this is a no-op. The -30 ms order-routing latency for live
                       trading is set via BacktestAsset(latency_offset=...) in Phase 2.
        snapshot_mode: Passed to convert_fuse; "ignore_sod" skips the
                       start-of-day snapshot added by Tardis.
    Returns:
        Structured numpy array with hftbacktest event_dtype.
    """
    day_dir = Path(base_dir) / "bybit" / symbol / date

    # Each stream may be split across many part files (streaming collector);
    # read_stream globs + concatenates and raises if a stream is missing.
    trades_df = read_stream(day_dir, "trades")
    depth_df = read_stream(day_dir, "depth")
    ticker_df = read_stream(day_dir, "book_ticker")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        trades_gz = _stream_to_gz_csv(trades_df, _TRADE_HEADER, tmp_dir, "trades")
        depth_gz = _stream_to_gz_csv(depth_df, _DEPTH_HEADER, tmp_dir, "depth")
        ticker_gz = _stream_to_gz_csv(ticker_df, _TICKER_HEADER, tmp_dir, "book_ticker")

        log.info("Running convert_fuse for %s %s (base_latency=%d μs)", symbol, date, base_latency)
        arr = convert_fuse(
            trades_filename=str(trades_gz),
            depth_filename=str(depth_gz),
            book_ticker_filename=str(ticker_gz),
            tick_size=tick_size,
            lot_size=lot_size,
            output_filename=str(output) if output else None,
            base_latency=float(base_latency),
            snapshot_mode=snapshot_mode,
        )

    log.info("Built %d events for %s %s", len(arr), symbol, date)
    return arr
