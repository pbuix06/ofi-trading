"""
Rotating daily Parquet writer.

Schemas mirror Tardis.dev's CSV format (timestamps in microseconds) so
data/loaders/hftbacktest_loader.py can call convert_fuse directly.

Partitioning:  {base_dir}/{exchange}/{symbol}/{YYYY-MM-DD}/{stream}.parquet
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

# ── Tardis-compatible PyArrow schemas ────────────────────────────────────────

DEPTH_SCHEMA = pa.schema(
    [
        pa.field("exchange", pa.string()),
        pa.field("symbol", pa.string()),
        pa.field("timestamp", pa.int64()),  # microseconds
        pa.field("local_timestamp", pa.int64()),  # microseconds
        pa.field("is_snapshot", pa.bool_()),
        pa.field("side", pa.string()),  # "bid" | "ask"
        pa.field("price", pa.float64()),
        pa.field("amount", pa.float64()),
    ]
)

TRADE_SCHEMA = pa.schema(
    [
        pa.field("exchange", pa.string()),
        pa.field("symbol", pa.string()),
        pa.field("timestamp", pa.int64()),
        pa.field("local_timestamp", pa.int64()),
        pa.field("id", pa.string()),
        pa.field("side", pa.string()),  # "buy" | "sell"
        pa.field("price", pa.float64()),
        pa.field("amount", pa.float64()),
    ]
)

BOOK_TICKER_SCHEMA = pa.schema(
    [
        pa.field("exchange", pa.string()),
        pa.field("symbol", pa.string()),
        pa.field("timestamp", pa.int64()),
        pa.field("local_timestamp", pa.int64()),
        pa.field("ask_amount", pa.float64()),
        pa.field("ask_price", pa.float64()),
        pa.field("bid_price", pa.float64()),
        pa.field("bid_amount", pa.float64()),
    ]
)

_SCHEMAS = {
    "depth": DEPTH_SCHEMA,
    "trades": TRADE_SCHEMA,
    "book_ticker": BOOK_TICKER_SCHEMA,
}

_STREAM_NAMES = list(_SCHEMAS.keys())


class DailyParquetWriter:
    """
    Thread-safe, rotating writer.  Call append() from the async collector;
    rotate() is triggered automatically when the UTC date changes.
    """

    def __init__(self, base_dir: str | Path, exchange: str, symbol: str) -> None:
        self._base = Path(base_dir)
        self._exchange = exchange
        self._symbol = symbol
        self._lock = threading.Lock()
        self._current_date: str | None = None
        self._buffers: dict[str, list] = {s: [] for s in _STREAM_NAMES}
        self._flush_every = {
            "depth": 20_000,   # ~30s at 630 rows/s
            "trades": 1_000,   # ~2min at ~8 rows/s
            "book_ticker": 500,  # ~2min at ~4 rows/s
        }
        # Each flush writes a fresh, self-contained part file — never re-reads the
        # day's data (the old read+concat-on-every-flush was O(n²) and could
        # corrupt the whole day on a hard kill).  A per-process session id keeps
        # part names unique across restarts; per-stream counters order the parts.
        self._session = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
        self._counters: dict[str, int] = {s: 0 for s in _STREAM_NAMES}

    def append_depth(self, rows: list[dict]) -> None:
        self._append("depth", rows)

    def append_trades(self, rows: list[dict]) -> None:
        self._append("trades", rows)

    def append_book_ticker(self, rows: list[dict]) -> None:
        self._append("book_ticker", rows)

    def flush(self) -> None:
        with self._lock:
            self._flush_all()

    def close(self) -> None:
        """Flush all buffered rows (alias for :meth:`flush` — parts are atomic)."""
        self.flush()

    # ── internals ────────────────────────────────────────────────────────────

    def _append(self, stream: str, rows: list[dict]) -> None:
        if not rows:
            return
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        with self._lock:
            if self._current_date is not None and today != self._current_date:
                self._flush_all()  # rotate
            self._current_date = today
            self._buffers[stream].extend(rows)
            if len(self._buffers[stream]) >= self._flush_every[stream]:
                self._write_stream(stream)

    def _flush_all(self) -> None:
        for stream in _STREAM_NAMES:
            if self._buffers[stream]:
                self._write_stream(stream)

    def _write_stream(self, stream: str) -> None:
        rows = self._buffers[stream]
        if not rows:
            return
        schema = _SCHEMAS[stream]
        out_dir = self._base / self._exchange / self._symbol / self._current_date
        out_dir.mkdir(parents=True, exist_ok=True)

        counter = self._counters[stream]
        out_path = out_dir / f"{stream}-{self._session}-{counter:06d}.parquet"
        table = pa.Table.from_pylist(rows, schema=schema)
        pq.write_table(table, out_path, compression="snappy")

        self._counters[stream] = counter + 1
        self._buffers[stream] = []


# ── Readers ───────────────────────────────────────────────────────────────────


def stream_part_paths(day_dir: str | Path, stream: str) -> list[Path]:
    """
    Sorted Parquet parts for a stream in a day directory.

    Matches both the streaming part files (``depth-<session>-NNNNNN.parquet``)
    and any legacy single ``depth.parquet`` — sorted names replay in write order.
    """
    return sorted(Path(day_dir).glob(f"{stream}*.parquet"))


def read_stream(day_dir: str | Path, stream: str) -> pl.DataFrame:
    """
    Read all parts of a stream for one day into a single DataFrame.

    Raises ``FileNotFoundError`` if no parts exist.  Callers that need temporal
    order should sort by ``timestamp`` (the OFI reconstruction already does).
    """
    paths = stream_part_paths(day_dir, stream)
    if not paths:
        raise FileNotFoundError(f"No '{stream}' parquet parts in {day_dir}")
    return pl.concat([pl.read_parquet(p) for p in paths], how="vertical")
