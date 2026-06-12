"""
Build the OFI research dataset from collected depth data.

The collector / Tardis store depth as *incremental* updates (one row per
``(side, price, amount)`` change, with an ``is_snapshot`` flag for full-book
refreshes — see ``data/collectors/_parquet.py``).  OFI features need a
*multi-level book snapshot* time series instead, so this module replays the
deltas and samples the top ``n_levels`` of each side onto a fixed time grid.

OFI is then computed between consecutive grid snapshots — the standard
resampled-book construction from Cont-Cucuringu-Zohren — by
``research.features.compute_feature_frame``.

Pipeline::

    depth.parquet ──reconstruct_book_snapshots──▶ book frame
                  ──compute_feature_frame──▶ features + labels
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from data.collectors._parquet import read_stream
from research.features import compute_feature_frame


def _top_levels(
    bids: dict[float, float],
    asks: dict[float, float],
    ts_ns: int,
    n_levels: int,
) -> dict[str, float]:
    """Snapshot the best ``n_levels`` of each side into a flat row dict."""
    bid_items = sorted(bids.items(), key=lambda kv: -kv[0])[:n_levels]  # high → low
    ask_items = sorted(asks.items(), key=lambda kv: kv[0])[:n_levels]  # low → high

    row: dict[str, float] = {"ts_ns": ts_ns}
    for k in range(n_levels):
        if k < len(bid_items):
            row[f"bid_px_{k}"], row[f"bid_qty_{k}"] = bid_items[k]
        else:
            row[f"bid_px_{k}"], row[f"bid_qty_{k}"] = 0.0, 0.0
        if k < len(ask_items):
            row[f"ask_px_{k}"], row[f"ask_qty_{k}"] = ask_items[k]
        else:
            row[f"ask_px_{k}"], row[f"ask_qty_{k}"] = 0.0, 0.0
    return row


def reconstruct_book_snapshots(
    depth: pl.DataFrame,
    n_levels: int = 5,
    sample_ns: int = 1_000_000_000,
) -> pl.DataFrame:
    """
    Replay incremental depth updates into a grid-sampled multi-level book.

    Args:
        depth: Tardis/collector depth frame with columns ``timestamp`` (μs),
               ``is_snapshot`` (bool), ``side`` ("bid"/"ask"), ``price``,
               ``amount``.
        n_levels: Number of book levels per side to retain (column 0 = best).
        sample_ns: Grid spacing in nanoseconds (default 1 s).

    Returns:
        Polars frame with ``ts_ns`` and ``{bid,ask}_{px,qty}_0..n_levels-1``,
        one row per grid point once both sides are populated.  A snapshot at
        grid time ``G`` reflects every update strictly before ``G``.
    """
    if depth.height == 0:
        return pl.DataFrame()

    df = depth.sort("timestamp")
    ts_us = df["timestamp"].to_numpy()
    is_snap = df["is_snapshot"].to_numpy()
    side = df["side"].to_numpy()
    price = df["price"].to_numpy()
    amount = df["amount"].to_numpy()

    sample_us = sample_ns // 1000
    bids: dict[float, float] = {}
    asks: dict[float, float] = {}
    rows: list[dict[str, float]] = []
    cur_snap_ts: int | None = None
    next_grid = (int(ts_us[0]) // sample_us) * sample_us + sample_us

    def _ready() -> bool:
        return len(bids) >= n_levels and len(asks) >= n_levels

    for i in range(ts_us.shape[0]):
        t = int(ts_us[i])
        # Emit any grid points reached before applying this event.
        while t >= next_grid:
            if _ready():
                rows.append(_top_levels(bids, asks, next_grid * 1000, n_levels))
            next_grid += sample_us

        book = bids if side[i] == "bid" else asks
        if is_snap[i]:
            if cur_snap_ts != t:  # start of a new full-book snapshot → clear stale
                bids.clear()
                asks.clear()
                cur_snap_ts = t
                book = bids if side[i] == "bid" else asks
            book[float(price[i])] = float(amount[i])
        else:
            if amount[i] == 0.0:
                book.pop(float(price[i]), None)
            else:
                book[float(price[i])] = float(amount[i])

    if _ready():
        rows.append(_top_levels(bids, asks, next_grid * 1000, n_levels))

    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows)


def build_dataset(
    base_dir: str | Path,
    symbol: str,
    date: str,
    n_levels: int = 5,
    sample_ns: int = 1_000_000_000,
    horizon: int = 1,
    depth_scale: float | None = None,
) -> pl.DataFrame:
    """
    Load one day of depth Parquet and return the OFI feature/label frame.

    Args:
        base_dir: Root of the Parquet tree (e.g. ``data/parquet``).
        symbol: Instrument symbol, e.g. ``"BTCUSDT"``.
        date: ``"YYYY-MM-DD"``.
        n_levels: Book levels per side for the multi-level OFI.
        sample_ns: Grid spacing in nanoseconds.
        horizon: Forward-return label horizon in grid rows.
        depth_scale: Fixed integrated-OFI normalisation (pass a constant
                     estimated on a reference window to avoid per-fold
                     look-ahead through the scale).

    Returns:
        Feature frame from ``compute_feature_frame``.
    """
    day_dir = Path(base_dir) / "bybit" / symbol / date
    depth = read_stream(day_dir, "depth")  # globs all depth-*.parquet parts
    book = reconstruct_book_snapshots(depth, n_levels=n_levels, sample_ns=sample_ns)
    if book.height == 0:
        raise ValueError(f"No complete book snapshots reconstructed for {symbol} {date}")
    return compute_feature_frame(book, horizon=horizon, depth_scale=depth_scale)


def label_end_indices(n_rows: int, horizon: int) -> np.ndarray:
    """
    Label-end index per observation for purged CV: ``min(i + horizon, n-1)``.

    A forward return over ``horizon`` grid rows means observation ``i``'s label
    depends on data through row ``i + horizon``; this array feeds
    ``PurgedKFold`` / ``CombinatorialPurgedKFold``.
    """
    return np.minimum(np.arange(n_rows) + horizon, n_rows - 1)


# Seconds in a 365.25-day year (crypto trades 24/7).
_SECONDS_PER_YEAR = 365.25 * 24 * 60 * 60


def periods_per_year(sample_ns: int, horizon: int = 1) -> float:
    """
    Annualisation factor matching the dataset's return frequency.

    The CPCV gate annualises the median Sharpe by ``sqrt(periods_per_year)``, so
    this MUST match the bar spacing used to build the dataset — a mismatch
    silently rescales the ≥1.5 gate.  Pass the same ``sample_ns`` given to
    :func:`build_dataset`; ``horizon`` accounts for multi-bar return labels.

    Example: ``sample_ns=1_000_000_000`` (1 s), ``horizon=1`` → ~31.6 M.
    """
    seconds_per_period = (sample_ns / 1e9) * horizon
    return _SECONDS_PER_YEAR / seconds_per_period
