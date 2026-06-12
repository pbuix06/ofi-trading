"""
hftbacktest 2.4.4 factory for Bybit linear-perp backtesting.

Key model choices (see CLAUDE.md for cost numbers):
  - power_prob_queue_model(3): pessimistic queue position (cubed probability)
  - no_partial_fill_exchange: orders only report a fill when the FULL qty is matched
  - trading_value_fee_model: Bybit non-VIP maker rebate + taker fee
  - latency_offset(-30 ms): shifts feed local_ts to simulate a Singapore server
    rather than the Tardis Tokyo capture machine

Usage::

    from backtest.engine import build_backtest
    from numba import njit

    @njit
    def strategy(hbt):
        while hbt.wait_next_feed(True, 60_000_000_000) != 1:
            ...  # ret=2 → feed event, ret=3 → order response

    hbt = build_backtest(["data/npz/bybit_BTCUSDT_2024-06-01.npz"])
    strategy(hbt)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from hftbacktest import BacktestAsset, HashMapMarketDepthBacktest

if TYPE_CHECKING:
    from hftbacktest.binding import HashMapMarketDepthBacktest as BacktestHandle

# ── Per-instrument constants ──────────────────────────────────────────────────

TICK_SIZES: dict[str, float] = {
    "BTCUSDT": 0.1,
    "ETHUSDT": 0.01,
}
LOT_SIZES: dict[str, float] = {
    "BTCUSDT": 0.001,
    "ETHUSDT": 0.01,
}

# Bybit non-VIP fee schedule (negative = rebate received by maker)
MAKER_FEE: float = -0.000025  # -0.0025%
TAKER_FEE: float = 0.00055  # +0.055%

# Feed local-timestamp correction: Tardis captures from Tokyo; we'd run from
# Singapore.  -30 ms makes our effective local_ts 30 ms earlier.
LATENCY_OFFSET_NS: int = -30_000_000


def build_backtest(
    data: list[str | np.ndarray],
    latency: str | np.ndarray | list[str] | None = None,
    entry_latency_ns: int = 30_000_000,
    resp_latency_ns: int = 30_000_000,
    tick_size: float = TICK_SIZES["BTCUSDT"],
    lot_size: float = LOT_SIZES["BTCUSDT"],
    initial_snapshot: str | np.ndarray | None = None,
    feed_latency_offset_ns: int = LATENCY_OFFSET_NS,
) -> BacktestHandle:
    """
    Build a single-asset ``HashMapMarketDepthBacktest`` for a Bybit linear perp.

    Args:
        data: List of npz file paths or pre-loaded event arrays produced by
              ``data.loaders.hftbacktest_loader.build_npz``.
        latency: Historical order-latency array (shape (N, 3), int64 columns
                 [timestamp_ns, entry_ns, response_ns]) or file path(s).
                 When ``None``, uses ``constant_order_latency(entry_latency_ns,
                 resp_latency_ns)``.
        entry_latency_ns: One-way latency (ns) for the constant-latency path.
                          Default 30 ms (Singapore → Bybit).
        resp_latency_ns: Return latency (ns) for the constant-latency path.
        tick_size: Minimum price increment (0.1 for BTCUSDT, 0.01 for ETHUSDT).
        lot_size: Minimum quantity increment (0.001 BTCUSDT, 0.01 ETHUSDT).
        initial_snapshot: Optional initial order-book snapshot array or file
                          path (bypasses the SOD snapshot in the data stream).
        feed_latency_offset_ns: Shift applied to all feed ``local_ts`` values.
                          Default ``LATENCY_OFFSET_NS`` (-30 ms), which simulates
                          a Singapore server vs the Tardis Tokyo capture machine.
                          Pass ``0`` when using synthetic test data whose
                          ``local_ts`` is already close to ``exch_ts``.

    Returns:
        JIT-compiled ``HashMapMarketDepthBacktest`` ready for use in a numba
        ``@njit`` strategy function.
    """
    asset = BacktestAsset()

    for item in data:
        if isinstance(item, str):
            asset.add_file(item)
        elif isinstance(item, np.ndarray):
            asset.add_data(item)
        else:
            raise TypeError(f"data items must be str or ndarray, got {type(item)}")

    if initial_snapshot is not None:
        asset.initial_snapshot(initial_snapshot)

    # Order latency model
    if latency is not None:
        asset.intp_order_latency(latency, latency_offset=feed_latency_offset_ns)
    else:
        asset.constant_order_latency(entry_latency_ns, resp_latency_ns)

    # Feed local-ts correction: Tardis Tokyo → Singapore (~-30 ms)
    asset.latency_offset(feed_latency_offset_ns)

    # Exchange model: pessimistic queue + no partials + Bybit fee schedule
    asset.power_prob_queue_model(3)
    asset.no_partial_fill_exchange()
    asset.trading_value_fee_model(MAKER_FEE, TAKER_FEE)
    asset.tick_size(tick_size)
    asset.lot_size(lot_size)

    return HashMapMarketDepthBacktest([asset])
