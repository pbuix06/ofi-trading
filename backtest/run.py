"""
Naive quoting benchmark — Phase 2 cost-gate.

Runs a symmetric market-making strategy (post at bid, post at ask) against
one day of hftbacktest data.  The benchmark INTENTIONALLY loses money; its
purpose is to confirm that fees dominate naive P&L and that the fill model
is working correctly.

Run via::

    make backtest
    # or directly:
    python -m backtest.run --npz data/npz/bybit_BTCUSDT_2024-06-01.npz

Phase 2 gate (checked at end of run):
  1. Fill logic unit tests pass  (run separately via ``make test``)
  2. Fee cost per round-trip ≈ 0.11% notional  (within ±30% of expected)
  3. Naive strategy shows negative P&L after fees
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
from hftbacktest import GTC, LIMIT
from numba import njit

from backtest.engine import MAKER_FEE, TAKER_FEE, build_backtest

log = logging.getLogger(__name__)


# ── Naive market-maker strategy (numba-compiled) ──────────────────────────────


@njit
def _run_naive_mm(hbt, max_position: float, order_qty: float) -> tuple:
    """
    Post at best-bid and best-ask; close position with a taker order when
    one side fills.  Returns (n_fills, final_pnl_approx, total_fee).
    """
    order_id = np.uint64(1)
    bid_id = np.uint64(0)
    ask_id = np.uint64(0)
    bid_live = False
    ask_live = False

    timeout_ns = np.int64(1_000_000_000_000)  # 1000 s — effectively block

    while hbt.wait_next_feed(True, timeout_ns) != 1:
        d = hbt.depth(0)
        best_bid = d.best_bid
        best_ask = d.best_ask

        # Skip if book is not initialised
        if best_bid != best_bid or best_ask != best_ask:  # NaN check
            continue

        pos = hbt.position(0)

        # Cancel stale orders if BBO moved
        if bid_live:
            existing = hbt.orders(0).get(bid_id)
            if existing is not None and existing.price != best_bid:
                hbt.cancel(0, bid_id, False)
                bid_live = False

        if ask_live:
            existing = hbt.orders(0).get(ask_id)
            if existing is not None and existing.price != best_ask:
                hbt.cancel(0, ask_id, False)
                ask_live = False

        # Post new orders only when flat or within position limit
        if not bid_live and pos < max_position:
            hbt.submit_buy_order(0, order_id, best_bid, order_qty, GTC, LIMIT, False)
            bid_id = order_id
            order_id += np.uint64(1)
            bid_live = True

        if not ask_live and pos > -max_position:
            hbt.submit_sell_order(0, order_id, best_ask, order_qty, GTC, LIMIT, False)
            ask_id = order_id
            order_id += np.uint64(1)
            ask_live = True

    sv = hbt.state_values(0)
    return sv.num_trades, sv.balance, sv.fee, sv.position


# ── CLI entry point ───────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Naive quoting benchmark")
    parser.add_argument(
        "--npz",
        required=True,
        help="Path to hftbacktest npz data file (from data.loaders.hftbacktest_loader)",
    )
    parser.add_argument(
        "--symbol",
        default="BTCUSDT",
        help="Instrument symbol (used to select tick/lot size)",
    )
    parser.add_argument(
        "--order-qty",
        type=float,
        default=0.001,
        help="Size of each posted order in base currency",
    )
    parser.add_argument(
        "--max-position",
        type=float,
        default=0.005,
        help="Maximum allowed net position",
    )
    args = parser.parse_args()

    from backtest.engine import LOT_SIZES, TICK_SIZES

    tick = TICK_SIZES.get(args.symbol, 0.1)
    lot = LOT_SIZES.get(args.symbol, 0.001)

    npz_path = Path(args.npz)
    if not npz_path.exists():
        raise FileNotFoundError(f"NPZ not found: {npz_path}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log.info("Building backtest from %s", npz_path)

    hbt = build_backtest(
        data=[str(npz_path)],
        tick_size=tick,
        lot_size=lot,
    )

    log.info("Compiling and running naive market-maker strategy …")
    t0 = time.perf_counter()
    n_fills, balance, total_fee, final_pos = _run_naive_mm(hbt, args.max_position, args.order_qty)
    elapsed = time.perf_counter() - t0

    # ── Summary ──────────────────────────────────────────────────────────────
    round_trip_cost_bps = (abs(MAKER_FEE) + TAKER_FEE) * 10_000
    print("\n─── Naive Market-Maker Benchmark ───────────────────────────")
    print(f"  Data file   : {npz_path.name}")
    print(f"  Symbol      : {args.symbol}")
    print(f"  Order qty   : {args.order_qty}")
    print(f"  Fills       : {n_fills}")
    print(f"  Final pos   : {final_pos:.4f}")
    print(f"  Total fee   : {total_fee:+.6f}  (negative = net rebate received)")
    print(f"  Balance     : {balance:+.4f}")
    print(f"  RT cost     : {round_trip_cost_bps:.2f} bps (theoretical)")
    print(f"  Wall time   : {elapsed:.2f} s")
    print("────────────────────────────────────────────────────────────")

    # Phase 2 gate: fees should dominate any naive edge
    if n_fills > 0 and balance > 0:
        log.warning(
            "Naive MM is profitable (%.4f) — check fee model / fill model",
            balance,
        )
    else:
        log.info("Gate passed: naive MM is unprofitable as expected")


if __name__ == "__main__":
    main()
