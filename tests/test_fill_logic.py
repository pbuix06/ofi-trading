"""
Fill-logic unit tests for the hftbacktest integration.

Each test builds a minimal event stream via convert_fuse, runs a tiny numba
@njit scenario against it, and asserts on the returned state values.  Running
inside @njit is required because HashMapMarketDepthBacktest is a numba jitclass.

Test coverage:
  1. Resting maker limit fills when a large sell trade sweeps the bid level
  2. Taker buy crossing the spread pays the taker fee (positive)
  3. No partial fill: small trade does not fill a large resting order
  4. Resting order not filled when trade is at a different price
"""

from __future__ import annotations

import gzip
import os

import numpy as np
import pytest
from hftbacktest import GTC, LIMIT
from hftbacktest.data.utils.tardis import convert_fuse
from numba import njit

from backtest.engine import MAKER_FEE, TAKER_FEE, build_backtest

# ── Timestamps (μs, Tardis format — convert_fuse multiplies by 1000 → ns) ────
_T0_US = 1_700_000_000_000_000  # 2023-11-14 22:13:20 UTC
_T1_US = _T0_US + 10_000_000  # +10 s depth update
_T2_US = _T0_US + 20_000_000  # +20 s trade event
_T2B_US = _T0_US + 21_000_000  # +21 s second trade (for partial-fill test)


# ── Test data helpers ─────────────────────────────────────────────────────────


def _write_gzip_csv(path: str, content: str) -> None:
    with gzip.open(path, "wt") as f:
        f.write(content)


def _build_npz(
    tmp_dir: str,
    bid_px: float,
    ask_px: float,
    book_qty: float,
    trade_rows: list[tuple],  # [(ts_us, side, px, qty), ...]
    extra_depth: list[tuple] | None = None,  # [(ts_us, is_snap, side, px, qty), ...]
    name: str = "out",
) -> str:
    """Build a minimal npz data file via convert_fuse."""
    depth_header = "exchange,symbol,timestamp,local_timestamp,is_snapshot,side,price,amount\n"
    depth_rows = [
        f"bybit,BTCUSDT,{_T0_US},{_T0_US + 1000},True,bid,{bid_px},{book_qty}\n",
        f"bybit,BTCUSDT,{_T0_US},{_T0_US + 1000},True,ask,{ask_px},{book_qty}\n",
    ]
    if extra_depth:
        for ts, is_snap, side, px, qty in extra_depth:
            snap_str = "True" if is_snap else "False"
            depth_rows.append(f"bybit,BTCUSDT,{ts},{ts + 1000},{snap_str},{side},{px},{qty}\n")

    trade_header = "exchange,symbol,timestamp,local_timestamp,id,side,price,amount\n"
    trade_rows_str = [
        f"bybit,BTCUSDT,{ts},{ts + 1000},t{i},{side},{px},{qty}\n"
        for i, (ts, side, px, qty) in enumerate(trade_rows)
    ]

    ticker_header = (
        "exchange,symbol,timestamp,local_timestamp," "ask_amount,ask_price,bid_price,bid_amount\n"
    )
    ticker_row = (
        f"bybit,BTCUSDT,{_T0_US + 5_000_000},{_T0_US + 5_000_001},"
        f"{book_qty},{ask_px},{bid_px},{book_qty}\n"
    )

    depth_path = os.path.join(tmp_dir, f"{name}_depth.csv.gz")
    trade_path = os.path.join(tmp_dir, f"{name}_trade.csv.gz")
    tick_path = os.path.join(tmp_dir, f"{name}_tick.csv.gz")
    out_path = os.path.join(tmp_dir, f"{name}.npz")

    _write_gzip_csv(depth_path, depth_header + "".join(depth_rows))
    _write_gzip_csv(trade_path, trade_header + "".join(trade_rows_str))
    _write_gzip_csv(tick_path, ticker_header + ticker_row)

    convert_fuse(
        trades_filename=trade_path,
        depth_filename=depth_path,
        book_ticker_filename=tick_path,
        tick_size=0.1,
        lot_size=0.001,
        output_filename=out_path,
        base_latency=0,
        snapshot_mode="process",
    )
    return out_path


# ── Numba @njit scenario runners ──────────────────────────────────────────────


@njit
def _run_submit_first_feed(hbt, price: float, qty: float, buy: bool) -> tuple:
    """
    Submit one order (buy or sell limit) on the very first feed event, then
    run to end of data.

    Returns:
        (position, fee, num_trades)
    """
    submitted = False
    while hbt.wait_next_feed(True, 1_000_000_000_000_000) != 1:
        if not submitted:
            if buy:
                hbt.submit_buy_order(0, np.uint64(1), price, qty, GTC, LIMIT, False)
            else:
                hbt.submit_sell_order(0, np.uint64(1), price, qty, GTC, LIMIT, False)
            submitted = True
    sv = hbt.state_values(0)
    return sv.position, sv.fee, sv.num_trades


@njit
def _run_check_no_fill_then_fill(hbt, price: float, qty: float) -> tuple:
    """
    Submit a large buy limit, run through a SMALL sell trade (should NOT fill),
    capture interim state, then run through a LARGE sell trade (should fill).

    Returns:
        (pos_after_small, n_trades_after_small, pos_after_large, n_trades_after_large, fee)
    """
    submitted = False
    checked_small = False
    pos_after_small = 0.0
    n_trades_after_small = 0

    while hbt.wait_next_feed(True, 1_000_000_000_000_000) != 1:
        if not submitted:
            hbt.submit_buy_order(0, np.uint64(1), price, qty, GTC, LIMIT, False)
            submitted = True
        sv = hbt.state_values(0)
        ts = hbt.current_timestamp

        # Capture state after the first (small) trade
        if not checked_small and sv.num_trades == 0 and ts > 1_700_020_000_000_000_000:
            pos_after_small = sv.position
            n_trades_after_small = sv.num_trades
            checked_small = True

    sv = hbt.state_values(0)
    return pos_after_small, n_trades_after_small, sv.position, sv.num_trades, sv.fee


# ── Tests ─────────────────────────────────────────────────────────────────────


class TestMakerFill:
    def test_resting_buy_fills_on_large_sell_trade(self, tmp_path):
        """
        A resting limit buy at best bid fills when a sell trade sweeps the
        level.  Position changes and fee is the maker REBATE (negative).
        """
        order_qty = 0.01
        bid_px = 50000.0
        npz = _build_npz(
            str(tmp_path),
            bid_px=bid_px,
            ask_px=50001.0,
            book_qty=5.0,
            trade_rows=[(_T2_US, "sell", bid_px, 100.0)],  # huge sell sweeps bid
        )
        hbt = build_backtest(
            [npz],
            entry_latency_ns=10_000_000,
            resp_latency_ns=10_000_000,
            feed_latency_offset_ns=0,
        )
        pos, fee, n_trades = _run_submit_first_feed(hbt, bid_px, order_qty, buy=True)

        assert n_trades == 1, f"expected 1 fill, got {n_trades}"
        assert pos == pytest.approx(order_qty, abs=1e-9)
        # Fee is maker rebate (negative): notional × MAKER_FEE
        expected_fee = MAKER_FEE * bid_px * order_qty
        assert fee == pytest.approx(expected_fee, rel=0.02)
        assert fee < 0, "maker rebate must be negative"

    def test_resting_sell_fills_on_large_buy_trade(self, tmp_path):
        ask_px = 50001.0
        order_qty = 0.01
        npz = _build_npz(
            str(tmp_path),
            bid_px=50000.0,
            ask_px=ask_px,
            book_qty=5.0,
            trade_rows=[(_T2_US, "buy", ask_px, 100.0)],
        )
        hbt = build_backtest(
            [npz],
            entry_latency_ns=10_000_000,
            resp_latency_ns=10_000_000,
            feed_latency_offset_ns=0,
        )
        pos, fee, n_trades = _run_submit_first_feed(hbt, ask_px, order_qty, buy=False)

        assert n_trades == 1
        assert pos == pytest.approx(-order_qty, abs=1e-9)
        expected_fee = MAKER_FEE * ask_px * order_qty
        assert fee == pytest.approx(expected_fee, rel=0.02)
        assert fee < 0


class TestTakerFill:
    def test_taker_buy_crosses_spread_and_pays_fee(self, tmp_path):
        """
        A limit buy submitted at the ask price (crosses the spread) fills
        immediately as a taker.  Fee is positive (paid, not received).
        """
        ask_px = 50001.0
        order_qty = 0.001
        # Add a depth update so time can elapse past order latency
        extra_depth = [(_T1_US, False, "bid", 50000.0, 5.0)]
        npz = _build_npz(
            str(tmp_path),
            bid_px=50000.0,
            ask_px=ask_px,
            book_qty=5.0,
            trade_rows=[],
            extra_depth=extra_depth,
        )
        hbt = build_backtest(
            [npz],
            entry_latency_ns=10_000_000,
            resp_latency_ns=10_000_000,
            feed_latency_offset_ns=0,
        )
        # Submit taker buy AT the ask price
        pos, fee, n_trades = _run_submit_first_feed(hbt, ask_px, order_qty, buy=True)

        assert n_trades == 1, f"taker order must fill immediately, got n_trades={n_trades}"
        assert pos == pytest.approx(order_qty, abs=1e-9)
        expected_fee = TAKER_FEE * ask_px * order_qty
        assert fee == pytest.approx(expected_fee, rel=0.02)
        assert fee > 0, "taker fee must be positive (paid)"

    def test_taker_fee_greater_than_maker_rebate(self, tmp_path):
        """Taker fee (0.055%) > maker rebate (0.0025%) — confirms fee schedule."""
        ask_px = 50001.0
        bid_px = 50000.0
        order_qty = 0.001

        extra_depth = [(_T1_US, False, "ask", 50001.0, 5.0)]
        npz_maker = _build_npz(
            str(tmp_path),
            bid_px=bid_px,
            ask_px=ask_px,
            book_qty=5.0,
            trade_rows=[(_T2_US, "sell", bid_px, 100.0)],
            name="maker",
        )
        npz_taker = _build_npz(
            str(tmp_path),
            bid_px=bid_px,
            ask_px=ask_px,
            book_qty=5.0,
            trade_rows=[],
            extra_depth=extra_depth,
            name="taker",
        )
        hbt_maker = build_backtest(
            [npz_maker],
            entry_latency_ns=10_000_000,
            resp_latency_ns=10_000_000,
            feed_latency_offset_ns=0,
        )
        hbt_taker = build_backtest(
            [npz_taker],
            entry_latency_ns=10_000_000,
            resp_latency_ns=10_000_000,
            feed_latency_offset_ns=0,
        )

        _, maker_fee, _ = _run_submit_first_feed(hbt_maker, bid_px, order_qty, buy=True)
        _, taker_fee, _ = _run_submit_first_feed(hbt_taker, ask_px, order_qty, buy=True)

        assert abs(taker_fee) > abs(maker_fee), (
            f"taker fee {taker_fee:.6f} should be larger in absolute value than "
            f"maker rebate {maker_fee:.6f}"
        )


class TestNoPartialFill:
    def test_small_trade_does_not_partially_fill_large_order(self, tmp_path):
        """
        With no_partial_fill_exchange, a small sell trade at the bid price
        does not result in a partial fill; only a large trade causes the
        full fill.
        """
        bid_px = 50000.0
        order_qty = 0.01  # 0.01 BTC order
        small_trade_qty = 0.001  # only 10% of order — should not fill
        large_trade_qty = 100.0  # sweeps the level

        npz = _build_npz(
            str(tmp_path),
            bid_px=bid_px,
            ask_px=50001.0,
            book_qty=5.0,
            trade_rows=[
                (_T2_US, "sell", bid_px, small_trade_qty),
                (_T2B_US, "sell", bid_px, large_trade_qty),
            ],
        )
        hbt = build_backtest(
            [npz],
            entry_latency_ns=10_000_000,
            resp_latency_ns=10_000_000,
            feed_latency_offset_ns=0,
        )
        (
            pos_after_small,
            n_after_small,
            pos_after_large,
            n_after_large,
            final_fee,
        ) = _run_check_no_fill_then_fill(hbt, bid_px, order_qty)

        assert n_after_small == 0, (
            f"no_partial_fill_exchange must suppress partial fill; "
            f"got {n_after_small} fills after small trade"
        )
        assert pos_after_small == pytest.approx(0.0, abs=1e-9)
        assert n_after_large == 1
        assert pos_after_large == pytest.approx(order_qty, abs=1e-9)


class TestNoFillAtWrongPrice:
    def test_resting_buy_not_filled_when_trade_is_at_different_price(self, tmp_path):
        """
        A resting limit buy at 50000 is not filled when a sell trade occurs
        at 50002 (trades above our resting price don't match us).
        """
        bid_px = 50000.0
        order_qty = 0.001
        npz = _build_npz(
            str(tmp_path),
            bid_px=bid_px,
            ask_px=50001.0,
            book_qty=5.0,
            trade_rows=[(_T2_US, "sell", 50002.0, 100.0)],  # above our bid
        )
        hbt = build_backtest(
            [npz],
            entry_latency_ns=10_000_000,
            resp_latency_ns=10_000_000,
            feed_latency_offset_ns=0,
        )
        pos, fee, n_trades = _run_submit_first_feed(hbt, bid_px, order_qty, buy=True)

        assert n_trades == 0, f"trade at 50002 must not fill a resting buy at 50000; got {n_trades}"
        assert pos == pytest.approx(0.0, abs=1e-9)
        assert fee == pytest.approx(0.0, abs=1e-9)
