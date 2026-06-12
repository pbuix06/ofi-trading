"""
Unit tests for OFI features.

These pin the Cont-Kukanov-Stoikov sign conventions: rising bid or retreating
ask → positive OFI (buy pressure); falling bid or advancing ask → negative.
Getting the sign wrong silently inverts the whole signal, so every branch of
the per-level flow is checked explicitly.
"""

from __future__ import annotations

import numpy as np
import pytest

from research.features import (
    book_imbalance,
    bucket_sum,
    forward_log_return,
    integrated_ofi,
    ofi_best,
    ofi_multilevel,
)


class TestBookImbalance:
    def test_balanced_book_is_zero(self):
        imb = book_imbalance(np.array([5.0]), np.array([5.0]))
        assert imb[0] == pytest.approx(0.0)

    def test_bid_heavy_is_positive(self):
        imb = book_imbalance(np.array([9.0]), np.array([1.0]))
        assert imb[0] == pytest.approx(0.8)

    def test_ask_heavy_is_negative(self):
        imb = book_imbalance(np.array([1.0]), np.array([9.0]))
        assert imb[0] == pytest.approx(-0.8)

    def test_bounds(self):
        bq = np.array([100.0, 0.0, 50.0])
        aq = np.array([0.0, 100.0, 50.0])
        imb = book_imbalance(bq, aq)
        assert imb[0] == pytest.approx(1.0)
        assert imb[1] == pytest.approx(-1.0)
        assert imb[2] == pytest.approx(0.0)

    def test_empty_book_returns_zero(self):
        imb = book_imbalance(np.array([0.0]), np.array([0.0]))
        assert imb[0] == pytest.approx(0.0)


class TestBestOFI:
    def test_first_event_is_zero(self):
        ofi = ofi_best(
            np.array([100.0, 100.0]),
            np.array([1.0, 1.0]),
            np.array([101.0, 101.0]),
            np.array([1.0, 1.0]),
        )
        assert ofi[0] == 0.0

    def test_rising_bid_price_adds_full_qty(self):
        # Bid price up → OF_b = new bid qty (+2). Ask unchanged → OF_a = 0.
        ofi = ofi_best(
            np.array([100.0, 100.1]),
            np.array([3.0, 2.0]),
            np.array([101.0, 101.0]),
            np.array([5.0, 5.0]),
        )
        assert ofi[1] == pytest.approx(2.0)

    def test_falling_bid_price_removes_prev_qty(self):
        # Bid price down → OF_b = -prev bid qty (-3). Ask unchanged.
        ofi = ofi_best(
            np.array([100.0, 99.9]),
            np.array([3.0, 8.0]),
            np.array([101.0, 101.0]),
            np.array([5.0, 5.0]),
        )
        assert ofi[1] == pytest.approx(-3.0)

    def test_same_bid_price_uses_delta(self):
        # Bid px unchanged, qty 3→7 → OF_b = +4. Ask unchanged.
        ofi = ofi_best(
            np.array([100.0, 100.0]),
            np.array([3.0, 7.0]),
            np.array([101.0, 101.0]),
            np.array([5.0, 5.0]),
        )
        assert ofi[1] == pytest.approx(4.0)

    def test_rising_ask_price_is_bullish(self):
        # Ask px up → sellers retreat → OF_a = -prev ask qty → OFI += prev ask.
        ofi = ofi_best(
            np.array([100.0, 100.0]),
            np.array([3.0, 3.0]),
            np.array([101.0, 101.1]),
            np.array([5.0, 2.0]),
        )
        assert ofi[1] == pytest.approx(5.0)  # -(-5) = +5

    def test_falling_ask_price_is_bearish(self):
        # Ask px down → sellers aggressive → OF_a = new ask qty → OFI -= new ask.
        ofi = ofi_best(
            np.array([100.0, 100.0]),
            np.array([3.0, 3.0]),
            np.array([101.0, 100.9]),
            np.array([5.0, 4.0]),
        )
        assert ofi[1] == pytest.approx(-4.0)

    def test_combined_bid_up_ask_up(self):
        # Bid up (+new bid 2) and ask up (+prev ask 5) → both bullish → +7.
        ofi = ofi_best(
            np.array([100.0, 100.1]),
            np.array([3.0, 2.0]),
            np.array([101.0, 101.1]),
            np.array([5.0, 6.0]),
        )
        assert ofi[1] == pytest.approx(7.0)


class TestMultilevelOFI:
    def test_shape_and_first_row_zero(self):
        bid_px = np.array([[100.0, 99.0], [100.0, 99.0]])
        bid_qty = np.array([[3.0, 4.0], [5.0, 4.0]])
        ask_px = np.array([[101.0, 102.0], [101.0, 102.0]])
        ask_qty = np.array([[2.0, 3.0], [2.0, 3.0]])
        m = ofi_multilevel(bid_px, bid_qty, ask_px, ask_qty)
        assert m.shape == (2, 2)
        assert np.all(m[0] == 0.0)
        # Level 0: bid qty 3→5 same px → +2. Level 1 unchanged → 0.
        assert m[1, 0] == pytest.approx(2.0)
        assert m[1, 1] == pytest.approx(0.0)

    def test_best_level_matches_single(self):
        rng = np.random.default_rng(0)
        n = 50
        bid_px = np.cumsum(rng.choice([-0.1, 0.0, 0.1], n)) + 100.0
        ask_px = bid_px + 1.0
        bid_qty = rng.uniform(1, 10, n)
        ask_qty = rng.uniform(1, 10, n)
        single = ofi_best(bid_px, bid_qty, ask_px, ask_qty)
        multi = ofi_multilevel(
            bid_px.reshape(-1, 1),
            bid_qty.reshape(-1, 1),
            ask_px.reshape(-1, 1),
            ask_qty.reshape(-1, 1),
        )
        assert np.allclose(single, multi[:, 0])


class TestIntegratedOFI:
    def test_normalised_by_depth(self):
        # Two levels, constant depth 10 everywhere → avg half-depth = 10.
        bid_px = np.array([[100.0, 99.0], [100.1, 99.0]])
        bid_qty = np.array([[10.0, 10.0], [10.0, 10.0]])
        ask_px = np.array([[101.0, 102.0], [101.0, 102.0]])
        ask_qty = np.array([[10.0, 10.0], [10.0, 10.0]])
        # Level 0 bid px up, qty constant → OF_b = +new bid 10; level 1 → 0.
        # Sum = 10.  avg half-depth = 10 (all cells).  M = 2.
        # integrated = 10 / (2 * 10) = 0.5
        out = integrated_ofi(bid_px, bid_qty, ask_px, ask_qty)
        assert out[1] == pytest.approx(0.5)

    def test_explicit_depth_scale(self):
        bid_px = np.array([[100.0], [100.1]])
        bid_qty = np.array([[5.0], [3.0]])
        ask_px = np.array([[101.0], [101.0]])
        ask_qty = np.array([[5.0], [5.0]])
        # bid px up → +new bid 3. M=1, depth_scale=10 → 3/10 = 0.3
        out = integrated_ofi(bid_px, bid_qty, ask_px, ask_qty, depth_scale=10.0)
        assert out[1] == pytest.approx(0.3)

    def test_zero_depth_safe(self):
        z = np.zeros((3, 2))
        out = integrated_ofi(z, z, z, z)
        assert np.all(out == 0.0)


class TestBucketSum:
    def test_sums_within_buckets(self):
        ts = np.array([0, 1, 2, 10, 11, 25], dtype=np.int64)
        vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        starts, sums = bucket_sum(ts, vals, bucket_ns=10)
        # buckets: [0,10)→1+2+3=6, [10,20)→4+5=9, [20,30)→6
        assert list(starts) == [0, 10, 20]
        assert list(sums) == [6.0, 9.0, 6.0]

    def test_empty_input(self):
        starts, sums = bucket_sum(np.empty(0, np.int64), np.empty(0, np.float64), bucket_ns=10)
        assert starts.size == 0
        assert sums.size == 0

    def test_total_preserved(self):
        ts = np.arange(0, 100, dtype=np.int64)
        vals = np.ones(100)
        _, sums = bucket_sum(ts, vals, bucket_ns=7)
        assert sums.sum() == pytest.approx(100.0)


class TestForwardReturn:
    def test_horizon_one(self):
        mid = np.array([100.0, 101.0, 102.0])
        fwd = forward_log_return(mid, horizon=1)
        assert fwd[0] == pytest.approx(np.log(101.0 / 100.0))
        assert fwd[1] == pytest.approx(np.log(102.0 / 101.0))
        assert np.isnan(fwd[2])

    def test_tail_is_nan(self):
        mid = np.array([100.0, 101.0, 102.0, 103.0])
        fwd = forward_log_return(mid, horizon=2)
        assert not np.isnan(fwd[0])
        assert not np.isnan(fwd[1])
        assert np.isnan(fwd[2])
        assert np.isnan(fwd[3])
