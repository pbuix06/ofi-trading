"""
Tests for book reconstruction from incremental depth updates.

The reconstruction must: honour the snapshot/delta semantics, sort levels
correctly (best first), sample onto the grid using only pre-grid updates, and
hand a clean frame to the feature layer.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from research.dataset import (
    build_dataset,
    label_end_indices,
    periods_per_year,
    reconstruct_book_snapshots,
)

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


def _snapshot_rows(ts_us: int, bids: list[tuple], asks: list[tuple]) -> list[dict]:
    rows = [_depth_row(ts_us, True, "bid", px, qty) for px, qty in bids]
    rows += [_depth_row(ts_us, True, "ask", px, qty) for px, qty in asks]
    return rows


class TestReconstruct:
    def test_levels_sorted_best_first(self):
        # Snapshot at T0, then sample at 1 s grid.
        rows = _snapshot_rows(
            _T0_US,
            bids=[(100.0, 1.0), (99.0, 2.0), (98.0, 3.0)],
            asks=[(101.0, 4.0), (102.0, 5.0), (103.0, 6.0)],
        )
        # A later event so the 1 s grid point at T0+1s gets emitted.
        rows.append(_depth_row(_T0_US + 2_000_000, False, "bid", 100.0, 1.5))
        df = pl.DataFrame(rows)
        book = reconstruct_book_snapshots(df, n_levels=3, sample_ns=1_000_000_000)

        assert book.height >= 1
        first = book.row(0, named=True)
        # Best bid is the highest price; best ask is the lowest.
        assert first["bid_px_0"] == 100.0
        assert first["bid_px_1"] == 99.0
        assert first["bid_px_2"] == 98.0
        assert first["ask_px_0"] == 101.0
        assert first["ask_px_1"] == 102.0
        assert first["ask_px_2"] == 103.0
        assert first["bid_qty_0"] == 1.0
        assert first["ask_qty_2"] == 6.0

    def test_delta_updates_applied_before_grid(self):
        rows = _snapshot_rows(
            _T0_US,
            bids=[(100.0, 1.0), (99.0, 2.0)],
            asks=[(101.0, 1.0), (102.0, 2.0)],
        )
        # Within the first second: lift best bid qty, then a far-future event to
        # force emission of the grid point at T0+1s.
        rows.append(_depth_row(_T0_US + 500_000, False, "bid", 100.0, 9.0))
        rows.append(_depth_row(_T0_US + 1_500_000, False, "ask", 101.0, 7.0))
        df = pl.DataFrame(rows)
        book = reconstruct_book_snapshots(df, n_levels=2, sample_ns=1_000_000_000)

        # Grid point at T0+1s must reflect the 0.5 s delta (qty 1→9) but NOT the
        # 1.5 s delta (that lands in the next bucket).
        first = book.row(0, named=True)
        assert first["bid_qty_0"] == 9.0
        assert first["ask_qty_0"] == 1.0

    def test_zero_amount_removes_level(self):
        rows = _snapshot_rows(
            _T0_US,
            bids=[(100.0, 1.0), (99.0, 2.0), (98.0, 3.0)],
            asks=[(101.0, 1.0), (102.0, 2.0), (103.0, 3.0)],
        )
        # Remove the top bid before the grid point; 99 becomes best bid.
        rows.append(_depth_row(_T0_US + 400_000, False, "bid", 100.0, 0.0))
        rows.append(_depth_row(_T0_US + 2_000_000, False, "ask", 101.0, 1.0))
        df = pl.DataFrame(rows)
        book = reconstruct_book_snapshots(df, n_levels=2, sample_ns=1_000_000_000)

        first = book.row(0, named=True)
        assert first["bid_px_0"] == 99.0  # 100 was removed

    def test_new_snapshot_clears_stale_levels(self):
        rows = _snapshot_rows(
            _T0_US,
            bids=[(100.0, 1.0), (99.0, 1.0)],
            asks=[(101.0, 1.0), (102.0, 1.0)],
        )
        # A fresh snapshot at a different price entirely.
        rows += _snapshot_rows(
            _T0_US + 400_000,
            bids=[(200.0, 5.0), (199.0, 5.0)],
            asks=[(201.0, 5.0), (202.0, 5.0)],
        )
        rows.append(_depth_row(_T0_US + 2_000_000, False, "bid", 200.0, 6.0))
        df = pl.DataFrame(rows)
        book = reconstruct_book_snapshots(df, n_levels=2, sample_ns=1_000_000_000)

        first = book.row(0, named=True)
        # Stale 100/99/101/102 must be gone; only the new book remains.
        assert first["bid_px_0"] == 200.0
        assert first["ask_px_0"] == 201.0

    def test_emits_only_when_both_sides_ready(self):
        # Only bids, never any asks → no complete snapshot can be emitted.
        rows = [_depth_row(_T0_US, True, "bid", 100.0, 1.0)]
        rows.append(_depth_row(_T0_US + 2_000_000, False, "bid", 100.0, 2.0))
        df = pl.DataFrame(rows)
        book = reconstruct_book_snapshots(df, n_levels=1, sample_ns=1_000_000_000)
        assert book.height == 0

    def test_multiple_grid_points(self):
        rows = _snapshot_rows(
            _T0_US,
            bids=[(100.0, 1.0), (99.0, 1.0)],
            asks=[(101.0, 1.0), (102.0, 1.0)],
        )
        # Updates spread across ~5 seconds → several grid points.
        for k in range(1, 6):
            rows.append(_depth_row(_T0_US + k * 1_000_000, False, "bid", 100.0, 1.0 + k))
        df = pl.DataFrame(rows)
        book = reconstruct_book_snapshots(df, n_levels=2, sample_ns=1_000_000_000)
        assert book.height >= 4
        # ts_ns strictly increasing
        ts = book["ts_ns"].to_numpy()
        assert np.all(np.diff(ts) > 0)

    def test_empty_input(self):
        book = reconstruct_book_snapshots(pl.DataFrame(), n_levels=3)
        assert book.height == 0


class TestFeatureFrameIntegration:
    def test_reconstruct_then_features(self):
        from research.features import compute_feature_frame

        rows = _snapshot_rows(
            _T0_US,
            bids=[(100.0, 1.0), (99.0, 1.0)],
            asks=[(101.0, 1.0), (102.0, 1.0)],
        )
        for k in range(1, 8):
            # Walk the best bid up so OFI and forward returns are non-trivial.
            rows.append(_depth_row(_T0_US + k * 1_000_000, False, "bid", 100.0 + k * 0.1, 2.0))
        df = pl.DataFrame(rows)
        book = reconstruct_book_snapshots(df, n_levels=2, sample_ns=1_000_000_000)
        feat = compute_feature_frame(book, horizon=1)

        for col in ("book_imbalance", "ofi_best", "ofi_integrated", "mid", "fwd_ret"):
            assert col in feat.columns
        assert feat.height == book.height


class TestLabelEnd:
    def test_horizon_one(self):
        le = label_end_indices(5, horizon=1)
        assert list(le) == [1, 2, 3, 4, 4]

    def test_horizon_clipped_at_end(self):
        le = label_end_indices(5, horizon=3)
        assert list(le) == [3, 4, 4, 4, 4]


class TestPeriodsPerYear:
    def test_one_second_bars(self):
        # ~365.25 * 86400 ≈ 31.56M one-second periods per year.
        assert periods_per_year(1_000_000_000) == pytest.approx(31_557_600.0)

    def test_one_minute_bars(self):
        assert periods_per_year(60_000_000_000) == pytest.approx(525_960.0)

    def test_horizon_scales_down(self):
        assert periods_per_year(1_000_000_000, horizon=10) == pytest.approx(3_155_760.0)


class TestBuildDataset:
    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            build_dataset(str(tmp_path), "BTCUSDT", "2024-06-01")

    def test_end_to_end_from_parquet(self, tmp_path):
        day_dir = tmp_path / "bybit" / "BTCUSDT" / "2024-06-01"
        day_dir.mkdir(parents=True)
        rows = _snapshot_rows(
            _T0_US,
            bids=[(100.0, 1.0), (99.0, 1.0)],
            asks=[(101.0, 1.0), (102.0, 1.0)],
        )
        for k in range(1, 8):
            rows.append(_depth_row(_T0_US + k * 1_000_000, False, "bid", 100.0 + k * 0.1, 2.0))
        pl.DataFrame(rows).write_parquet(day_dir / "depth.parquet")

        feat = build_dataset(
            str(tmp_path), "BTCUSDT", "2024-06-01", n_levels=2, sample_ns=1_000_000_000
        )
        assert feat.height >= 4
        assert "ofi_integrated" in feat.columns

    def test_reads_multiple_part_files(self, tmp_path):
        # The streaming collector writes many depth-<session>-NNN.parquet parts;
        # build_dataset must glob and concatenate them all.
        day_dir = tmp_path / "bybit" / "BTCUSDT" / "2024-06-01"
        day_dir.mkdir(parents=True)
        snap = _snapshot_rows(
            _T0_US, bids=[(100.0, 1.0), (99.0, 1.0)], asks=[(101.0, 1.0), (102.0, 1.0)]
        )
        pl.DataFrame(snap).write_parquet(day_dir / "depth-S-000000.parquet")
        # Later deltas land in a second part file, out of name order on purpose.
        part2 = [
            _depth_row(_T0_US + k * 1_000_000, False, "bid", 100.0 + k * 0.1, 2.0)
            for k in range(1, 8)
        ]
        pl.DataFrame(part2).write_parquet(day_dir / "depth-S-000001.parquet")

        feat = build_dataset(
            str(tmp_path), "BTCUSDT", "2024-06-01", n_levels=2, sample_ns=1_000_000_000
        )
        assert feat.height >= 4  # only possible if part2's deltas were included


class TestPartWriter:
    def test_flushes_to_multiple_parts_and_reads_back(self, tmp_path):
        from data.collectors._parquet import DailyParquetWriter, read_stream, stream_part_paths

        w = DailyParquetWriter(str(tmp_path), "bybit", "BTCUSDT")
        w._flush_every = 3  # force frequent part rotation
        for i in range(7):
            w.append_trades(
                [
                    {
                        "exchange": "bybit",
                        "symbol": "BTCUSDT",
                        "timestamp": _T0_US + i,
                        "local_timestamp": _T0_US + i + 1,
                        "id": f"t{i}",
                        "side": "buy",
                        "price": 100.0 + i,
                        "amount": 0.1,
                    }
                ]
            )
        w.close()  # flush the remainder

        date = sorted(p.name for p in (tmp_path / "bybit" / "BTCUSDT").iterdir())[0]
        day_dir = tmp_path / "bybit" / "BTCUSDT" / date
        parts = stream_part_paths(day_dir, "trades")
        assert len(parts) >= 2  # 7 rows / 3 per part → at least 3 parts
        df = read_stream(day_dir, "trades")
        assert df.height == 7
        assert sorted(df["id"].to_list()) == [f"t{i}" for i in range(7)]

    def test_read_stream_missing_raises(self, tmp_path):
        from data.collectors._parquet import read_stream

        with pytest.raises(FileNotFoundError):
            read_stream(tmp_path, "depth")

    def test_utc_date_rotation_writes_correct_day_dirs(self, tmp_path, monkeypatch):
        # A multi-day run crosses midnight UTC: rows buffered on day 1 must flush
        # to the day-1 directory, and day-2 rows must open fresh files.
        from datetime import UTC, datetime

        import data.collectors._parquet as pq_mod
        from data.collectors._parquet import DailyParquetWriter, read_stream

        class FakeDateTime:
            _now = datetime(2024, 6, 1, 23, 59, 0, tzinfo=UTC)

            @classmethod
            def now(cls, tz=None):
                return cls._now

        monkeypatch.setattr(pq_mod, "datetime", FakeDateTime)

        def _trade(i: int) -> dict:
            return {
                "exchange": "bybit",
                "symbol": "BTCUSDT",
                "timestamp": _T0_US + i,
                "local_timestamp": _T0_US + i + 1,
                "id": f"t{i}",
                "side": "buy",
                "price": 100.0,
                "amount": 0.1,
            }

        w = DailyParquetWriter(str(tmp_path), "bybit", "BTCUSDT")
        w._flush_every = 1000  # no mid-day auto-flush
        w.append_trades([_trade(1)])  # day 1

        FakeDateTime._now = datetime(2024, 6, 2, 0, 0, 1, tzinfo=UTC)
        w.append_trades([_trade(2)])  # rotation: day-1 buffer flushes to 2024-06-01
        w.close()  # day-2 buffer flushes to 2024-06-02

        base = tmp_path / "bybit" / "BTCUSDT"
        d1 = read_stream(base / "2024-06-01", "trades")
        d2 = read_stream(base / "2024-06-02", "trades")
        assert d1.height == 1 and d1["id"].to_list() == ["t1"]
        assert d2.height == 1 and d2["id"].to_list() == ["t2"]
