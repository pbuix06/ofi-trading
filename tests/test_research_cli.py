"""
Tests for the OFI research sweep CLI (scripts/research_ofi.py).

Focus on the testable core: the date-range helper, csv parsing, and the
``sweep_ofi`` grid search — every grid cell becomes one honestly-counted trial.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

# scripts/ is not a package — load the module directly by path.
_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "research_ofi.py"
_spec = importlib.util.spec_from_file_location("research_ofi", _SCRIPT)
research_ofi = importlib.util.module_from_spec(_spec)
sys.modules["research_ofi"] = research_ofi
_spec.loader.exec_module(research_ofi)

from research.signal import SignalParams  # noqa: E402
from research.tracker import count_trials  # noqa: E402


class TestDateRange:
    def test_inclusive(self):
        assert research_ofi.daterange("2024-06-01", "2024-06-03") == [
            "2024-06-01",
            "2024-06-02",
            "2024-06-03",
        ]

    def test_single_day(self):
        assert research_ofi.daterange("2024-06-01", "2024-06-01") == ["2024-06-01"]

    def test_reversed_raises(self):
        with pytest.raises(ValueError):
            research_ofi.daterange("2024-06-03", "2024-06-01")


class TestCsvParsers:
    def test_floats(self):
        assert research_ofi._floats("1.0,1.5,2.0") == [1.0, 1.5, 2.0]

    def test_ints(self):
        assert research_ofi._ints("30,60, 120") == [30, 60, 120]

    def test_trailing_comma_ignored(self):
        assert research_ofi._ints("1,5,") == [1, 5]


class TestSweep:
    def _embedded_signal_day(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        steps = rng.normal(0.0, 0.05, n + 1)
        mid = 100.0 + np.cumsum(steps[:n])
        # OFI at i is correlated with the NEXT mid move → predictive for horizon 1.
        ofi = steps[1 : n + 1] + rng.normal(0.0, 0.02, n)
        return ofi, mid

    def test_grid_size_and_honest_trial_count(self, tmp_path):
        db = str(tmp_path / "sweep.db")
        per_day_ofi, per_day_mid = [], []
        for s in range(3):  # 3 days
            ofi, mid = self._embedded_signal_day(400, seed=s)
            per_day_ofi.append(ofi)
            per_day_mid.append(mid)

        windows = [20, 40]
        entries = [1.0, 1.5]
        horizons = [1]
        results = research_ofi.sweep_ofi(
            per_day_ofi,
            per_day_mid,
            windows=windows,
            entries=entries,
            horizons=horizons,
            sample_ns=1_000_000_000,
            dataset_range="2024-06-01/2024-06-03",
            base_params=SignalParams(cost_frac=0.00005),
            db_path=db,
        )

        assert len(results) == len(windows) * len(entries) * len(horizons)
        # Row ids are sequential and the DSR trial count is honest (== row id).
        assert [r.row_id for r in results] == [1, 2, 3, 4]
        assert [r.gate.dsr.n_trials for r in results] == [1, 2, 3, 4]
        assert count_trials(db) == 4

    def test_embedded_signal_beats_noise(self, tmp_path):
        sig_ofi, sig_mid = [], []
        for s in range(4):
            ofi, mid = self._embedded_signal_day(500, seed=s)
            sig_ofi.append(ofi)
            sig_mid.append(mid)

        rng = np.random.default_rng(99)
        noise_ofi = [rng.normal(0, 1, 500) for _ in range(4)]
        noise_mid = [100.0 + np.cumsum(rng.normal(0, 0.05, 500)) for _ in range(4)]

        common = dict(
            windows=[30],
            entries=[1.0],
            horizons=[1],
            sample_ns=1_000_000_000,
            base_params=SignalParams(cost_frac=0.00005),
        )
        sig = research_ofi.sweep_ofi(
            sig_ofi, sig_mid, dataset_range="r", db_path=str(tmp_path / "s.db"), **common
        )
        noise = research_ofi.sweep_ofi(
            noise_ofi, noise_mid, dataset_range="r", db_path=str(tmp_path / "n.db"), **common
        )
        assert sig[0].gate.median_sharpe > noise[0].gate.median_sharpe
