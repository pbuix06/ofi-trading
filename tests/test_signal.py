"""
Tests for the OFI signal research driver.

Covers the mechanical pieces (causal z-score, OLS direction fit, threshold
positions, cost-aware P&L) and the end-to-end CPCV run: an embedded predictable
signal must clear a positive median Sharpe and assemble the right number of
paths, while pure noise must not.
"""

from __future__ import annotations

import numpy as np
import pytest

from research.signal import (
    SignalParams,
    _ols_slope,
    paper_returns,
    rolling_zscore,
    run_and_log_trial,
    run_cpcv_research,
    signal_positions,
)
from research.tracker import count_trials


class TestRollingZscore:
    def test_constant_is_zero(self):
        z = rolling_zscore(np.full(10, 5.0), window=5)
        assert z[-1] == pytest.approx(0.0)

    def test_known_value(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        z = rolling_zscore(x, window=5, min_periods=2)
        # full window: mean 3, population var 2 → z = (5-3)/sqrt(2)
        assert z[4] == pytest.approx(2.0 / np.sqrt(2.0))

    def test_warmup_is_nan(self):
        x = np.arange(10.0)
        z = rolling_zscore(x, window=5, min_periods=3)
        assert np.isnan(z[0])
        assert np.isnan(z[1])
        assert not np.isnan(z[2])

    def test_causal(self):
        x = np.arange(20.0)
        z = rolling_zscore(x, window=5)
        x2 = x.copy()
        x2[15:] = 999.0  # perturb the future
        z2 = rolling_zscore(x2, window=5)
        # z up to index 14 must be unchanged by future perturbation.
        assert np.allclose(z[:15], z2[:15], equal_nan=True)


class TestOlsSlope:
    def test_exact_slope(self):
        z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        y = 3.0 * z
        assert _ols_slope(z, y) == pytest.approx(3.0)

    def test_handles_nan(self):
        z = np.array([1.0, np.nan, 2.0, 3.0])
        y = np.array([2.0, 5.0, 4.0, 6.0])
        assert _ols_slope(z, y) == pytest.approx(2.0)

    def test_zero_variance_returns_zero(self):
        z = np.full(5, 1.0)
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert _ols_slope(z, y) == 0.0


class TestSignalPositions:
    def test_momentum_follows_when_beta_positive(self):
        z = np.array([2.0, -2.0, 0.5, -0.5])
        pos = signal_positions(z, beta=1.0, entry=1.0, max_pos=1.0)
        # beta>0: follow z. |z|<entry → flat.
        assert list(pos) == [1.0, -1.0, 0.0, 0.0]

    def test_reversion_fades_when_beta_negative(self):
        z = np.array([2.0, -2.0])
        pos = signal_positions(z, beta=-1.0, entry=1.0, max_pos=1.0)
        # beta<0: fade z.
        assert list(pos) == [-1.0, 1.0]

    def test_zero_beta_no_position(self):
        z = np.array([3.0, -3.0])
        pos = signal_positions(z, beta=0.0, entry=1.0, max_pos=1.0)
        assert list(pos) == [0.0, 0.0]


class TestPaperReturns:
    def test_holds_position_costs_once(self):
        pos = np.array([1.0, 1.0, 1.0])
        fwd = np.array([0.01, 0.01, 0.01])
        net = paper_returns(pos, fwd, cost_frac=0.001)
        # First bar opens from flat (turnover 1 → cost 0.001); then no turnover.
        assert net[0] == pytest.approx(0.01 - 0.001)
        assert net[1] == pytest.approx(0.01)
        assert net[2] == pytest.approx(0.01)

    def test_flip_pays_full_turnover(self):
        pos = np.array([1.0, -1.0])
        fwd = np.array([0.0, 0.0])
        net = paper_returns(pos, fwd, cost_frac=0.001)
        assert net[0] == pytest.approx(-0.001)  # open: turnover 1
        assert net[1] == pytest.approx(-0.002)  # flip: turnover 2

    def test_nan_forward_is_zero(self):
        pos = np.array([1.0, 1.0])
        fwd = np.array([0.01, np.nan])
        net = paper_returns(pos, fwd, cost_frac=0.0)
        assert net[1] == pytest.approx(0.0)


class TestCPCVRun:
    def _make_data(self, n: int, edge: float, seed: int):
        rng = np.random.default_rng(seed)
        ofi = rng.normal(0.0, 1.0, n)
        # Forward return aligned in sign with OFI → following the z-score profits.
        fwd = edge * np.sign(ofi) + rng.normal(0.0, edge * 0.25, n)
        return ofi, fwd

    def test_signal_beats_noise(self):
        n = 1500
        params = SignalParams(zscore_window=50, entry=1.0, cost_frac=0.00005)

        ofi, fwd = self._make_data(n, edge=0.003, seed=7)
        gate_sig, paths = run_cpcv_research(
            ofi, fwd, n_trials=5, periods_per_year=252, params=params
        )

        ofi_n = np.random.default_rng(1).normal(0, 1, n)
        fwd_n = np.random.default_rng(2).normal(0, 0.003, n)
        gate_noise, _ = run_cpcv_research(
            ofi_n, fwd_n, n_trials=5, periods_per_year=252, params=params
        )

        # 6 splits, 2 test → 5 paths.
        assert len(paths) == 5
        assert gate_sig.median_sharpe > 0.5
        assert gate_sig.median_sharpe > gate_noise.median_sharpe

    def test_path_count_matches_formula(self):
        ofi, fwd = self._make_data(900, edge=0.002, seed=3)
        params = SignalParams(n_splits=6, n_test_splits=2)
        _, paths = run_cpcv_research(ofi, fwd, n_trials=3, periods_per_year=252, params=params)
        assert len(paths) == 5  # C(5,1)
        # Every path spans the full sample (all groups concatenated).
        assert all(p.shape[0] == 900 for p in paths)

    def test_stable_signal_gives_identical_paths(self):
        # A sign-stable signal fits the same direction on every fold, so CPCV
        # paths are identical and their Sharpe variance is ~0 — which is exactly
        # why the DSR's deflation variance must come from the trial family, not
        # from the paths of a single config.
        ofi, fwd = self._make_data(1200, edge=0.0015, seed=11)
        _, paths = run_cpcv_research(ofi, fwd, n_trials=4, periods_per_year=252)
        sharpe_spread = np.std([np.nanmean(p) / (np.nanstd(p) + 1e-12) for p in paths])
        assert sharpe_spread == pytest.approx(0.0, abs=1e-12)

    def test_explicit_cross_trial_variance_deflates(self):
        # Passing a real cross-trial variance with a huge trial count must
        # deflate a marginal signal below the gate.
        ofi, fwd = self._make_data(1200, edge=0.0008, seed=5)
        strong, _ = run_cpcv_research(
            ofi, fwd, n_trials=2, periods_per_year=252, params=SignalParams(cost_frac=0.00005)
        )
        deflated, _ = run_cpcv_research(
            ofi,
            fwd,
            n_trials=100_000,
            periods_per_year=252,
            params=SignalParams(cost_frac=0.00005),
            sharpe_variance=0.05,
        )
        assert deflated.dsr.expected_max_sharpe > strong.dsr.expected_max_sharpe
        assert deflated.dsr.deflated_sharpe < strong.dsr.deflated_sharpe


class TestTrialLogging:
    def test_logs_trial_with_honest_count(self, tmp_path):
        db = str(tmp_path / "trials.db")
        rng = np.random.default_rng(0)
        ofi = rng.normal(0, 1, 800)
        fwd = 0.002 * np.sign(ofi) + rng.normal(0, 0.001, 800)

        assert count_trials(db) == 0
        gate, row_id = run_and_log_trial(
            ofi, fwd, dataset_range="2024-06-01/2024-06-01", periods_per_year=252, db_path=db
        )
        assert row_id == 1
        assert count_trials(db) == 1
        assert gate.dsr.n_trials == 1  # honest: existing 0 + 1

        # A second run must see n_trials = 2 (deflation tightens).
        gate2, row_id2 = run_and_log_trial(
            ofi, fwd, dataset_range="2024-06-01/2024-06-01", periods_per_year=252, db_path=db
        )
        assert row_id2 == 2
        assert gate2.dsr.n_trials == 2
        assert count_trials(db) == 2
