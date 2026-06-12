"""
Unit tests for purged cross-validation and the Deflated Sharpe Ratio.

The DSR is the gate that stands between research and live capital, so the
normal-distribution helpers and the deflation arithmetic are checked against
known values, and the purge/embargo logic is checked for label leakage.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from research.validation import (
    CombinatorialPurgedKFold,
    PurgedKFold,
    deflated_sharpe,
    evaluate_cpcv_gate,
    expected_max_sharpe,
    norm_cdf,
    norm_ppf,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
)


class TestNormalHelpers:
    def test_cdf_known_values(self):
        assert norm_cdf(0.0) == pytest.approx(0.5)
        assert norm_cdf(1.959963985) == pytest.approx(0.975, abs=1e-6)
        assert norm_cdf(-1.959963985) == pytest.approx(0.025, abs=1e-6)

    def test_ppf_known_values(self):
        assert norm_ppf(0.5) == pytest.approx(0.0, abs=1e-9)
        assert norm_ppf(0.975) == pytest.approx(1.959963985, abs=1e-6)
        assert norm_ppf(0.025) == pytest.approx(-1.959963985, abs=1e-6)

    def test_cdf_ppf_roundtrip(self):
        for p in (0.001, 0.05, 0.3, 0.5, 0.7, 0.95, 0.999):
            assert norm_cdf(norm_ppf(p)) == pytest.approx(p, abs=1e-9)

    def test_ppf_extremes(self):
        assert norm_ppf(0.0) == -math.inf
        assert norm_ppf(1.0) == math.inf


class TestSharpe:
    def test_constant_returns_zero_std(self):
        assert sharpe_ratio(np.array([0.01, 0.01, 0.01])) == 0.0

    def test_positive_drift(self):
        r = np.array([0.02, 0.01, 0.03, 0.015])
        assert sharpe_ratio(r) > 0

    def test_ignores_nan(self):
        r = np.array([0.02, np.nan, 0.01, 0.03])
        assert sharpe_ratio(r) == pytest.approx(sharpe_ratio(np.array([0.02, 0.01, 0.03])))


class TestPurgedKFold:
    def test_train_test_disjoint(self):
        n = 100
        label_end = np.arange(n) + 1
        pkf = PurgedKFold(n_splits=5)
        for train_idx, test_idx in pkf.split(n, label_end):
            assert set(train_idx).isdisjoint(set(test_idx))

    def test_no_label_leakage(self):
        n = 100
        horizon = 3
        label_end = np.minimum(np.arange(n) + horizon, n - 1)
        pkf = PurgedKFold(n_splits=5)
        for train_idx, test_idx in pkf.split(n, label_end):
            test_start = int(test_idx[0])
            test_end = int(test_idx[-1]) + 1
            for i in train_idx:
                overlaps = i < test_end and label_end[i] >= test_start
                assert not overlaps, f"train obs {i} leaks into test [{test_start},{test_end})"

    def test_embargo_drops_post_test(self):
        n = 20
        label_end = np.arange(n)  # single-bar labels, no purge
        pkf = PurgedKFold(n_splits=4, embargo_pct=0.1)  # embargo = ceil(2) = 2
        folds = list(pkf.split(n, label_end))
        train_idx, test_idx = folds[0]  # test = [0,5)
        assert int(test_idx[-1]) == 4
        # Indices 5 and 6 must be embargoed out of training.
        assert 5 not in set(train_idx)
        assert 6 not in set(train_idx)
        assert 7 in set(train_idx)

    def test_all_test_indices_covered_once(self):
        n = 37
        pkf = PurgedKFold(n_splits=5)
        seen: list[int] = []
        for _, test_idx in pkf.split(n):
            seen.extend(int(i) for i in test_idx)
        assert sorted(seen) == list(range(n))

    def test_requires_min_splits(self):
        with pytest.raises(ValueError):
            list(PurgedKFold(n_splits=1).split(10))


class TestCombinatorialPurgedKFold:
    def test_path_count_6_2(self):
        cpcv = CombinatorialPurgedKFold(n_splits=6, n_test_splits=2)
        assert cpcv.n_combinations() == 15
        assert cpcv.n_paths == 5  # k·C(N,k)/N = 2·15/6

    def test_path_count_10_2(self):
        cpcv = CombinatorialPurgedKFold(n_splits=10, n_test_splits=2)
        assert cpcv.n_combinations() == 45
        assert cpcv.n_paths == 9

    def test_each_combo_holds_two_groups(self):
        n = 60
        cpcv = CombinatorialPurgedKFold(n_splits=6, n_test_splits=2)
        combos = list(cpcv.split(n))
        assert len(combos) == 15
        for train_idx, test_idx, groups in combos:
            assert len(groups) == 2
            assert set(train_idx).isdisjoint(set(test_idx))
            # Two of six groups ≈ a third of the sample held out.
            assert test_idx.size == pytest.approx(n // 3, abs=2)

    def test_rejects_too_many_test_splits(self):
        with pytest.raises(ValueError):
            list(CombinatorialPurgedKFold(n_splits=3, n_test_splits=3).split(30))


class TestProbabilisticSharpe:
    def test_equals_half_at_benchmark(self):
        psr = probabilistic_sharpe_ratio(0.1, n_obs=500, benchmark_sharpe=0.1)
        assert psr == pytest.approx(0.5)

    def test_increases_with_observed_sharpe(self):
        low = probabilistic_sharpe_ratio(0.05, n_obs=500)
        high = probabilistic_sharpe_ratio(0.20, n_obs=500)
        assert high > low

    def test_increases_with_more_obs(self):
        few = probabilistic_sharpe_ratio(0.1, n_obs=50)
        many = probabilistic_sharpe_ratio(0.1, n_obs=5000)
        assert many > few

    def test_negative_skew_hurts(self):
        # Negative skew inflates the Sharpe variance → lower PSR.
        sym = probabilistic_sharpe_ratio(0.1, n_obs=500, skew=0.0, kurtosis=3.0)
        left = probabilistic_sharpe_ratio(0.1, n_obs=500, skew=-1.0, kurtosis=6.0)
        assert left < sym


class TestExpectedMaxSharpe:
    def test_single_trial_is_zero(self):
        assert expected_max_sharpe(0.04, n_trials=1) == 0.0

    def test_zero_variance_is_zero(self):
        assert expected_max_sharpe(0.0, n_trials=100) == 0.0

    def test_grows_with_trials(self):
        a = expected_max_sharpe(0.04, n_trials=10)
        b = expected_max_sharpe(0.04, n_trials=1000)
        assert b > a > 0


class TestDeflatedSharpe:
    def test_more_trials_lowers_dsr(self):
        kwargs = dict(observed_sharpe=0.15, sharpe_variance=0.01, n_obs=1000)
        few = deflated_sharpe(n_trials=5, **kwargs)
        many = deflated_sharpe(n_trials=5000, **kwargs)
        assert few.deflated_sharpe > many.deflated_sharpe
        assert many.expected_max_sharpe > few.expected_max_sharpe

    def test_gate_passes_strong_signal_few_trials(self):
        # Strong per-obs Sharpe, many obs, only a handful of trials → should pass.
        res = deflated_sharpe(
            observed_sharpe=0.30,
            sharpe_variance=0.005,
            n_trials=10,
            n_obs=2000,
            threshold=0.95,
        )
        assert res.passed
        assert res.deflated_sharpe > 0.95

    def test_gate_fails_when_trials_explode(self):
        res = deflated_sharpe(
            observed_sharpe=0.10,
            sharpe_variance=0.02,
            n_trials=100_000,
            n_obs=500,
            threshold=0.95,
        )
        assert not res.passed


class TestCPCVGate:
    # Daily-frequency annualisation factor for the median gate.
    PPY = 252

    @staticmethod
    def _det_path(per_obs_sharpe: float, n_obs: int = 160, sd: float = 0.01) -> np.ndarray:
        """
        Deterministic return series with a target *per-observation* Sharpe.

        Uses a zero-mean ±1 carrier so the Sharpe is fixed (no random scatter),
        which keeps these gate tests from being flaky.
        """
        carrier = np.empty(n_obs)
        carrier[0::2] = 1.0
        carrier[1::2] = -1.0  # mean 0, std ≈ 1
        return per_obs_sharpe * sd * np.ones(n_obs) + sd * carrier

    def test_passes_strong_consistent_paths(self):
        # Per-obs Sharpe ~0.20 → annualised ~3.2, well above the 1.5 gate, and
        # high enough per-obs that a handful of trials can't deflate it.
        paths = [self._det_path(s) for s in (0.19, 0.20, 0.21, 0.20, 0.205)]
        res = evaluate_cpcv_gate(paths, n_trials=8, periods_per_year=self.PPY)
        assert res.median_sharpe >= 1.5
        assert res.dsr.passed
        assert res.passed

    def test_fails_low_median_sharpe(self):
        # Per-obs Sharpe ~0.05 → annualised ~0.8, below the gate.
        paths = [self._det_path(s) for s in (0.04, 0.05, 0.05, 0.06, 0.05)]
        res = evaluate_cpcv_gate(paths, n_trials=8, periods_per_year=self.PPY)
        assert res.median_sharpe < 1.5
        assert not res.passed

    def test_fails_when_trials_explode_even_if_sharpe_ok(self):
        # Annualised median ~1.65 (clears the gate) but per-obs Sharpe ~0.10 is
        # marginal, so an astronomical trial count deflates it away.
        per_obs = (0.095, 0.10, 0.105, 0.11, 0.115)
        paths = [self._det_path(s) for s in per_obs]
        res = evaluate_cpcv_gate(paths, n_trials=500_000, periods_per_year=self.PPY)
        assert res.median_sharpe >= 1.5  # signal clears the median gate...
        assert not res.dsr.passed  # ...but deflation kills it
        assert not res.passed

    def test_deflates_median_path_not_lucky_best(self):
        # Four mediocre paths and one lucky outlier.  The DSR must observe the
        # MEDIAN path's Sharpe, never the lucky maximum — otherwise selection
        # bias leaks straight through the gate.
        per_obs = (0.04, 0.05, 0.05, 0.06, 0.40)  # 0.40 is the lucky outlier
        paths = [self._det_path(s) for s in per_obs]
        res = evaluate_cpcv_gate(paths, n_trials=20, periods_per_year=self.PPY)
        median_per_obs = sorted(s for s in per_obs)[(len(per_obs) - 1) // 2]
        # observed_sharpe ≈ 0.05 (median), not ≈ 0.40 (max).
        assert res.dsr.observed_sharpe == pytest.approx(median_per_obs, rel=0.05)
        assert res.dsr.observed_sharpe < 0.10
