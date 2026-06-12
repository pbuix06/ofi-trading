"""
Purged cross-validation and the Deflated Sharpe Ratio (DSR).

These are the Phase-3 statistical gates.  No live capital is committed until a
strategy clears CPCV **median Sharpe ≥ 1.5** and **DSR > 0.95** (see CLAUDE.md).

References:
  - López de Prado, *Advances in Financial Machine Learning* (2018):
    PurgedKFold (§7), Combinatorial Purged CV (§12).
  - Bailey & López de Prado, *The Deflated Sharpe Ratio* (2014).

scipy is intentionally not a dependency, so the standard-normal CDF/PPF are
implemented here (``math.erf`` + Acklam's inverse-CDF with one Halley step).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np

# ── Standard normal CDF / inverse-CDF (no scipy) ──────────────────────────────

_SQRT2 = math.sqrt(2.0)


def norm_cdf(x: float) -> float:
    """Standard-normal CDF via ``math.erf``."""
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


# Acklam rational-approximation coefficients for the inverse normal CDF.
_A = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_B = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
)
_C = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_D = (
    7.784695709041462e-03,
    3.224671290700398e-01,
    2.445134137142996e00,
    3.754408661907416e00,
)
_P_LOW = 0.02425
_P_HIGH = 1.0 - _P_LOW


def norm_ppf(p: float) -> float:
    """Inverse standard-normal CDF (Acklam) refined with one Halley step."""
    if not 0.0 < p < 1.0:
        if p <= 0.0:
            return -math.inf
        return math.inf

    if p < _P_LOW:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / (
            (((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1.0
        )
    elif p <= _P_HIGH:
        q = p - 0.5
        r = q * q
        x = (
            (((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5])
            * q
            / (((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / (
            (((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1.0
        )

    # One Halley refinement step for full double precision.
    e = norm_cdf(x) - p
    u = e * math.sqrt(2.0 * math.pi) * math.exp(x * x / 2.0)
    x = x - u / (1.0 + x * u / 2.0)
    return x


# ── Sharpe ratio ──────────────────────────────────────────────────────────────


def sharpe_ratio(returns: np.ndarray, eps: float = 1e-12) -> float:
    """Per-observation (non-annualised) Sharpe ratio of a return series."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[~np.isnan(r)]
    if r.size < 2:
        return 0.0
    sd = r.std(ddof=1)
    if sd < eps:
        return 0.0
    return float(r.mean() / sd)


# ── Purged K-Fold ─────────────────────────────────────────────────────────────


def _embargo_size(n_samples: int, embargo_pct: float) -> int:
    return int(math.ceil(n_samples * embargo_pct)) if embargo_pct > 0 else 0


def _purged_train_mask(
    n_samples: int,
    test_start: int,
    test_end: int,
    label_end: np.ndarray,
    embargo: int,
) -> np.ndarray:
    """
    Boolean train mask for a single contiguous test block ``[test_start, test_end)``.

    Purges every training observation whose label interval ``[i, label_end[i]]``
    overlaps the test block, then embargoes ``embargo`` observations immediately
    after the block.
    """
    mask = np.ones(n_samples, dtype=bool)
    mask[test_start:test_end] = False  # the test block itself

    idx = np.arange(n_samples)
    # Overlap iff observation starts before the test block ends AND its label
    # ends at or after the test block starts.
    overlap = (idx < test_end) & (label_end >= test_start)
    mask[overlap] = False

    # Embargo: drop training observations just after the test block.
    if embargo > 0:
        embargo_end = min(n_samples, test_end + embargo)
        mask[test_end:embargo_end] = False
    return mask


@dataclass
class PurgedKFold:
    """
    K-fold CV with purging of label-overlapping observations and an embargo.

    ``label_end[i]`` is the index of the last bar contributing to observation
    ``i``'s label (for a forward return over ``h`` bars, ``label_end[i] = i+h``).
    When omitted, each label is assumed to span a single bar.

    NOTE on forward leakage: purging removes training observations whose label
    overlaps the *test block*, but a test observation's own label can extend up
    to ``h`` bars *past* the block into later training data.  That tail is
    closed by the embargo, so with multi-bar labels set ``embargo_pct`` to at
    least ``h / n_samples``.  With single-bar labels (the default) no embargo
    is needed.
    """

    n_splits: int = 5
    embargo_pct: float = 0.0

    def split(
        self,
        n_samples: int,
        label_end: np.ndarray | None = None,
    ):
        """Yield ``(train_idx, test_idx)`` arrays for each fold (test in time order)."""
        if self.n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        if label_end is None:
            label_end = np.arange(n_samples)
        label_end = np.asarray(label_end)
        embargo = _embargo_size(n_samples, self.embargo_pct)

        indices = np.arange(n_samples)
        for fold in np.array_split(indices, self.n_splits):
            if fold.size == 0:
                continue
            test_start = int(fold[0])
            test_end = int(fold[-1]) + 1
            mask = _purged_train_mask(n_samples, test_start, test_end, label_end, embargo)
            yield indices[mask], indices[test_start:test_end]


# ── Combinatorial Purged Cross-Validation ─────────────────────────────────────


@dataclass
class CombinatorialPurgedKFold:
    """
    Combinatorial Purged CV (López de Prado §12).

    Partitions the sample into ``n_splits`` contiguous groups and, for every
    combination of ``n_test_splits`` groups held out as the test set, returns
    the purged+embargoed training set.  The held-out groups reconstruct
    ``n_paths`` distinct backtest paths, giving a *distribution* of Sharpe
    ratios rather than a single point estimate.
    """

    n_splits: int = 6
    n_test_splits: int = 2
    embargo_pct: float = 0.0

    @property
    def n_paths(self) -> int:
        """Number of backtest paths: ``k · C(N, k) / N``."""
        n = math.comb(self.n_splits, self.n_test_splits)
        return n * self.n_test_splits // self.n_splits

    def n_combinations(self) -> int:
        return math.comb(self.n_splits, self.n_test_splits)

    def split(
        self,
        n_samples: int,
        label_end: np.ndarray | None = None,
    ):
        """
        Yield ``(train_idx, test_idx, test_groups)`` for every test-group combo.

        ``test_groups`` is the tuple of group indices held out, so callers can
        assemble per-path return series.
        """
        if self.n_test_splits >= self.n_splits:
            raise ValueError("n_test_splits must be < n_splits")
        if label_end is None:
            label_end = np.arange(n_samples)
        label_end = np.asarray(label_end)
        embargo = _embargo_size(n_samples, self.embargo_pct)

        indices = np.arange(n_samples)
        groups = np.array_split(indices, self.n_splits)
        bounds = [(int(g[0]), int(g[-1]) + 1) for g in groups if g.size > 0]

        for combo in combinations(range(len(bounds)), self.n_test_splits):
            test_mask = np.zeros(n_samples, dtype=bool)
            train_mask = np.ones(n_samples, dtype=bool)
            for gi in combo:
                ts, te = bounds[gi]
                test_mask[ts:te] = True
                # Purge + embargo against each held-out block independently.
                block_mask = _purged_train_mask(n_samples, ts, te, label_end, embargo)
                train_mask &= block_mask
            # A group can never be both train and test.
            train_mask &= ~test_mask
            yield indices[train_mask], indices[test_mask], combo


# ── Deflated Sharpe Ratio ─────────────────────────────────────────────────────

_EULER_MASCHERONI = 0.5772156649015329


def probabilistic_sharpe_ratio(
    observed_sharpe: float,
    n_obs: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    benchmark_sharpe: float = 0.0,
) -> float:
    """
    Probabilistic Sharpe Ratio: ``P(true SR > benchmark_sharpe)``.

    All Sharpe inputs are per-observation (non-annualised), consistent with
    :func:`sharpe_ratio`.  ``kurtosis`` is the non-excess (raw) kurtosis; a
    Gaussian return stream has ``skew=0, kurtosis=3``.

    Args:
        observed_sharpe: Estimated Sharpe ratio.
        n_obs: Number of return observations ``T``.
        skew: Sample skewness of returns.
        kurtosis: Sample (raw) kurtosis of returns.
        benchmark_sharpe: Sharpe to test against (``SR_0`` for the DSR).

    Returns:
        Probability in ``[0, 1]``.
    """
    if n_obs < 2:
        return 0.0
    denom = 1.0 - skew * observed_sharpe + (kurtosis - 1.0) / 4.0 * observed_sharpe**2
    if denom <= 0.0:
        return float("nan")
    z = (observed_sharpe - benchmark_sharpe) * math.sqrt(n_obs - 1.0) / math.sqrt(denom)
    return norm_cdf(z)


def expected_max_sharpe(sharpe_variance: float, n_trials: int) -> float:
    """
    Expected maximum Sharpe ratio under the null of zero true skill (``SR_0``).

    This is the Bailey-López de Prado deflation term: the Sharpe you'd expect
    to observe as the best of ``n_trials`` independent zero-skill trials, given
    the cross-trial variance of the Sharpe estimates.

        SR_0 = sqrt(V) · [ (1-γ)·Z⁻¹(1 - 1/N) + γ·Z⁻¹(1 - 1/(N·e)) ]
    """
    if n_trials < 1:
        return 0.0
    if n_trials == 1 or sharpe_variance <= 0.0:
        return 0.0
    sd = math.sqrt(sharpe_variance)
    term1 = (1.0 - _EULER_MASCHERONI) * norm_ppf(1.0 - 1.0 / n_trials)
    term2 = _EULER_MASCHERONI * norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    return sd * (term1 + term2)


@dataclass
class DSRResult:
    deflated_sharpe: float  # PSR against the deflated benchmark — the gate value
    observed_sharpe: float
    expected_max_sharpe: float
    n_trials: int
    n_obs: int
    passed: bool  # deflated_sharpe > threshold


def deflated_sharpe(
    observed_sharpe: float,
    sharpe_variance: float,
    n_trials: int,
    n_obs: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    threshold: float = 0.95,
) -> DSRResult:
    """
    Deflated Sharpe Ratio: PSR computed against the expected-max-Sharpe benchmark.

    Honest ``n_trials`` is mandatory (it comes from the SQLite trial log) —
    inflating the trial count is the whole point of the deflation, so under-
    reporting it defeats the gate.

    Args:
        observed_sharpe: The candidate strategy's per-observation Sharpe.
        sharpe_variance: Variance of Sharpe estimates across all trials in the
                         family (use the across-trial sample variance).
        n_trials: Total number of trials attempted (from the trial log).
        n_obs: Number of return observations behind ``observed_sharpe``.
        skew, kurtosis: Higher moments of the return stream (raw kurtosis).
        threshold: DSR pass threshold (CLAUDE.md gate = 0.95).

    Returns:
        :class:`DSRResult` with ``passed = deflated_sharpe > threshold``.
    """
    sr0 = expected_max_sharpe(sharpe_variance, n_trials)
    dsr = probabilistic_sharpe_ratio(
        observed_sharpe, n_obs, skew=skew, kurtosis=kurtosis, benchmark_sharpe=sr0
    )
    return DSRResult(
        deflated_sharpe=dsr,
        observed_sharpe=observed_sharpe,
        expected_max_sharpe=sr0,
        n_trials=n_trials,
        n_obs=n_obs,
        passed=(not math.isnan(dsr)) and dsr > threshold,
    )


# ── CPCV gate helper ──────────────────────────────────────────────────────────


@dataclass
class CPCVGateResult:
    median_sharpe: float  # ANNUALISED median across CPCV paths (the ≥1.5 gate)
    path_sharpes: list[float]  # annualised per-path Sharpes
    dsr: DSRResult  # deflation runs on the per-observation Sharpe
    passed: bool  # median Sharpe >= sharpe_gate AND DSR passed


def evaluate_cpcv_gate(
    path_returns: list[np.ndarray],
    n_trials: int,
    periods_per_year: float,
    sharpe_variance: float | None = None,
    sharpe_gate: float = 1.5,
    dsr_threshold: float = 0.95,
) -> CPCVGateResult:
    """
    Apply the Phase-3 gate to a set of CPCV path return series.

    Two different Sharpe scales are deliberately kept separate:

    * The **≥1.5 median gate** is on the *annualised* Sharpe (industry
      convention), so per-observation Sharpes are scaled by
      ``sqrt(periods_per_year)``.
    * The **DSR** is computed on the *per-observation* Sharpe and ``n_obs``,
      exactly as Bailey-López de Prado define it — a per-bar Sharpe of 1.5
      would be absurd and could never be deflated, so feeding an annualised
      number into the DSR would silently break the gate.

    DEFLATION VARIANCE (``sharpe_variance``, the ``V`` in the expected-maximum
    term): the canonical input is the variance of Sharpe estimates *across
    trials* (different configs you logged), NOT across the CPCV paths of one
    config.  A single config's CPCV paths are near-identical in Sharpe (the
    Sharpe is scale-invariant and a stable signal fits the same sign on every
    fold), so their variance is ~0 and would defeat the deflation.  Pass the
    cross-trial variance explicitly (``research.signal.run_and_log_trial`` reads
    it from the trial log).  When ``None``, it falls back to the cross-path
    variance — only meaningful for a standalone robustness check, where ~0
    variance correctly yields no deflation for a lone trial.

    Passes only when **both** conditions hold.

    Args:
        path_returns: One return array per CPCV backtest path.
        n_trials: Honest total trial count (from the trial log).
        periods_per_year: Return observations per year, used only to annualise
                          the median-Sharpe gate (e.g. 252 daily, 525_600 for
                          1-minute 24/7 crypto bars).  Must match the return
                          sampling frequency.
        sharpe_variance: Cross-trial Sharpe variance for the DSR.  ``None`` →
                         fall back to cross-path variance (see above).
        sharpe_gate: Annualised median-Sharpe threshold (default 1.5).
        dsr_threshold: DSR threshold (default 0.95).
    """
    ann = math.sqrt(periods_per_year)
    per_obs_sharpes = [sharpe_ratio(r) for r in path_returns]
    ann_sharpes = [s * ann for s in per_obs_sharpes]
    median_sr = float(np.median(ann_sharpes)) if ann_sharpes else 0.0
    if sharpe_variance is not None:
        sr_var = float(sharpe_variance)
    else:
        # Fallback proxy: cross-path variance (degenerate for a single config).
        sr_var = float(np.var(per_obs_sharpes, ddof=1)) if len(per_obs_sharpes) > 1 else 0.0

    # Deflate the MEDIAN-ranked path, not the best.  Deflating the luckiest
    # path overstates significance and would let weak strategies through the
    # gate; the median path is the robust, conservative estimate of the
    # strategy we would actually deploy (lower-median for even path counts).
    if per_obs_sharpes:
        order = np.argsort(per_obs_sharpes)
        median_idx = int(order[(len(order) - 1) // 2])
    else:
        median_idx = 0
    median_returns = path_returns[median_idx] if path_returns else np.empty(0)
    r = np.asarray(median_returns, dtype=np.float64)
    r = r[~np.isnan(r)]
    n_obs = r.size
    if n_obs >= 3:
        mean = r.mean()
        sd = r.std(ddof=1)
        if sd > 0:
            z = (r - mean) / sd
            skew = float(np.mean(z**3))
            kurt = float(np.mean(z**4))
        else:
            skew, kurt = 0.0, 3.0
    else:
        skew, kurt = 0.0, 3.0

    dsr = deflated_sharpe(
        observed_sharpe=per_obs_sharpes[median_idx] if per_obs_sharpes else 0.0,
        sharpe_variance=sr_var,
        n_trials=n_trials,
        n_obs=n_obs,
        skew=skew,
        kurtosis=kurt,
        threshold=dsr_threshold,
    )
    return CPCVGateResult(
        median_sharpe=median_sr,
        path_sharpes=ann_sharpes,
        dsr=dsr,
        passed=median_sr >= sharpe_gate and dsr.passed,
    )
