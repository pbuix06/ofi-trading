"""
OFI signal research driver: feature → cost-aware P&L → CPCV gate → trial log.

This is the loop that actually exercises the Phase-3 gate.  The signal is a
z-scored OFI rule whose *direction* is fit per training fold (OLS slope of the
forward return on the z-score), so each Combinatorial-Purged-CV path sees a
genuinely different model and the path Sharpes form a real distribution — a
single global rule would make every path identical and collapse the deflation.

Costs are modelled on every position change (the project thesis is that
unmodelled costs killed prior strategies), so all returns here are net.

Honesty rules (CLAUDE.md):
  - Every parameter spec evaluated is one trial; log it so the DSR ``n_trials``
    is truthful.
  - Returns are always net of fees/turnover.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
from numba import njit

from research.dataset import label_end_indices
from research.tracker import Trial, log_trial, trial_sharpes
from research.validation import (
    CombinatorialPurgedKFold,
    CPCVGateResult,
    evaluate_cpcv_gate,
)

# Bybit non-VIP one-way taker cost as a fraction of notional (round trip ≈ 0.11%).
TAKER_COST_FRAC: float = 0.00055


# ── Causal rolling z-score ────────────────────────────────────────────────────


@njit(cache=True)
def rolling_zscore(
    x: np.ndarray,
    window: int,
    min_periods: int = 2,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Trailing-window z-score of ``x`` using only data up to and including ``i``.

    Causal by construction (no future leakage).  Entries before ``min_periods``
    observations are NaN; zero-variance windows yield 0.0.
    """
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    s = 0.0
    s2 = 0.0
    for i in range(n):
        s += x[i]
        s2 += x[i] * x[i]
        if i >= window:
            old = x[i - window]
            s -= old
            s2 -= old * old
        cnt = i + 1 if i + 1 < window else window
        if cnt >= min_periods:
            mean = s / cnt
            var = s2 / cnt - mean * mean
            if var > eps:
                out[i] = (x[i] - mean) / np.sqrt(var)
            else:
                out[i] = 0.0
    return out


# ── Signal mechanics ──────────────────────────────────────────────────────────


def _ols_slope(z: np.ndarray, y: np.ndarray) -> float:
    """Slope ``b`` of ``y ~ a + b·z`` (the fitted per-fold signal direction)."""
    mask = ~(np.isnan(z) | np.isnan(y))
    z = z[mask]
    y = y[mask]
    if z.size < 2:
        return 0.0
    zc = z - z.mean()
    denom = float((zc * zc).sum())
    if denom <= 0.0:
        return 0.0
    return float((zc * (y - y.mean())).sum() / denom)


def signal_positions(z: np.ndarray, beta: float, entry: float, max_pos: float) -> np.ndarray:
    """
    Threshold position rule trading in the direction the fold *learned*.

    Predicted next return ≈ ``beta·z`` ⇒ profitable position is
    ``sign(beta)·sign(z)``.  A momentum regime (``beta>0``) follows the OFI; a
    mean-reversion regime (``beta<0``) fades it.  No position inside the
    ``[-entry, entry]`` z-score dead-zone.
    """
    pos = np.zeros(z.shape[0], dtype=np.float64)
    sgn = 1.0 if beta > 0 else (-1.0 if beta < 0 else 0.0)
    zz = np.nan_to_num(z)
    pos[zz >= entry] = sgn * max_pos
    pos[zz <= -entry] = -sgn * max_pos
    return pos


def paper_returns(pos: np.ndarray, fwd_ret: np.ndarray, cost_frac: float) -> np.ndarray:
    """
    Net per-step return: ``pos[i]·fwd_ret[i] − turnover·cost_frac``.

    ``pos[i]`` is held over the next bar (earns ``fwd_ret[i]``); turnover is
    ``|pos[i] − pos[i-1]|`` with the segment opened from flat.
    """
    pos = np.nan_to_num(pos)
    fwd = np.nan_to_num(fwd_ret)
    turn = np.abs(np.diff(pos, prepend=0.0))
    return pos * fwd - turn * cost_frac


# ── Research configuration ────────────────────────────────────────────────────


@dataclass
class SignalParams:
    ofi_col: str = "ofi_integrated"
    zscore_window: int = 60
    entry: float = 1.0
    max_pos: float = 1.0
    cost_frac: float = TAKER_COST_FRAC
    horizon: int = 1
    n_splits: int = 6
    n_test_splits: int = 2
    embargo_pct: float = 0.02
    sharpe_gate: float = 1.5
    dsr_threshold: float = 0.95


# ── CPCV research run ─────────────────────────────────────────────────────────


def run_cpcv_research(
    ofi: np.ndarray,
    fwd_ret: np.ndarray,
    n_trials: int,
    periods_per_year: float,
    params: SignalParams | None = None,
    sharpe_variance: float | None = None,
) -> tuple[CPCVGateResult, list[np.ndarray]]:
    """
    Evaluate one OFI signal spec through Combinatorial Purged CV.

    For each test-group combination the signal direction is fit on the purged
    training set and applied to each held-out group; the held-out segments are
    reassembled into ``n_paths`` full-length net-return paths, which are scored
    by :func:`evaluate_cpcv_gate`.

    Args:
        ofi: Raw OFI feature series (z-scored internally, causally).
        fwd_ret: Forward log-return labels aligned with ``ofi`` (NaN tail ok).
        n_trials: Honest total trial count for the DSR (from the trial log).
        periods_per_year: Return observations per year (annualises the gate).
        params: Signal/CV configuration.
        sharpe_variance: Cross-trial Sharpe variance for the DSR.  ``None`` for
                         a standalone run (no deflation); the campaign driver
                         :func:`run_and_log_trial` supplies the honest value.

    Returns:
        ``(gate_result, path_returns)``.
    """
    if params is None:
        params = SignalParams()

    n = ofi.shape[0]
    z = rolling_zscore(np.asarray(ofi, dtype=np.float64), params.zscore_window)
    fwd = np.asarray(fwd_ret, dtype=np.float64)
    label_end = label_end_indices(n, params.horizon)

    cpcv = CombinatorialPurgedKFold(
        n_splits=params.n_splits,
        n_test_splits=params.n_test_splits,
        embargo_pct=params.embargo_pct,
    )
    groups = np.array_split(np.arange(n), params.n_splits)
    n_groups = len(groups)
    n_paths = cpcv.n_paths

    # path_slots[p][g] holds group g's net returns on path p.
    path_slots: list[list[np.ndarray | None]] = [[None] * n_groups for _ in range(n_paths)]
    fill_counter = [0] * n_groups

    for train_idx, _test_idx, combo in cpcv.split(n, label_end):
        beta = _ols_slope(z[train_idx], fwd[train_idx])
        for g in combo:
            gi = groups[g]
            pos_g = signal_positions(z[gi], beta, params.entry, params.max_pos)
            net_g = paper_returns(pos_g, fwd[gi], params.cost_frac)
            path_slots[fill_counter[g]][g] = net_g
            fill_counter[g] += 1

    path_returns: list[np.ndarray] = []
    for p in range(n_paths):
        segments = [path_slots[p][g] for g in range(n_groups) if path_slots[p][g] is not None]
        if segments:
            path_returns.append(np.concatenate(segments))

    gate = evaluate_cpcv_gate(
        path_returns,
        n_trials=n_trials,
        periods_per_year=periods_per_year,
        sharpe_variance=sharpe_variance,
        sharpe_gate=params.sharpe_gate,
        dsr_threshold=params.dsr_threshold,
    )
    return gate, path_returns


def run_and_log_trial(
    ofi: np.ndarray,
    fwd_ret: np.ndarray,
    dataset_range: str,
    periods_per_year: float,
    params: SignalParams | None = None,
    db_path: str = "ofi_experiments.db",
    notes: str = "",
) -> tuple[CPCVGateResult, int]:
    """
    Run a CPCV research trial and record it in the SQLite trial log.

    Both DSR inputs come honestly from the trial log:
      - ``n_trials`` = existing rows + 1 (this run), so the count can't be
        understated by forgetting to log a run.
      - ``V`` (cross-trial Sharpe variance) is computed over all prior trial
        Sharpes plus this run's median — the canonical Bailey-López de Prado
        deflation variance.  With < 2 trials it is 0 (nothing to deflate yet);
        deflation tightens as the trial family grows and its Sharpes scatter.

    Returns:
        ``(gate_result, trial_row_id)``.
    """
    if params is None:
        params = SignalParams()

    prior_sharpes = trial_sharpes(db_path)
    n_trials = len(prior_sharpes) + 1

    # First pass to obtain this run's median Sharpe, then fold it into the
    # cross-trial variance and re-score so the DSR reflects the full family.
    gate, _ = run_cpcv_research(
        ofi, fwd_ret, n_trials=n_trials, periods_per_year=periods_per_year, params=params
    )
    # Trial Sharpes are stored ANNUALISED; the DSR variance must be in
    # per-observation units (matching observed_sharpe / sr0), so divide the
    # annualised variance by periods_per_year.  Assumes a consistent return
    # frequency across the trial family.
    family = [*prior_sharpes, gate.median_sharpe]
    v = float(np.var(family, ddof=1)) / periods_per_year if len(family) > 1 else 0.0
    gate, _ = run_cpcv_research(
        ofi,
        fwd_ret,
        n_trials=n_trials,
        periods_per_year=periods_per_year,
        params=params,
        sharpe_variance=v,
    )
    trial = Trial(
        params_json=json.dumps(asdict(params), sort_keys=True),
        dataset_range=dataset_range,
        sharpe=gate.median_sharpe,
        deflated_sharpe=gate.dsr.deflated_sharpe,
        n_trials_in_family=n_trials,
        notes=notes,
    )
    row_id = log_trial(trial, db_path)
    return gate, row_id
