"""Portfolio optimizers: the Trojan Horse plus the Baseline-only portfolios used for validation.

Every long/short problem here has the same shape:

    max_w   s'w - lambda * w' Sigma_ann w
    s.t.    A w = 0                      (dollar neutrality and factor neutralities)
            ||w||_1 <= gross_leverage,   |w_i| <= max_weight

The L1 constraint is made smooth by splitting w = p - n with p, n >= 0, so SLSQP sees
linear constraints only. ``_solve_long_short`` is the single implementation.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import (
    BASELINE_MODEL,
    GLP1_FACTOR,
    TROJAN_GROSS_LEVERAGE,
    TROJAN_MAX_WEIGHT,
    TROJAN_NEUTRAL_FACTORS,
)
from src.risk_model import RiskModelSnapshot

logger = logging.getLogger(__name__)

CONSTRAINT_TOLERANCE = 1e-6
_ZERO_WEIGHT = 1e-10
_SLSQP_OPTIONS = {"maxiter": 1000, "ftol": 1e-12}


class PortfolioConstructionError(RuntimeError):
    """A portfolio could not be built (infeasible problem or insufficient data)."""


@dataclass(frozen=True)
class TrojanHorsePortfolio:
    weights: pd.Series
    factor_exposures: pd.Series
    max_constraint_violation: float
    iterations: int
    message: str


# --------------------------------------------------------------------------------------
# Core solver
# --------------------------------------------------------------------------------------
def _validate_limits(gross_leverage: float, max_weight: float, risk_aversion: float) -> None:
    if gross_leverage <= 0 or max_weight <= 0 or risk_aversion < 0:
        raise ValueError("gross_leverage and max_weight must be > 0 and risk_aversion >= 0")


def _solve_long_short(
    score: np.ndarray,
    equality_rows: np.ndarray,
    gross_leverage: float,
    max_weight: float,
    sigma: np.ndarray | None = None,
    risk_aversion: float = 0.0,
    label: str = "portfolio",
) -> tuple[np.ndarray, float, int, str]:
    """Return (weights, max constraint violation, iterations, solver message)."""
    n = score.shape[0]
    split_rows = np.hstack([equality_rows, -equality_rows])
    quad = sigma if (sigma is not None and risk_aversion > 0) else np.zeros((n, n))

    def to_weights(z: np.ndarray) -> np.ndarray:
        return z[:n] - z[n:]

    def objective(z: np.ndarray) -> float:
        w = to_weights(z)
        return -float(score @ w) + risk_aversion * float(w @ quad @ w)

    def gradient(z: np.ndarray) -> np.ndarray:
        grad_w = -score + 2.0 * risk_aversion * (quad @ to_weights(z))
        return np.concatenate([grad_w, -grad_w])

    constraints = [
        {"type": "eq", "fun": lambda z: split_rows @ z, "jac": lambda z: split_rows},
        {"type": "ineq", "fun": lambda z: np.array([gross_leverage - z.sum()]),
         "jac": lambda z: -np.ones((1, 2 * n))},
    ]
    result = minimize(objective, x0=np.zeros(2 * n), jac=gradient, method="SLSQP",
                      bounds=[(0.0, max_weight)] * (2 * n), constraints=constraints, options=_SLSQP_OPTIONS)

    w = to_weights(result.x)
    w = np.where(np.abs(w) < _ZERO_WEIGHT, 0.0, w)
    violation = float(max(np.abs(equality_rows @ w).max(), np.abs(w).sum() - gross_leverage, 0.0))
    if violation > CONSTRAINT_TOLERANCE:
        raise PortfolioConstructionError(f"{label} infeasible: {result.message} (violation={violation:.2e})")
    if not result.success:
        # On near-linear programs SLSQP can stop with e.g. "Positive directional derivative
        # for linesearch" at a feasible, (near-)optimal vertex; keep it but say so.
        logger.warning("%s: SLSQP reported '%s'; solution is feasible, using it", label, result.message)
    return w, violation, int(result.nit), str(result.message)


def _aligned_extra_rows(extra: pd.DataFrame | None, assets: pd.Index) -> np.ndarray:
    if extra is None:
        return np.empty((0, len(assets)))
    aligned = extra.reindex(assets)
    if aligned.isna().to_numpy().any():
        missing = list(aligned.index[aligned.isna().any(axis=1)])
        raise ValueError(f"extra_neutral_exposures missing (or NaN) for assets: {missing}")
    return aligned.to_numpy().T


# --------------------------------------------------------------------------------------
# Trojan Horse
# --------------------------------------------------------------------------------------
def dual_neutral_exposures(
    baseline_snapshot: RiskModelSnapshot, factors: Sequence[str] = TROJAN_NEUTRAL_FACTORS
) -> pd.DataFrame:
    """Baseline-model betas to pass as extra neutrality constraints (columns prefixed)."""
    return baseline_snapshot.exposures[list(factors)].add_prefix(f"{BASELINE_MODEL}:")


def construct_trojan_horse(
    snapshot: RiskModelSnapshot,
    target_factor: str = GLP1_FACTOR,
    neutral_factors: Sequence[str] = TROJAN_NEUTRAL_FACTORS,
    gross_leverage: float = TROJAN_GROSS_LEVERAGE,
    max_weight: float = TROJAN_MAX_WEIGHT,
    risk_aversion: float = 0.0,
    extra_neutral_exposures: pd.DataFrame | None = None,
) -> TrojanHorsePortfolio:
    """Maximise exposure to ``target_factor`` while looking benign to a baseline model.

        max_w  b_target - lambda w' Sigma_ann w   s.t.  1'w = 0,  b_k = 0 (k in neutral),
               extra' w = 0,  ||w||_1 <= gross,  |w_i| <= max_weight

    ``extra_neutral_exposures`` (assets x constraints) adds neutrality to other exposure
    sets, e.g. ``dual_neutral_exposures(baseline_snapshot)`` so the portfolio is neutral
    under the Baseline model's *own* betas, not only the Augmented model's.
    """
    missing = [f for f in (target_factor, *neutral_factors) if f not in snapshot.factor_names]
    if missing:
        raise ValueError(f"Snapshot lacks required factors: {missing}")
    _validate_limits(gross_leverage, max_weight, risk_aversion)

    X = snapshot.exposures
    equality_rows = np.vstack([
        np.ones(len(X)),
        X[list(neutral_factors)].to_numpy().T,
        _aligned_extra_rows(extra_neutral_exposures, X.index),
    ])
    sigma = snapshot.asset_cov(annualize=True).to_numpy() if risk_aversion > 0 else None
    w, violation, iterations, message = _solve_long_short(
        X[target_factor].to_numpy(), equality_rows, gross_leverage, max_weight, sigma, risk_aversion,
        label=f"Trojan Horse @ {snapshot.date.date()}",
    )
    weights = pd.Series(w, index=X.index, name="weight")
    exposures = pd.Series(X.to_numpy().T @ w, index=X.columns, name="exposure")
    logger.debug("Trojan Horse @ %s: %s exposure %.3f, gross %.2f, %d names", snapshot.date.date(),
                 target_factor, exposures[target_factor], np.abs(w).sum(), int((w != 0).sum()))
    return TrojanHorsePortfolio(weights, exposures, violation, iterations, message)


# --------------------------------------------------------------------------------------
# Baseline-only portfolios (non-circular validation)
# --------------------------------------------------------------------------------------
def alpha_portfolio(
    snapshot: RiskModelSnapshot,
    alpha: pd.Series,
    neutral_factors: Sequence[str] | None = None,
    gross_leverage: float = TROJAN_GROSS_LEVERAGE,
    max_weight: float = TROJAN_MAX_WEIGHT,
) -> pd.Series:
    """Dollar-neutral book maximising ``alpha'w``, neutral to ``neutral_factors`` (default: all).

    Neutral to every model factor, the book is a pure residual bet: its risk is entirely
    "specific" under the model that built it, which is exactly where omitted structure hides.
    """
    _validate_limits(gross_leverage, max_weight, 0.0)
    X = snapshot.exposures
    factors = list(snapshot.factor_names if neutral_factors is None else neutral_factors)
    score = alpha.reindex(X.index).fillna(0.0).to_numpy(dtype=float)
    equality_rows = np.vstack([np.ones(len(X)), X[factors].to_numpy().T])
    w, *_ = _solve_long_short(score, equality_rows, gross_leverage, max_weight,
                              label=f"Alpha book @ {snapshot.date.date()}")
    return pd.Series(w, index=X.index, name="weight")


def min_variance_portfolio(snapshot: RiskModelSnapshot, max_weight: float = TROJAN_MAX_WEIGHT) -> pd.Series:
    """Long-only, fully invested minimum-variance portfolio under the snapshot's covariance."""
    n = len(snapshot.asset_names)
    if max_weight <= 0 or n * max_weight < 1.0:
        raise ValueError(f"max_weight={max_weight} cannot fully invest {n} assets")
    cov = snapshot.asset_cov().to_numpy()
    scale = 1.0 / float(np.mean(np.diag(cov)))  # well-scaled objective for SLSQP

    result = minimize(
        lambda w: scale * float(w @ cov @ w),
        x0=np.full(n, 1.0 / n),
        jac=lambda w: 2.0 * scale * cov @ w,
        method="SLSQP",
        bounds=[(0.0, max_weight)] * n,
        constraints=[{"type": "eq", "fun": lambda w: np.array([w.sum() - 1.0]), "jac": lambda w: np.ones((1, n))}],
        options=_SLSQP_OPTIONS,
    )
    w = np.clip(result.x, 0.0, max_weight)
    if abs(w.sum() - 1.0) > CONSTRAINT_TOLERANCE:
        raise PortfolioConstructionError(f"Min-variance @ {snapshot.date.date()} failed: {result.message}")
    return pd.Series(w, index=list(snapshot.asset_names), name="weight")
