"""Portfolio risk decomposition and the "Trojan Horse" portfolio optimizer.

Notation (N assets, K factors): w (N), X (N x K), F (K x K), Delta (N x N diagonal),
b = X'w (portfolio factor exposures), Sigma = X F X' + Delta.

    sigma_p^2 = w' Sigma w = b' F b + w' Delta w

Euler decomposition (sigma_p is homogeneous of degree one in w and in b):

    MCTR_i = d sigma_p / d w_i = (Sigma w)_i / sigma_p
    factor k contribution   = b_k (F b)_k / sigma_p
    specific contribution   = w' Delta w / sigma_p
    %CR = contribution / sigma_p   (sums to exactly 100% across factors + specific)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from src.config import (
    GLP1_FACTOR,
    TRADING_DAYS_PER_YEAR,
    TROJAN_GROSS_LEVERAGE,
    TROJAN_MAX_WEIGHT,
    TROJAN_NEUTRAL_FACTORS,
)
from src.risk_model import RiskModelSnapshot

logger = logging.getLogger(__name__)

SPECIFIC_LABEL = "Specific"
PCT = 100.0
CONSTRAINT_TOLERANCE = 1e-6
VAR_CONFIDENCE = 0.99


@dataclass(frozen=True)
class PortfolioRisk:
    total_variance: float
    systematic_variance: float
    specific_variance: float

    @property
    def total_vol(self) -> float:
        return float(np.sqrt(self.total_variance))

    @property
    def systematic_vol(self) -> float:
        return float(np.sqrt(max(self.systematic_variance, 0.0)))

    @property
    def specific_vol(self) -> float:
        return float(np.sqrt(max(self.specific_variance, 0.0)))


@dataclass(frozen=True)
class TrojanHorsePortfolio:
    weights: pd.Series
    factor_exposures: pd.Series
    max_constraint_violation: float
    iterations: int
    message: str


# --------------------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------------------
def _as_arrays(weights, exposures, factor_cov, specific_var) -> tuple[np.ndarray, ...]:
    w = np.asarray(weights, dtype=float).ravel()
    X = np.asarray(exposures, dtype=float)
    F = np.asarray(factor_cov, dtype=float)
    d = np.asarray(specific_var, dtype=float)
    D = np.diag(d) if d.ndim == 1 else d

    n_assets = w.shape[0]
    if X.ndim != 2 or X.shape[0] != n_assets:
        raise ValueError(f"exposures must be ({n_assets}, K), got {X.shape}")
    n_factors = X.shape[1]
    if F.shape != (n_factors, n_factors):
        raise ValueError(f"factor_cov must be ({n_factors}, {n_factors}), got {F.shape}")
    if D.shape != (n_assets, n_assets):
        raise ValueError(f"specific_var must have length {n_assets} (or be {n_assets}x{n_assets}), got {d.shape}")
    for label, arr in (("weights", w), ("exposures", X), ("factor_cov", F), ("specific_var", D)):
        if not np.isfinite(arr).all():
            raise ValueError(f"{label} contains non-finite values")
    return w, X, F, D


def _positive_sigma(total_variance: float) -> float:
    if total_variance <= 0:
        raise ValueError("Portfolio variance must be strictly positive to decompose risk")
    return float(np.sqrt(total_variance))


# --------------------------------------------------------------------------------------
# Risk decomposition
# --------------------------------------------------------------------------------------
def portfolio_risk(weights, exposures, factor_cov, specific_var, annualization_factor: float = 1.0) -> PortfolioRisk:
    """sigma_p^2 = w'(X F X' + Delta)w, with each piece computed independently."""
    w, X, F, D = _as_arrays(weights, exposures, factor_cov, specific_var)
    b = X.T @ w
    total = float(w @ (X @ F @ X.T + D) @ w)
    systematic = float(b @ F @ b)
    specific = float(w @ D @ w)
    return PortfolioRisk(
        total_variance=total * annualization_factor,
        systematic_variance=systematic * annualization_factor,
        specific_variance=specific * annualization_factor,
    )


def factor_risk_decomposition(
    weights,
    exposures,
    factor_cov,
    specific_var,
    factor_names: Sequence[str] | None = None,
    annualization_factor: float = 1.0,
) -> pd.DataFrame:
    """Per-factor exposure, MCTR, contribution to risk (vol units) and %CR, plus Specific."""
    w, X, F, D = _as_arrays(weights, exposures, factor_cov, specific_var)
    names = list(factor_names) if factor_names is not None else [f"F{k}" for k in range(X.shape[1])]
    if len(names) != X.shape[1]:
        raise ValueError(f"Expected {X.shape[1]} factor names, got {len(names)}")

    b = X.T @ w
    Fb = F @ b
    variance_parts = np.append(b * Fb, w @ D @ w)
    total_variance = float(variance_parts.sum())
    sigma = _positive_sigma(total_variance)
    vol_scale = np.sqrt(annualization_factor)

    return pd.DataFrame(
        {
            "exposure": np.append(b, np.nan),
            "mctr": np.append(Fb / sigma, np.nan) * vol_scale,  # d sigma / d b_k
            "contribution_to_risk": variance_parts / sigma * vol_scale,
            "pct_contribution": variance_parts / total_variance * PCT,
        },
        index=pd.Index([*names, SPECIFIC_LABEL], name="factor"),
    )


def asset_risk_contributions(
    weights,
    exposures,
    factor_cov,
    specific_var,
    asset_names: Sequence[str] | None = None,
    annualization_factor: float = 1.0,
) -> pd.DataFrame:
    """Per-asset weight, MCTR, contribution to risk (vol units) and %CR."""
    w, X, F, D = _as_arrays(weights, exposures, factor_cov, specific_var)
    names = list(asset_names) if asset_names is not None else [f"A{i}" for i in range(len(w))]
    sigma_w = (X @ F @ X.T + D) @ w
    sigma = _positive_sigma(float(w @ sigma_w))
    mctr = sigma_w / sigma
    contribution = w * mctr
    vol_scale = np.sqrt(annualization_factor)
    return pd.DataFrame(
        {
            "weight": w,
            "mctr": mctr * vol_scale,
            "contribution_to_risk": contribution * vol_scale,
            "pct_contribution": contribution / sigma * PCT,
        },
        index=pd.Index(names, name="asset"),
    )


def _align_weights(weights: pd.Series, snapshot: RiskModelSnapshot) -> pd.Series:
    outside = weights.index.difference(pd.Index(snapshot.asset_names))
    if (weights.reindex(outside).abs() > 0).any():
        raise ValueError(f"Weights on assets missing from the {snapshot.date.date()} snapshot: {list(outside)}")
    return weights.reindex(list(snapshot.asset_names)).fillna(0.0)


def decompose_snapshot(
    weights: pd.Series, snapshot: RiskModelSnapshot, annualize: bool = True
) -> tuple[PortfolioRisk, pd.DataFrame, pd.DataFrame]:
    """Convenience wrapper: (PortfolioRisk, factor decomposition, asset contributions)."""
    w = _align_weights(weights, snapshot)
    args = (w.to_numpy(), snapshot.exposures, snapshot.factor_cov, snapshot.specific_var.to_numpy())
    ann = TRADING_DAYS_PER_YEAR if annualize else 1.0
    return (
        portfolio_risk(*args, annualization_factor=ann),
        factor_risk_decomposition(*args, factor_names=snapshot.factor_names, annualization_factor=ann),
        asset_risk_contributions(*args, asset_names=snapshot.asset_names, annualization_factor=ann),
    )


def compare_models(
    weights: pd.Series,
    snapshots: Mapping[str, RiskModelSnapshot],
    target_factor: str = GLP1_FACTOR,
    annualize: bool = True,
) -> pd.DataFrame:
    """Side-by-side risk forecast of one portfolio under several risk models."""
    rows = {}
    for label, snapshot in snapshots.items():
        risk, factors, _ = decompose_snapshot(weights, snapshot, annualize=annualize)
        rows[label] = {
            "total_vol": risk.total_vol,
            "systematic_vol": risk.systematic_vol,
            "specific_vol": risk.specific_vol,
            "pct_systematic": PCT * risk.systematic_variance / risk.total_variance,
            "pct_specific": PCT * risk.specific_variance / risk.total_variance,
            "glp1_pct_contribution": (
                factors.loc[target_factor, "pct_contribution"] if target_factor in factors.index else np.nan
            ),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


# --------------------------------------------------------------------------------------
# Trojan Horse optimizer
# --------------------------------------------------------------------------------------
def construct_trojan_horse(
    snapshot: RiskModelSnapshot,
    target_factor: str = GLP1_FACTOR,
    neutral_factors: Sequence[str] = TROJAN_NEUTRAL_FACTORS,
    gross_leverage: float = TROJAN_GROSS_LEVERAGE,
    max_weight: float = TROJAN_MAX_WEIGHT,
    risk_aversion: float = 0.0,
) -> TrojanHorsePortfolio:
    """Maximise exposure to ``target_factor`` while looking benign to a baseline model.

        max_w   b_target - lambda * w' Sigma_ann w
        s.t.    1'w = 0                      (dollar neutral)
                b_k = 0  for k in neutral    (no Mkt-RF / XLV / XLP exposure)
                ||w||_1 <= gross_leverage,   |w_i| <= max_weight

    The L1 constraint is made smooth by splitting w = p - n with p, n >= 0, so SLSQP
    sees a problem with linear constraints only.
    """
    missing = [f for f in (target_factor, *neutral_factors) if f not in snapshot.factor_names]
    if missing:
        raise ValueError(f"Snapshot lacks required factors: {missing}")
    if gross_leverage <= 0 or max_weight <= 0 or risk_aversion < 0:
        raise ValueError("gross_leverage and max_weight must be > 0 and risk_aversion >= 0")

    X = snapshot.exposures
    n = len(X)
    target = X[target_factor].to_numpy()
    A_eq = np.vstack([np.ones(n), X[list(neutral_factors)].to_numpy().T])  # (1 + m, n)
    A_eq_split = np.hstack([A_eq, -A_eq])
    sigma = snapshot.asset_cov(annualize=True).to_numpy() if risk_aversion > 0 else None

    def to_weights(z: np.ndarray) -> np.ndarray:
        return z[:n] - z[n:]

    def objective(z: np.ndarray) -> float:
        w = to_weights(z)
        penalty = risk_aversion * float(w @ sigma @ w) if sigma is not None else 0.0
        return -float(target @ w) + penalty

    def gradient(z: np.ndarray) -> np.ndarray:
        grad_w = -target + (2.0 * risk_aversion * sigma @ to_weights(z) if sigma is not None else 0.0)
        return np.concatenate([grad_w, -grad_w])

    constraints = [
        {"type": "eq", "fun": lambda z: A_eq_split @ z, "jac": lambda z: A_eq_split},
        {"type": "ineq", "fun": lambda z: np.array([gross_leverage - z.sum()]), "jac": lambda z: -np.ones((1, 2 * n))},
    ]
    result = minimize(
        objective,
        x0=np.zeros(2 * n),
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, max_weight)] * (2 * n),
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )

    w = to_weights(result.x)
    w = np.where(np.abs(w) < 1e-10, 0.0, w)
    violation = float(max(np.abs(A_eq @ w).max(), np.abs(w).sum() - gross_leverage, 0.0))
    if violation > CONSTRAINT_TOLERANCE:
        raise RuntimeError(f"Trojan Horse optimisation infeasible: {result.message} (violation={violation:.2e})")
    if not result.success:
        # On near-linear programs SLSQP can stop with e.g. "Positive directional derivative
        # for linesearch" at a feasible, (near-)optimal vertex; keep it but say so.
        logger.warning("Trojan Horse @ %s: SLSQP reported '%s'; solution is feasible, using it",
                       snapshot.date.date(), result.message)

    weights = pd.Series(w, index=X.index, name="weight")
    exposures = pd.Series(X.to_numpy().T @ w, index=X.columns, name="exposure")
    logger.debug(
        "Trojan Horse @ %s: %s exposure %.3f, gross %.2f, %d names",
        snapshot.date.date(), target_factor, exposures[target_factor], np.abs(w).sum(), int((w != 0).sum()),
    )
    return TrojanHorsePortfolio(weights, exposures, violation, int(result.nit), str(result.message))


# --------------------------------------------------------------------------------------
# Forecast validation helpers
# --------------------------------------------------------------------------------------
def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough decline of the compounded return path (negative number)."""
    wealth = (1.0 + returns.fillna(0.0)).cumprod()
    peak = np.maximum(wealth.cummax(), 1.0)  # the starting capital is the first peak
    return float((wealth / peak - 1.0).min())


def bias_statistic(realized_returns: pd.Series, predicted_vol: pd.Series) -> float:
    """std(r_t / sigma_hat_t): ~1 for an unbiased forecast, > 1 means risk is under-forecast."""
    aligned = pd.concat([realized_returns, predicted_vol], axis=1, join="inner").dropna()
    if len(aligned) < 2:
        raise ValueError("Need at least two aligned observations")
    z = aligned.iloc[:, 0] / aligned.iloc[:, 1]
    return float(z.std(ddof=1))


def var_breach_rate(
    realized_returns: pd.Series, predicted_vol: pd.Series, confidence: float = VAR_CONFIDENCE
) -> float:
    """Fraction of days with a loss beyond the parametric (Gaussian) VaR; expect 1 - confidence."""
    aligned = pd.concat([realized_returns, predicted_vol], axis=1, join="inner").dropna()
    threshold = norm.ppf(1.0 - confidence) * aligned.iloc[:, 1]
    return float((aligned.iloc[:, 0] < threshold).mean())
