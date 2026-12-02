"""Rolling time-series factor risk model:  Sigma = X F X' + Delta.

At each rebalance date t (every ``rebalance_freq`` trading days) and using the trailing
``window`` days ending at t:

* X (N x K)     : asset exposures from per-asset Huber regressions of excess returns on
                  observed factor returns (the cross-section of loadings at t).
* F (K x K)     : factor covariance, Ledoit-Wolf shrunk. By default the shrinkage is
                  applied to the *correlation* matrix and the sample variances are put
                  back, so low-variance factors are not inflated toward the average
                  variance by the scaled-identity target.
* Delta (N x N) : diagonal specific variances from the regression residuals.

The model as of t uses data through t only and forecasts risk for t+1 onward.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.covariance import LedoitWolf

from src.config import (
    AUGMENTED_MODEL,
    BASELINE_MODEL,
    GLP1_FACTOR,
    MIN_OBSERVATIONS,
    RISK_MODEL_REBALANCE_FREQ,
    ROLLING_WINDOW,
    TRADING_DAYS_PER_YEAR,
)
from src.robust import fit_huber

logger = logging.getLogger(__name__)

_MIN_VARIANCE = 1e-12


@dataclass(frozen=True)
class RiskModelSnapshot:
    """One date's estimated risk model (daily units)."""

    date: pd.Timestamp
    exposures: pd.DataFrame  # X: assets x factors
    factor_cov: pd.DataFrame  # F: factors x factors
    specific_var: pd.Series  # diag(Delta): assets
    r_squared: pd.Series  # pseudo-R^2 = 1 - SSR/SST of the Huber fit (can dip below 0)

    @property
    def factor_names(self) -> tuple[str, ...]:
        return tuple(self.factor_cov.columns)

    @property
    def asset_names(self) -> tuple[str, ...]:
        return tuple(self.exposures.index)

    def asset_cov(self, annualize: bool = False) -> pd.DataFrame:
        X = self.exposures.to_numpy()
        cov = X @ self.factor_cov.to_numpy() @ X.T + np.diag(self.specific_var.to_numpy())
        scale = TRADING_DAYS_PER_YEAR if annualize else 1.0
        return pd.DataFrame(cov * scale, index=self.exposures.index, columns=self.exposures.index)


@dataclass(frozen=True)
class RiskModelResult:
    name: str
    factor_names: tuple[str, ...]
    snapshots: tuple[RiskModelSnapshot, ...]
    window: int
    rebalance_freq: int
    elapsed_seconds: float

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex([s.date for s in self.snapshots])

    def latest(self) -> RiskModelSnapshot:
        return self.snapshots[-1]

    def asof(self, date: pd.Timestamp | str) -> RiskModelSnapshot:
        """Most recent snapshot dated on or before ``date``."""
        position = self.dates.searchsorted(pd.Timestamp(date), side="right") - 1
        if position < 0:
            raise KeyError(f"No {self.name} snapshot on or before {date}")
        return self.snapshots[position]

    def average_r_squared(self) -> pd.Series:
        return pd.Series([s.r_squared.mean() for s in self.snapshots], index=self.dates, name=self.name)


# --------------------------------------------------------------------------------------
# Estimation building blocks
# --------------------------------------------------------------------------------------
def estimate_factor_covariance(factor_returns: np.ndarray, shrink_correlation: bool = True) -> np.ndarray:
    """Ledoit-Wolf factor covariance (MLE scaling, i.e. ddof=0)."""
    R = np.asarray(factor_returns, dtype=float)
    if R.ndim != 2 or R.shape[0] < 2:
        raise ValueError(f"factor_returns must be (T >= 2, K), got {R.shape}")
    if not np.isfinite(R).all():
        raise ValueError("factor_returns contains non-finite values")
    if not shrink_correlation:
        return LedoitWolf().fit(R).covariance_

    std = R.std(axis=0)
    safe_std = np.where(std > np.sqrt(_MIN_VARIANCE), std, 1.0)
    Z = (R - R.mean(axis=0)) / safe_std
    shrunk_corr = LedoitWolf(assume_centered=True).fit(Z).covariance_
    return shrunk_corr * np.outer(std, std)


def estimate_snapshot(
    date: pd.Timestamp,
    asset_window: pd.DataFrame,
    factor_window: pd.DataFrame,
    min_obs: int = MIN_OBSERVATIONS,
) -> RiskModelSnapshot:
    """Estimate X, F and Delta from one trailing window."""
    F_obs = factor_window.to_numpy()
    n_factors = F_obs.shape[1]
    required = max(min_obs, n_factors + 2)

    exposures, specific, r_squared = {}, {}, {}
    for asset in asset_window.columns:
        y = asset_window[asset].to_numpy()
        mask = np.isfinite(y)
        n_valid = int(mask.sum())
        if n_valid < required:
            continue
        fit = fit_huber(F_obs[mask], y[mask])
        ssr = float(fit.residuals @ fit.residuals)
        sst = float(((y[mask] - y[mask].mean()) ** 2).sum())
        exposures[asset] = fit.coef
        specific[asset] = max(ssr / (n_valid - n_factors - 1), _MIN_VARIANCE)
        r_squared[asset] = 1.0 - ssr / sst if sst > 0 else np.nan

    if not exposures:
        raise ValueError(f"No asset had >= {required} observations in the window ending {date}")

    names = list(factor_window.columns)
    return RiskModelSnapshot(
        date=pd.Timestamp(date),
        exposures=pd.DataFrame.from_dict(exposures, orient="index", columns=names),
        factor_cov=pd.DataFrame(estimate_factor_covariance(F_obs), index=names, columns=names),
        specific_var=pd.Series(specific, name="specific_var"),
        r_squared=pd.Series(r_squared, name="r_squared"),
    )


def _rebalance_positions(n_obs: int, window: int, rebalance_freq: int) -> list[int]:
    positions = list(range(window - 1, n_obs, rebalance_freq))
    if positions[-1] != n_obs - 1:
        positions.append(n_obs - 1)  # always include the most recent date
    return positions


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
def run_risk_model(
    asset_excess_returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    name: str,
    window: int = ROLLING_WINDOW,
    rebalance_freq: int = RISK_MODEL_REBALANCE_FREQ,
    min_obs: int | None = None,
    n_jobs: int = 1,
) -> RiskModelResult:
    """Estimate the rolling risk model; ``n_jobs`` parallelises across rebalance dates.

    ``min_obs`` defaults to ``min(MIN_OBSERVATIONS, window)`` so short windows work.
    """
    if rebalance_freq < 1:
        raise ValueError("rebalance_freq must be >= 1")
    if min_obs is None:
        min_obs = min(MIN_OBSERVATIONS, window)
    if min_obs > window:
        raise ValueError(f"min_obs ({min_obs}) cannot exceed window ({window})")

    factors = factor_returns.dropna()
    assets = asset_excess_returns.reindex(factors.index)
    if len(factors) < window:
        raise ValueError(f"{name}: need >= {window} factor observations, got {len(factors)}")

    positions = _rebalance_positions(len(factors), window, rebalance_freq)
    started = time.perf_counter()
    snapshots = Parallel(n_jobs=n_jobs)(
        delayed(estimate_snapshot)(
            factors.index[end],
            assets.iloc[end - window + 1 : end + 1],
            factors.iloc[end - window + 1 : end + 1],
            min_obs,
        )
        for end in positions
    )
    elapsed = time.perf_counter() - started

    logger.info(
        "[%s] %d snapshots | %d assets x %d factors | window=%d, every %dd | %.2fs",
        name, len(snapshots), assets.shape[1], factors.shape[1], window, rebalance_freq, elapsed,
    )
    return RiskModelResult(
        name=name,
        factor_names=tuple(factors.columns),
        snapshots=tuple(snapshots),
        window=window,
        rebalance_freq=rebalance_freq,
        elapsed_seconds=elapsed,
    )


def run_baseline_and_augmented(
    asset_excess_returns: pd.DataFrame,
    baseline_factors: pd.DataFrame,
    glp1_factor: pd.Series,
    **kwargs,
) -> tuple[RiskModelResult, RiskModelResult]:
    """Estimate Baseline and Augmented (Baseline + GLP1_Ortho) models on identical dates.

    Both models are restricted to dates where the orthogonalized factor exists, so every
    snapshot pair is estimated on exactly the same windows (an apples-to-apples test).
    """
    augmented = pd.concat([baseline_factors, glp1_factor.rename(GLP1_FACTOR)], axis=1, join="inner").dropna()
    baseline = augmented[list(baseline_factors.columns)]
    base_result = run_risk_model(asset_excess_returns, baseline, BASELINE_MODEL, **kwargs)
    aug_result = run_risk_model(asset_excess_returns, augmented, AUGMENTED_MODEL, **kwargs)
    return base_result, aug_result
