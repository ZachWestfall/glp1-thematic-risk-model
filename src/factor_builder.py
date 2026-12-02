"""Construction of the raw and orthogonalized GLP-1 thematic factor.

1. Raw basket: equal-weighted long GLP-1 beneficiaries minus equal-weighted short
   GLP-1 victims, rebalanced daily (dollar-neutral, so no risk-free adjustment).
2. Orthogonalization: at each date t the raw basket is regressed (Huber) on the baseline
   factors over the *previous* ``window`` days, i.e. [t - window, t - 1]. The factor value
   at t is the out-of-sample residual ``y_t - x_t' beta_{t-1}``. Nothing dated t or later
   enters the loadings, so the series is free of look-ahead bias.

The intercept is kept in the factor by default: it is the part of the theme's return the
baseline factors cannot explain (its "pure" premium), which matters for performance
attribution but is irrelevant to correlation-based orthogonality.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import GLP1_FACTOR, GLP1_LONG, GLP1_RAW, GLP1_SHORT, ROLLING_WINDOW
from src.robust import HuberFit, fit_huber

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OrthogonalizedFactor:
    factor: pd.Series  # orthogonalized factor return (out-of-sample residual)
    raw: pd.Series  # raw basket aligned to the same dates
    betas: pd.DataFrame  # loadings on the baseline factors used at each date
    intercepts: pd.Series
    elapsed_seconds: float


def build_raw_glp1_basket(
    asset_returns: pd.DataFrame,
    long_leg: Sequence[str] = GLP1_LONG,
    short_leg: Sequence[str] = GLP1_SHORT,
) -> pd.Series:
    """Equal-weight long-minus-short basket; a leg averages whichever names traded that day."""
    missing = sorted((set(long_leg) | set(short_leg)) - set(asset_returns.columns))
    if missing:
        raise ValueError(f"Basket constituents missing from returns: {missing}")
    long_ret = asset_returns[list(long_leg)].mean(axis=1, skipna=True)
    short_ret = asset_returns[list(short_leg)].mean(axis=1, skipna=True)
    return (long_ret - short_ret).rename(GLP1_RAW).dropna()


def orthogonalize_factor(
    raw: pd.Series,
    baseline: pd.DataFrame,
    window: int = ROLLING_WINDOW,
    refit_every: int = 1,
    keep_intercept: bool = True,
    name: str = GLP1_FACTOR,
) -> OrthogonalizedFactor:
    """Rolling out-of-sample Huber orthogonalization of ``raw`` against ``baseline``.

    ``refit_every`` > 1 re-estimates the loadings every k days (holding them fixed in
    between) to trade a little responsiveness for speed; it never introduces look-ahead.
    """
    if window < baseline.shape[1] + 2:
        raise ValueError(f"window={window} too short for {baseline.shape[1]} regressors")
    if refit_every < 1:
        raise ValueError("refit_every must be >= 1")

    aligned = pd.concat([raw.rename("__y__"), baseline], axis=1, join="inner").dropna()
    if len(aligned) <= window:
        raise ValueError(f"Need more than {window} aligned observations, got {len(aligned)}")

    y = aligned["__y__"].to_numpy()
    X = aligned[baseline.columns].to_numpy()
    n_obs, n_factors = X.shape

    residuals = np.full(n_obs, np.nan)
    betas = np.full((n_obs, n_factors), np.nan)
    intercepts = np.full(n_obs, np.nan)

    started = time.perf_counter()
    fit: HuberFit | None = None
    for t in range(window, n_obs):
        if fit is None or (t - window) % refit_every == 0:
            fit = fit_huber(X[t - window : t], y[t - window : t])  # strictly prior data
        offset = 0.0 if keep_intercept else fit.intercept
        residuals[t] = y[t] - X[t] @ fit.coef - offset
        betas[t] = fit.coef
        intercepts[t] = fit.intercept
    elapsed = time.perf_counter() - started

    index = aligned.index[window:]
    logger.info("Orthogonalized %s over %d dates in %.2fs", name, len(index), elapsed)
    return OrthogonalizedFactor(
        factor=pd.Series(residuals[window:], index=index, name=name),
        raw=aligned["__y__"].iloc[window:].rename(raw.name or GLP1_RAW),
        betas=pd.DataFrame(betas[window:], index=index, columns=baseline.columns),
        intercepts=pd.Series(intercepts[window:], index=index, name="intercept"),
        elapsed_seconds=elapsed,
    )


def build_glp1_factor(
    asset_returns: pd.DataFrame,
    baseline_factors: pd.DataFrame,
    window: int = ROLLING_WINDOW,
    refit_every: int = 1,
) -> OrthogonalizedFactor:
    """Raw GLP-1 basket -> rolling Huber orthogonalization -> ``GLP1_Ortho``."""
    raw = build_raw_glp1_basket(asset_returns)
    return orthogonalize_factor(raw, baseline_factors, window=window, refit_every=refit_every)


def factor_correlations(factor: pd.Series, baseline: pd.DataFrame) -> pd.Series:
    """Pearson correlation of ``factor`` with each baseline factor on overlapping dates."""
    aligned = pd.concat([factor.rename("__f__"), baseline], axis=1, join="inner").dropna()
    return aligned[baseline.columns].corrwith(aligned["__f__"]).rename(f"corr({factor.name})")
