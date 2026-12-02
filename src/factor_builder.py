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

from src.config import (
    GLP1_FACTOR,
    GLP1_LONG,
    GLP1_RAW,
    GLP1_SHORT,
    INVERSE_VOL_WINDOW,
    ROLLING_WINDOW,
    WEIGHTINGS,
)
from src.robust import HuberFit, fit_huber

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OrthogonalizedFactor:
    factor: pd.Series  # orthogonalized factor return (out-of-sample residual)
    raw: pd.Series  # raw basket aligned to the same dates
    betas: pd.DataFrame  # loadings on the baseline factors used at each date
    intercepts: pd.Series
    elapsed_seconds: float


def _leg_weights(returns: pd.DataFrame, weighting: str, vol_window: int) -> pd.DataFrame:
    """Per-day weights within one leg (sum to 1 over the names that traded that day).

    ``inverse_vol`` uses trailing volatility *lagged one day*, so the weight applied to the
    return on day t depends only on returns through t-1 (no look-ahead).
    """
    traded = returns.notna()
    if weighting == "equal":
        raw = traded.astype(float)
    elif weighting == "inverse_vol":
        vol = returns.rolling(vol_window, min_periods=vol_window // 2).std().shift(1)
        raw = (1.0 / vol).where(traded & (vol > 0))
    else:
        raise ValueError(f"Unknown weighting {weighting!r}; expected one of {WEIGHTINGS}")
    return raw.div(raw.sum(axis=1, min_count=1), axis=0)


def basket_components(
    asset_returns: pd.DataFrame,
    long_leg: Sequence[str] = GLP1_LONG,
    short_leg: Sequence[str] = GLP1_SHORT,
    weighting: str = "equal",
    vol_window: int = INVERSE_VOL_WINDOW,
) -> pd.DataFrame:
    """Signed, weighted daily return contribution of each constituent (row sums = basket)."""
    missing = sorted((set(long_leg) | set(short_leg)) - set(asset_returns.columns))
    if missing:
        raise ValueError(f"Basket constituents missing from returns: {missing}")
    legs = []
    for leg, sign in ((list(long_leg), 1.0), (list(short_leg), -1.0)):
        weights = _leg_weights(asset_returns[leg], weighting, vol_window)
        legs.append(sign * weights * asset_returns[leg])
    components = pd.concat(legs, axis=1)
    both_legs = legs[0].notna().any(axis=1) & legs[1].notna().any(axis=1)
    return components.loc[both_legs]


def build_raw_glp1_basket(
    asset_returns: pd.DataFrame,
    long_leg: Sequence[str] = GLP1_LONG,
    short_leg: Sequence[str] = GLP1_SHORT,
    weighting: str = "equal",
    vol_window: int = INVERSE_VOL_WINDOW,
) -> pd.Series:
    """Long-minus-short basket; each leg weights whichever names traded that day."""
    components = basket_components(asset_returns, long_leg, short_leg, weighting, vol_window)
    return components.sum(axis=1, min_count=1).rename(GLP1_RAW).dropna()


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


def leave_one_out_factors(
    asset_returns: pd.DataFrame,
    baseline: pd.DataFrame,
    long_leg: Sequence[str],
    short_leg: Sequence[str],
    window: int = ROLLING_WINDOW,
    refit_every: int = 1,
    weighting: str = "equal",
    vol_window: int = INVERSE_VOL_WINDOW,
) -> dict[str, pd.Series]:
    """For each constituent i, the orthogonalized factor built from the basket WITHOUT i.

    Regressing constituent i on the full factor picks up c_i * Var(e_i): the stock
    correlating with its own idiosyncratic return. Its exposure to the leave-one-out factor
    measures only genuine co-movement with the rest of the theme.
    """
    if len(long_leg) < 2 or len(short_leg) < 2:
        raise ValueError("Leave-one-out needs at least two names in each leg")
    factors = {}
    for ticker in (*long_leg, *short_leg):
        raw = build_raw_glp1_basket(
            asset_returns,
            tuple(t for t in long_leg if t != ticker),
            tuple(t for t in short_leg if t != ticker),
            weighting=weighting,
            vol_window=vol_window,
        )
        factors[ticker] = orthogonalize_factor(
            raw, baseline, window=window, refit_every=refit_every, name=f"{GLP1_FACTOR} ex {ticker}"
        ).factor
    return factors


def factor_correlations(factor: pd.Series, baseline: pd.DataFrame) -> pd.Series:
    """Pearson correlation of ``factor`` with each baseline factor on overlapping dates."""
    aligned = pd.concat([factor.rename("__f__"), baseline], axis=1, join="inner").dropna()
    return aligned[baseline.columns].corrwith(aligned["__f__"]).rename(f"corr({factor.name})")
