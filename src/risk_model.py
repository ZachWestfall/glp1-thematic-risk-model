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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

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

    def subset(self, assets: Sequence[str]) -> RiskModelSnapshot:
        """New snapshot restricted to ``assets`` (factor covariance unchanged)."""
        names = list(assets)
        unknown = sorted(set(names) - set(self.exposures.index))
        if unknown:
            raise KeyError(f"Assets not in the {self.date.date()} snapshot: {unknown}")
        return replace(
            self,
            exposures=self.exposures.loc[names],
            specific_var=self.specific_var.loc[names],
            r_squared=self.r_squared.loc[names],
        )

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


def _residualize(target: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """OLS residual of ``target`` on [1, controls]: exactly orthogonal to them in-sample."""
    design = np.column_stack([np.ones(len(target)), controls])
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    return target - design @ coef


def _orthogonalize_window(frame: pd.DataFrame, targets: Sequence[str]) -> pd.DataFrame:
    """Replace each target column by its in-window residual on the other columns.

    Uses only the window's own data (which ends at the snapshot date), so it adds no
    look-ahead. By Frisch-Waugh-Lovell, an OLS regression on the orthogonalized columns
    returns the same coefficients on the controls as a regression without the targets.
    """
    controls = frame[[c for c in frame.columns if c not in set(targets)]].to_numpy()
    return frame.assign(**{t: _residualize(frame[t].to_numpy(), controls) for t in targets})


def _asset_design(
    asset: str,
    factor_obs: np.ndarray,
    override_window: pd.DataFrame | None,
    override_idx: int | None,
    control_idx: list[int],
    residualize_override: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Regressors for one asset (theme column swapped for its override) and a validity mask."""
    if override_window is None or override_idx is None or asset not in override_window.columns:
        return factor_obs, np.ones(len(factor_obs), dtype=bool)
    override = override_window[asset].to_numpy(dtype=float)
    valid = np.isfinite(override)
    if residualize_override and valid.sum() > len(control_idx) + 1:
        resid = np.full_like(override, np.nan)
        resid[valid] = _residualize(override[valid], factor_obs[valid][:, control_idx])
        override = resid
    design = factor_obs.copy()
    design[:, override_idx] = override
    return design, valid


def estimate_snapshot(
    date: pd.Timestamp,
    asset_window: pd.DataFrame,
    factor_window: pd.DataFrame,
    min_obs: int = MIN_OBSERVATIONS,
    orthogonalize: Sequence[str] = (),
    override_window: pd.DataFrame | None = None,
    override_column: str = GLP1_FACTOR,
) -> RiskModelSnapshot:
    """Estimate X, F and Delta from one trailing window.

    ``orthogonalize``: factor columns residualized on the others inside this window.
    ``override_window``: per-asset replacement series for ``override_column`` (e.g. a
    leave-one-out factor for each basket constituent). F is still estimated on the
    common factor, so only those assets' exposures and specific variances change.
    """
    frame = _orthogonalize_window(factor_window, orthogonalize) if orthogonalize else factor_window
    F_obs = frame.to_numpy()
    names = list(factor_window.columns)
    n_factors = F_obs.shape[1]
    required = max(min_obs, n_factors + 2)
    override_idx = names.index(override_column) if override_window is not None else None
    control_idx = [i for i, n in enumerate(names) if n not in set(orthogonalize)]
    residualize_override = override_column in set(orthogonalize)

    exposures, specific, r_squared = {}, {}, {}
    for asset in asset_window.columns:
        y = asset_window[asset].to_numpy()
        design, valid = _asset_design(asset, F_obs, override_window, override_idx, control_idx, residualize_override)
        mask = np.isfinite(y) & valid
        n_valid = int(mask.sum())
        if n_valid < required:
            continue
        fit = fit_huber(design[mask], y[mask])
        ssr = float(fit.residuals @ fit.residuals)
        sst = float(((y[mask] - y[mask].mean()) ** 2).sum())
        exposures[asset] = fit.coef
        specific[asset] = max(ssr / (n_valid - n_factors - 1), _MIN_VARIANCE)
        r_squared[asset] = 1.0 - ssr / sst if sst > 0 else np.nan

    if not exposures:
        raise ValueError(f"No asset had >= {required} observations in the window ending {date}")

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
    orthogonalize_in_window: Sequence[str] = (),
    asset_factor_overrides: Mapping[str, pd.Series] | None = None,
    override_column: str = GLP1_FACTOR,
) -> RiskModelResult:
    """Estimate the rolling risk model; ``n_jobs`` parallelises across rebalance dates.

    ``min_obs`` defaults to ``min(MIN_OBSERVATIONS, window)`` so short windows work.
    ``orthogonalize_in_window`` and ``asset_factor_overrides`` are passed to every
    ``estimate_snapshot`` (see there).
    """
    if rebalance_freq < 1:
        raise ValueError("rebalance_freq must be >= 1")
    if min_obs is None:
        min_obs = min(MIN_OBSERVATIONS, window)
    if min_obs > window:
        raise ValueError(f"min_obs ({min_obs}) cannot exceed window ({window})")

    factors = factor_returns.dropna()
    unknown = sorted(set(orthogonalize_in_window) - set(factors.columns))
    if unknown:
        raise ValueError(f"Cannot orthogonalize unknown factors: {unknown}")
    if asset_factor_overrides and override_column not in factors.columns:
        raise ValueError(f"override_column {override_column!r} is not a factor")
    assets = asset_excess_returns.reindex(factors.index)
    if len(factors) < window:
        raise ValueError(f"{name}: need >= {window} factor observations, got {len(factors)}")
    overrides = (
        pd.DataFrame({k: v for k, v in asset_factor_overrides.items() if k in assets.columns}).reindex(factors.index)
        if asset_factor_overrides else None
    )

    positions = _rebalance_positions(len(factors), window, rebalance_freq)
    started = time.perf_counter()
    snapshots = Parallel(n_jobs=n_jobs)(
        delayed(estimate_snapshot)(
            factors.index[end],
            assets.iloc[end - window + 1 : end + 1],
            factors.iloc[end - window + 1 : end + 1],
            min_obs,
            tuple(orthogonalize_in_window),
            overrides.iloc[end - window + 1 : end + 1] if overrides is not None else None,
            override_column,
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
    orthogonalize_in_window: Sequence[str] = (),
    asset_factor_overrides: Mapping[str, pd.Series] | None = None,
    **kwargs,
) -> tuple[RiskModelResult, RiskModelResult]:
    """Estimate Baseline and Augmented (Baseline + GLP1_Ortho) models on identical dates.

    Both models are restricted to dates where the orthogonalized factor exists, so every
    snapshot pair is estimated on exactly the same windows (an apples-to-apples test).
    In-window orthogonalization and leave-one-out overrides apply to the Augmented model only.
    """
    augmented = pd.concat([baseline_factors, glp1_factor.rename(GLP1_FACTOR)], axis=1, join="inner").dropna()
    baseline = augmented[list(baseline_factors.columns)]
    base_result = run_risk_model(asset_excess_returns, baseline, BASELINE_MODEL, **kwargs)
    aug_result = run_risk_model(
        asset_excess_returns, augmented, AUGMENTED_MODEL,
        orthogonalize_in_window=orthogonalize_in_window, asset_factor_overrides=asset_factor_overrides, **kwargs,
    )
    return base_result, aug_result
