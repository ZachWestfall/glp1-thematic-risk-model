"""Theme experiments: build a thematic factor and its Baseline/Augmented models from a spec.

The same function builds the real GLP-1 theme and every placebo, so any difference
between them can only come from the basket's constituents, never from the machinery.
``ThemeConfig`` switches each circularity fix on or off:

* ``weighting="inverse_vol"``  no single volatile name dominates the factor
* ``leave_one_out``            constituents' exposures exclude their own returns
* ``in_window_ortho``          theme exactly orthogonal to the baseline in each window (FWL)
* ``dual_neutral``             Trojan Horse neutral under the Baseline model's own betas too
* ``baseline_set``             "institutional" adds industry factors to the baseline
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.config import AUGMENTED_MODEL, GLP1_FACTOR, GLP1_LONG, GLP1_SHORT, ThemeConfig
from src.data_loader import MarketData
from src.factor_builder import (
    OrthogonalizedFactor,
    build_raw_glp1_basket,
    leave_one_out_factors,
    orthogonalize_factor,
)
from src.portfolio_construction import construct_trojan_horse, dual_neutral_exposures
from src.risk_model import RiskModelResult, RiskModelSnapshot, run_baseline_and_augmented, run_risk_model


@dataclass(frozen=True)
class ThemeSpec:
    name: str
    long_leg: tuple[str, ...]
    short_leg: tuple[str, ...]

    @property
    def members(self) -> tuple[str, ...]:
        return self.long_leg + self.short_leg


@dataclass(frozen=True)
class ThemeModels:
    theme: ThemeSpec
    factor: OrthogonalizedFactor
    baseline: RiskModelResult
    augmented: RiskModelResult
    baseline_factors: pd.DataFrame  # the baseline factor set these models were estimated on


GLP1_THEME = ThemeSpec("GLP-1", GLP1_LONG, GLP1_SHORT)


def baseline_frame(data: MarketData, cfg: ThemeConfig) -> pd.DataFrame:
    """Baseline factor returns for ``cfg.baseline_set``."""
    if cfg.baseline_set == "spec":
        return data.baseline_factors
    if data.industry_factors is None or data.industry_factors.empty:
        raise ValueError("baseline_set='institutional' needs MarketData.industry_factors")
    return pd.concat([data.baseline_factors, data.industry_factors], axis=1, join="inner")


def build_theme_factor(data: MarketData, theme: ThemeSpec, cfg: ThemeConfig) -> OrthogonalizedFactor:
    raw = build_raw_glp1_basket(data.asset_returns, theme.long_leg, theme.short_leg, weighting=cfg.weighting)
    return orthogonalize_factor(raw, baseline_frame(data, cfg), window=cfg.window, refit_every=cfg.refit_every)


def _augmented_options(
    data: MarketData, theme: ThemeSpec, cfg: ThemeConfig, baseline: pd.DataFrame
) -> tuple[tuple[str, ...], dict[str, pd.Series] | None]:
    """(columns to orthogonalize in-window, leave-one-out overrides) for the Augmented model."""
    ortho = (GLP1_FACTOR,) if cfg.in_window_ortho else ()
    overrides = (
        leave_one_out_factors(
            data.asset_returns, baseline, theme.long_leg, theme.short_leg,
            window=cfg.window, refit_every=cfg.refit_every, weighting=cfg.weighting,
        )
        if cfg.leave_one_out else None
    )
    return ortho, overrides


def build_theme_models(
    data: MarketData,
    theme: ThemeSpec,
    cfg: ThemeConfig,
    n_jobs: int = 1,
    baseline: RiskModelResult | None = None,
) -> ThemeModels:
    """Factor + Baseline + Augmented models. A precomputed ``baseline`` is reused when its
    snapshot dates and factors match (they do whenever themes share the same config)."""
    base_factors = baseline_frame(data, cfg)
    factor = build_theme_factor(data, theme, cfg)
    ortho, overrides = _augmented_options(data, theme, cfg, base_factors)

    if baseline is not None and baseline.factor_names == tuple(base_factors.columns):
        factors = pd.concat([base_factors, factor.factor.rename(GLP1_FACTOR)], axis=1, join="inner").dropna()
        augmented = run_risk_model(
            data.asset_excess_returns, factors, AUGMENTED_MODEL, window=cfg.window,
            rebalance_freq=cfg.rebalance_freq, n_jobs=n_jobs,
            orthogonalize_in_window=ortho, asset_factor_overrides=overrides,
        )
        if augmented.dates.equals(baseline.dates):
            return ThemeModels(theme, factor, baseline, augmented, base_factors)
    base, aug = run_baseline_and_augmented(
        data.asset_excess_returns, base_factors, factor.factor,
        orthogonalize_in_window=ortho, asset_factor_overrides=overrides,
        window=cfg.window, rebalance_freq=cfg.rebalance_freq, n_jobs=n_jobs,
    )
    return ThemeModels(theme, factor, base, aug, base_factors)


def trojan_constructor(cfg: ThemeConfig):
    """Portfolio constructor for walk-forward tests, honoring ``cfg.dual_neutral``."""
    def construct(augmented: RiskModelSnapshot, baseline: RiskModelSnapshot) -> pd.Series:
        extra = dual_neutral_exposures(baseline) if cfg.dual_neutral else None
        return construct_trojan_horse(augmented, extra_neutral_exposures=extra).weights

    return construct
