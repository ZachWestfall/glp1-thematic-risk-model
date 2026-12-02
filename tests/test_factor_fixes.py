"""Tests for the root-cause fixes: inverse-vol legs, leave-one-out exposures, in-window
orthogonalization (Frisch-Waugh-Lovell) and the industry-aware Institutional baseline."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.config import GLP1_FACTOR, INDUSTRY_ETFS, ThemeConfig, patched_config, validation_config
from src.data_loader import build_industry_factors
from src.experiment import GLP1_THEME, baseline_frame, build_theme_models
from src.factor_builder import (
    basket_components,
    build_raw_glp1_basket,
    leave_one_out_factors,
    orthogonalize_factor,
)
from src.risk_model import run_baseline_and_augmented, run_risk_model
from src.validation import basket_variance_shares

LONG = ("L1", "L2", "L3", "ZZZ")
SHORT = ("S1", "S2", "S3", "S4", "S5")
BASE_COLS = ["Mkt-RF", "XLV", "XLP"]


@pytest.fixture
def panel():
    """ZZZ is a basket member with zero true theme loading and 4x the idiosyncratic vol."""
    rng = np.random.default_rng(5)
    n_obs = 700
    index = pd.bdate_range("2020-01-01", periods=n_obs)
    baseline = pd.DataFrame(rng.normal(0, 0.008, (n_obs, 3)), index=index, columns=BASE_COLS)
    theme = rng.normal(0, 0.012, n_obs)
    loadings = {"L1": 1.0, "L2": 1.0, "L3": 1.0, "ZZZ": 0.0, **{s: -1.0 for s in SHORT}}
    returns = pd.DataFrame({
        t: baseline.to_numpy() @ rng.normal(0, 0.5, 3) + b * theme
        + rng.normal(0, 0.04 if t == "ZZZ" else 0.012, n_obs)
        for t, b in loadings.items()
    }, index=index)
    return returns, baseline


# --------------------------------------------------------------------------------------
# F1: inverse-volatility legs
# --------------------------------------------------------------------------------------
def test_components_sum_to_basket_for_both_weightings(panel):
    returns, _ = panel
    for weighting in ("equal", "inverse_vol"):
        components = basket_components(returns, LONG, SHORT, weighting=weighting)
        basket = build_raw_glp1_basket(returns, LONG, SHORT, weighting=weighting)
        np.testing.assert_allclose(components.sum(axis=1).loc[basket.index], basket)


def test_inverse_vol_weights_use_only_past_data(panel):
    returns, _ = panel
    cutoff = returns.index[400]
    shocked = returns.mul(np.where(returns.index >= cutoff, 4.0, 1.0), axis=0)
    original = build_raw_glp1_basket(returns, LONG, SHORT, weighting="inverse_vol")
    perturbed = build_raw_glp1_basket(shocked, LONG, SHORT, weighting="inverse_vol")
    before = original.index < cutoff
    pd.testing.assert_series_equal(original[before], perturbed[before])


def test_inverse_vol_shrinks_the_dominant_names_variance_share(panel):
    returns, _ = panel
    equal = basket_variance_shares(returns, LONG, SHORT, weighting="equal")
    inv = basket_variance_shares(returns, LONG, SHORT, weighting="inverse_vol")
    assert inv["var_share_pct"].sum() == pytest.approx(100.0, abs=1e-8)
    assert inv.loc["ZZZ", "var_share_pct"] < 0.5 * equal.loc["ZZZ", "var_share_pct"]


def test_unknown_weighting_is_rejected(panel):
    returns, _ = panel
    with pytest.raises(ValueError):
        build_raw_glp1_basket(returns, LONG, SHORT, weighting="cap_weighted")


# --------------------------------------------------------------------------------------
# F2: leave-one-out exposures inside the risk model
# --------------------------------------------------------------------------------------
def test_leave_one_out_overrides_remove_mechanical_exposure(panel):
    returns, baseline = panel
    theme = orthogonalize_factor(build_raw_glp1_basket(returns, LONG, SHORT), baseline, window=120, refit_every=10)
    factors = pd.concat([baseline, theme.factor], axis=1).dropna()
    loo = leave_one_out_factors(returns, baseline, LONG, SHORT, window=120, refit_every=10)

    plain = run_risk_model(returns, factors, "Aug", window=252, rebalance_freq=1000).latest()
    fixed = run_risk_model(returns, factors, "Aug", window=252, rebalance_freq=1000,
                           asset_factor_overrides=loo).latest()
    assert plain.exposures.loc["ZZZ", GLP1_FACTOR] > 0.5
    assert abs(fixed.exposures.loc["ZZZ", GLP1_FACTOR]) < 0.3
    assert fixed.exposures.loc["L1", GLP1_FACTOR] > 0.2  # genuine loading survives
    # non-constituents are untouched by the override
    pd.testing.assert_frame_equal(fixed.factor_cov, plain.factor_cov)


# --------------------------------------------------------------------------------------
# F3: in-window orthogonalization (Frisch-Waugh-Lovell)
# --------------------------------------------------------------------------------------
def test_in_window_orthogonalization_preserves_baseline_betas(panel):
    returns, baseline = panel
    rng = np.random.default_rng(9)
    # A theme that is strongly correlated with Mkt-RF inside the window (not orthogonal).
    theme = (0.8 * baseline["Mkt-RF"] + rng.normal(0, 0.006, len(baseline))).rename(GLP1_FACTOR)
    kwargs = {"window": 252, "rebalance_freq": 1000}

    base, aug_raw = run_baseline_and_augmented(returns, baseline, theme, **kwargs)
    _, aug_fwl = run_baseline_and_augmented(returns, baseline, theme, orthogonalize_in_window=(GLP1_FACTOR,), **kwargs)
    base_x = base.latest().exposures[BASE_COLS]
    raw_gap = (aug_raw.latest().exposures[BASE_COLS] - base_x).abs().to_numpy().max()
    fwl_gap = (aug_fwl.latest().exposures[BASE_COLS] - base_x).abs().to_numpy().max()

    assert raw_gap > 0.2, "omitted-variable shift without in-window orthogonalization"
    assert fwl_gap < 0.05, "FWL: an in-window-orthogonal regressor leaves other betas (nearly) unchanged"
    cross = aug_fwl.latest().factor_cov.loc[GLP1_FACTOR, BASE_COLS].abs().max()
    assert cross < 1e-10, "theme is exactly uncorrelated with baseline factors in-window"


# --------------------------------------------------------------------------------------
# F5: Institutional baseline
# --------------------------------------------------------------------------------------
def test_industry_factors_are_relative_to_parent_sector():
    index = pd.bdate_range("2024-01-01", periods=3)
    returns = pd.DataFrame({"IHI": [0.02, 0.0, -0.01], "XLV": [0.01, 0.01, 0.01]}, index=index)
    factors = build_industry_factors(returns, {"IHI": "XLV", "MISSING": "XLV"})
    assert list(factors.columns) == ["IHI"]
    np.testing.assert_allclose(factors["IHI"], [0.01, -0.01, -0.02])


def test_industry_etf_map_points_to_sector_parents():
    assert set(INDUSTRY_ETFS.values()) <= {"XLV", "XLP", "XLY", "XLI"}
    assert "JETS" in INDUSTRY_ETFS and "IHI" in INDUSTRY_ETFS


def test_institutional_baseline_requires_industry_factors(synthetic_market):
    with pytest.raises(ValueError):
        baseline_frame(synthetic_market, ThemeConfig(baseline_set="institutional"))


def test_theme_config_validates_choices():
    with pytest.raises(ValueError):
        ThemeConfig(weighting="cap_weighted")
    with pytest.raises(ValueError):
        ThemeConfig(baseline_set="bespoke")
    with pytest.raises(ValueError):
        validation_config("bespoke", "spec")
    assert validation_config("original", "institutional") == ThemeConfig(refit_every=5, baseline_set="institutional")
    assert validation_config("patched", "spec").leave_one_out
    patched = patched_config(window=100)
    assert patched.leave_one_out and patched.in_window_ortho and patched.dual_neutral
    assert patched.weighting == "inverse_vol" and patched.window == 100


def test_patched_institutional_models_run_end_to_end(synthetic_market):
    rng = np.random.default_rng(3)
    industry = pd.DataFrame(
        rng.normal(0, 0.005, (len(synthetic_market.asset_returns), 2)),
        index=synthetic_market.asset_returns.index, columns=["IHI", "JETS"],
    )
    data = replace(synthetic_market, industry_factors=industry)
    cfg = patched_config(window=100, rebalance_freq=40, refit_every=5, baseline_set="institutional")
    models = build_theme_models(data, GLP1_THEME, cfg)

    assert {"IHI", "JETS"} <= set(models.baseline.factor_names)
    assert list(models.baseline_factors.columns) == list(models.baseline.factor_names)
    assert models.augmented.factor_names[-1] == GLP1_FACTOR
