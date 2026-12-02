"""Unit tests for the risk-model mathematics, using synthetic matrices only (no network)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import GLP1_FACTOR, TROJAN_GROSS_LEVERAGE, TROJAN_MAX_WEIGHT, TROJAN_NEUTRAL_FACTORS
from src.factor_builder import build_raw_glp1_basket, factor_correlations, orthogonalize_factor
from src.risk_attribution import (
    SPECIFIC_LABEL,
    asset_risk_contributions,
    bias_statistic,
    compare_models,
    construct_trojan_horse,
    factor_risk_decomposition,
    max_drawdown,
    portfolio_risk,
)
from src.risk_model import (
    RiskModelSnapshot,
    estimate_factor_covariance,
    run_baseline_and_augmented,
    run_risk_model,
)

TOL = 1e-6
N_ASSETS = 30
N_FACTORS = 6


# --------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------
@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20240101)


@pytest.fixture
def synthetic_model(rng):
    """Random but well-conditioned (w, X, F, delta) for a K-factor model."""
    exposures = rng.normal(0.0, 1.0, size=(N_ASSETS, N_FACTORS))
    root = rng.normal(0.0, 0.01, size=(N_FACTORS, N_FACTORS))
    factor_cov = root @ root.T + np.eye(N_FACTORS) * 1e-5  # symmetric positive definite
    specific_var = rng.uniform(1e-4, 9e-4, size=N_ASSETS)
    weights = rng.normal(0.0, 1.0, size=N_ASSETS)
    weights = weights / np.abs(weights).sum()
    return weights, exposures, factor_cov, specific_var


def _synthetic_factor_panel(rng, n_obs: int, n_factors: int) -> pd.DataFrame:
    mixing = np.eye(n_factors) + 0.3 * rng.normal(size=(n_factors, n_factors))
    data = rng.normal(0.0, 0.01, size=(n_obs, n_factors)) @ mixing
    index = pd.bdate_range("2020-01-01", periods=n_obs)
    return pd.DataFrame(data, index=index, columns=[f"F{k}" for k in range(n_factors)])


def _synthetic_raw_factor(rng, baseline: pd.DataFrame) -> pd.Series:
    beta = np.linspace(0.8, -0.6, baseline.shape[1])
    fat_tailed_noise = rng.standard_t(df=4, size=len(baseline)) * 0.004
    values = 0.0002 + baseline.to_numpy() @ beta + fat_tailed_noise
    return pd.Series(values, index=baseline.index, name="GLP1_Raw")


# --------------------------------------------------------------------------------------
# 1. Variance identity: total = systematic + idiosyncratic
# --------------------------------------------------------------------------------------
def test_total_variance_equals_systematic_plus_specific(synthetic_model):
    w, X, F, delta = synthetic_model
    risk = portfolio_risk(w, X, F, delta)

    full_cov = X @ F @ X.T + np.diag(delta)
    assert risk.total_variance == pytest.approx(w @ full_cov @ w, rel=1e-12)
    assert risk.systematic_variance == pytest.approx(w @ X @ F @ X.T @ w, rel=1e-12)
    assert risk.specific_variance == pytest.approx(np.sum(w**2 * delta), rel=1e-12)
    assert risk.total_variance == pytest.approx(
        risk.systematic_variance + risk.specific_variance, rel=1e-12
    )
    assert risk.total_vol == pytest.approx(np.sqrt(risk.total_variance))


def test_annualization_scales_variance_linearly(synthetic_model):
    w, X, F, delta = synthetic_model
    daily = portfolio_risk(w, X, F, delta)
    annual = portfolio_risk(w, X, F, delta, annualization_factor=252)
    assert annual.total_variance == pytest.approx(252 * daily.total_variance)


# --------------------------------------------------------------------------------------
# 2. Euler decomposition: %CR sums to exactly 100%
# --------------------------------------------------------------------------------------
def test_factor_pct_contributions_sum_to_100(synthetic_model):
    w, X, F, delta = synthetic_model
    decomposition = factor_risk_decomposition(w, X, F, delta)

    assert SPECIFIC_LABEL in decomposition.index
    assert len(decomposition) == N_FACTORS + 1
    assert abs(decomposition["pct_contribution"].sum() - 100.0) < TOL

    total_vol = portfolio_risk(w, X, F, delta).total_vol
    assert decomposition["contribution_to_risk"].sum() == pytest.approx(total_vol, rel=1e-10)


def test_asset_pct_contributions_sum_to_100(synthetic_model):
    w, X, F, delta = synthetic_model
    contributions = asset_risk_contributions(w, X, F, delta)
    assert abs(contributions["pct_contribution"].sum() - 100.0) < TOL


def test_asset_mctr_matches_finite_difference_gradient(synthetic_model):
    w, X, F, delta = synthetic_model
    mctr = asset_risk_contributions(w, X, F, delta)["mctr"].to_numpy()

    step = 1e-7
    numerical = np.empty_like(w)
    for i in range(len(w)):
        bump = np.zeros_like(w)
        bump[i] = step
        up = portfolio_risk(w + bump, X, F, delta).total_vol
        down = portfolio_risk(w - bump, X, F, delta).total_vol
        numerical[i] = (up - down) / (2 * step)
    np.testing.assert_allclose(mctr, numerical, rtol=1e-5, atol=1e-9)


def test_decomposition_rejects_mismatched_shapes(synthetic_model):
    w, X, F, delta = synthetic_model
    with pytest.raises(ValueError):
        factor_risk_decomposition(w[:-1], X, F, delta)
    with pytest.raises(ValueError):
        portfolio_risk(w, X, F[:-1, :-1], delta)


# --------------------------------------------------------------------------------------
# 3. Orthogonalized GLP-1 factor is uncorrelated with the baseline factors
# --------------------------------------------------------------------------------------
def test_orthogonalized_factor_uncorrelated_with_baseline(rng):
    baseline = _synthetic_factor_panel(rng, n_obs=1500, n_factors=5)
    raw = _synthetic_raw_factor(rng, baseline)

    result = orthogonalize_factor(raw, baseline, window=252, refit_every=5)
    raw_corr = factor_correlations(raw, baseline)
    ortho_corr = factor_correlations(result.factor, baseline)

    assert raw_corr.abs().max() > 0.3, "sanity check: raw basket must load on baseline factors"
    assert ortho_corr.abs().max() < 0.1
    assert result.factor.name == GLP1_FACTOR
    assert len(result.factor) == len(baseline) - 252


def test_orthogonalization_has_no_lookahead(rng):
    baseline = _synthetic_factor_panel(rng, n_obs=400, n_factors=4)
    raw = _synthetic_raw_factor(rng, baseline)
    cutoff = baseline.index[300]

    shocked_raw = raw.where(raw.index < cutoff, raw + 0.05)
    original = orthogonalize_factor(raw, baseline, window=120)
    shocked = orthogonalize_factor(shocked_raw, baseline, window=120)

    before = original.factor.index < cutoff
    pd.testing.assert_series_equal(original.factor[before], shocked.factor[before])
    assert not np.allclose(original.factor[~before], shocked.factor[~before])


def test_raw_basket_is_long_minus_short_equal_weight():
    index = pd.bdate_range("2024-01-01", periods=3)
    returns = pd.DataFrame(
        {"A": [0.01, 0.02, 0.03], "B": [0.03, 0.00, 0.01], "C": [0.00, -0.01, 0.02]}, index=index
    )
    basket = build_raw_glp1_basket(returns, long_leg=("A", "B"), short_leg=("C",))
    expected = (returns["A"] + returns["B"]) / 2 - returns["C"]
    np.testing.assert_allclose(basket.to_numpy(), expected.to_numpy())

    with pytest.raises(ValueError):
        build_raw_glp1_basket(returns, long_leg=("A", "MISSING"), short_leg=("C",))


# --------------------------------------------------------------------------------------
# Risk model estimation
# --------------------------------------------------------------------------------------
def test_factor_covariance_is_symmetric_positive_definite(rng):
    factors = _synthetic_factor_panel(rng, n_obs=252, n_factors=8).to_numpy()
    cov = estimate_factor_covariance(factors)
    np.testing.assert_allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0
    # Correlation shrinkage preserves the sample variances on the diagonal.
    np.testing.assert_allclose(np.diag(cov), factors.var(axis=0), rtol=1e-10)


def test_risk_model_recovers_true_exposures(rng):
    n_obs, n_assets = 400, 8
    factors = _synthetic_factor_panel(rng, n_obs=n_obs, n_factors=3)
    true_x = rng.normal(0.0, 1.0, size=(n_assets, 3))
    noise_sd = 0.005
    returns = factors.to_numpy() @ true_x.T + rng.normal(0.0, noise_sd, size=(n_obs, n_assets))
    assets = pd.DataFrame(returns, index=factors.index, columns=[f"A{i}" for i in range(n_assets)])

    result = run_risk_model(assets, factors, name="Synthetic", window=252, rebalance_freq=50)
    snap = result.latest()

    np.testing.assert_allclose(snap.exposures.to_numpy(), true_x, atol=0.15)
    np.testing.assert_allclose(snap.specific_var.to_numpy(), noise_sd**2, rtol=0.35)
    assert result.dates.is_monotonic_increasing
    assert result.dates[-1] == factors.index[-1]
    assert result.elapsed_seconds >= 0.0


def _snapshot_with_factors(rng, factor_names: tuple[str, ...], n_assets: int = 40) -> RiskModelSnapshot:
    assets = [f"S{i}" for i in range(n_assets)]
    k = len(factor_names)
    root = rng.normal(0.0, 0.01, size=(k, k))
    return RiskModelSnapshot(
        date=pd.Timestamp("2025-01-02"),
        exposures=pd.DataFrame(rng.normal(0.0, 1.0, (n_assets, k)), index=assets, columns=factor_names),
        factor_cov=pd.DataFrame(root @ root.T + np.eye(k) * 1e-5, index=factor_names, columns=factor_names),
        specific_var=pd.Series(rng.uniform(1e-4, 4e-4, n_assets), index=assets),
        r_squared=pd.Series(0.5, index=assets),
    )


# --------------------------------------------------------------------------------------
# Trojan Horse optimizer
# --------------------------------------------------------------------------------------
def test_trojan_horse_satisfies_constraints(rng):
    factors = ("Mkt-RF", "SMB", "XLV", "XLP", GLP1_FACTOR)
    snap = _snapshot_with_factors(rng, factors)

    portfolio = construct_trojan_horse(snap)
    w = portfolio.weights

    assert abs(w.sum()) < TOL, "dollar neutral"
    for name in TROJAN_NEUTRAL_FACTORS:
        assert abs(portfolio.factor_exposures[name]) < TOL, f"neutral to {name}"
    assert portfolio.factor_exposures[GLP1_FACTOR] > 0.5
    assert w.abs().sum() <= TROJAN_GROSS_LEVERAGE + TOL
    assert w.abs().max() <= TROJAN_MAX_WEIGHT + TOL


def test_trojan_horse_requires_target_factor(rng):
    snap = _snapshot_with_factors(rng, ("Mkt-RF", "XLV", "XLP"))
    with pytest.raises(ValueError):
        construct_trojan_horse(snap)


# --------------------------------------------------------------------------------------
# End-to-end thesis check on synthetic data
# --------------------------------------------------------------------------------------
def test_baseline_model_underestimates_hidden_thematic_risk(rng):
    """Assets load on a hidden theme orthogonal to the baseline factors.

    The Baseline model pushes that common exposure into Delta (assumed diagonal), so it
    under-forecasts the risk of a portfolio concentrated in the theme; the Augmented model
    captures it.
    """
    n_obs, n_assets = 380, 25
    baseline = _synthetic_factor_panel(rng, n_obs=n_obs, n_factors=3)
    baseline = baseline.set_axis(["Mkt-RF", "XLV", "XLP"], axis=1)
    theme = pd.Series(rng.normal(0.0, 0.012, n_obs), index=baseline.index, name=GLP1_FACTOR)

    x_base = rng.normal(0.0, 1.0, size=(n_assets, 3))
    x_theme = rng.normal(0.0, 1.0, size=n_assets)
    noise_sd = 0.006
    returns = (
        baseline.to_numpy() @ x_base.T
        + np.outer(theme.to_numpy(), x_theme)
        + rng.normal(0.0, noise_sd, size=(n_obs, n_assets))
    )
    assets = pd.DataFrame(returns, index=baseline.index, columns=[f"S{i}" for i in range(n_assets)])

    base_model, aug_model = run_baseline_and_augmented(
        assets, baseline, theme, window=252, rebalance_freq=200
    )
    base_snap, aug_snap = base_model.latest(), aug_model.latest()
    portfolio = construct_trojan_horse(aug_snap)

    comparison = compare_models(portfolio.weights, {"Baseline": base_snap, "Augmented": aug_snap})
    true_x = np.column_stack([x_base, x_theme])
    true_f = np.cov(np.column_stack([baseline.to_numpy(), theme.to_numpy()]), rowvar=False)
    w = portfolio.weights.to_numpy()
    true_vol = portfolio_risk(w, true_x, true_f, np.full(n_assets, noise_sd**2), 252).total_vol

    base_vol = comparison.loc["Baseline", "total_vol"]
    aug_vol = comparison.loc["Augmented", "total_vol"]
    assert base_vol < 0.6 * aug_vol, "baseline should materially under-forecast thematic risk"
    assert abs(aug_vol - true_vol) / true_vol < 0.25
    assert comparison.loc["Augmented", "glp1_pct_contribution"] > 50.0
    assert np.isnan(comparison.loc["Baseline", "glp1_pct_contribution"])


# --------------------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------------------
def test_max_drawdown_on_known_path():
    returns = pd.Series([0.10, -0.50, 0.20, 0.10])
    # Wealth: 1.10 -> 0.55 -> 0.66 -> 0.726; peak 1.10, trough 0.55 => -50%.
    assert max_drawdown(returns) == pytest.approx(-0.50)


def test_bias_statistic_is_one_for_correct_forecast(rng):
    vol = pd.Series(rng.uniform(0.005, 0.02, 20_000))
    realized = pd.Series(rng.normal(0.0, 1.0, 20_000)) * vol
    assert bias_statistic(realized, vol) == pytest.approx(1.0, abs=0.03)
    assert bias_statistic(realized, vol / 2) == pytest.approx(2.0, abs=0.06)
