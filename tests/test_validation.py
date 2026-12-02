"""Tests for the circularity validation suite (synthetic data, fully offline)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import block_bootstrap_bias_diff, diebold_mariano, qlike_loss, walk_forward_backtest
from src.config import GLP1_FACTOR, TROJAN_NEUTRAL_FACTORS, ThemeConfig
from src.experiment import GLP1_THEME, ThemeSpec, build_theme_models, trojan_constructor
from src.factor_builder import build_raw_glp1_basket, orthogonalize_factor
from src.risk_attribution import (
    alpha_portfolio,
    construct_trojan_horse,
    dual_neutral_exposures,
    min_variance_portfolio,
)
from src.risk_model import RiskModelSnapshot
from src.validation import (
    basket_variance_shares,
    criteria_scorecard,
    dose_response_summary,
    format_validation_report,
    leave_one_out_factors,
    matched_placebo_themes,
    mechanical_exposure_table,
    momentum_signal,
    placebo_distribution,
    random_placebo_themes,
    random_portfolio_dose_response,
    residual_structure,
    run_validation,
)

WINDOW, REBALANCE = 100, 40
CFG = ThemeConfig(window=WINDOW, rebalance_freq=REBALANCE, refit_every=5)
TOL = 1e-6

LONG = ("L1", "L2", "L3", "ZZZ")  # ZZZ: basket member with NO true theme loading, very high idio vol
SHORT = ("S1", "S2", "S3", "S4", "S5")


# --------------------------------------------------------------------------------------
# Synthetic helpers
# --------------------------------------------------------------------------------------
@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(11)


@pytest.fixture
def self_inclusion_panel(rng):
    n_obs = 650
    index = pd.bdate_range("2020-01-01", periods=n_obs)
    baseline = pd.DataFrame(rng.normal(0, 0.008, (n_obs, 3)), index=index, columns=["Mkt-RF", "XLV", "XLP"])
    theme = rng.normal(0, 0.012, n_obs)
    loadings = {"L1": 1.0, "L2": 1.0, "L3": 1.0, "ZZZ": 0.0, **{s: -1.0 for s in SHORT}}
    idio = {t: (0.04 if t == "ZZZ" else 0.012) for t in loadings}
    data = {
        t: baseline.to_numpy() @ rng.normal(0, 0.5, 3) + loadings[t] * theme + rng.normal(0, idio[t], n_obs)
        for t in loadings
    }
    return pd.DataFrame(data, index=index), baseline


def _snapshot(rng, factor_names, n_assets=40, exposures=None) -> RiskModelSnapshot:
    assets = [f"S{i}" for i in range(n_assets)]
    k = len(factor_names)
    root = rng.normal(0, 0.01, (k, k))
    x = exposures if exposures is not None else rng.normal(0, 1, (n_assets, k))
    return RiskModelSnapshot(
        date=pd.Timestamp("2025-01-02"),
        exposures=pd.DataFrame(x, index=assets, columns=factor_names),
        factor_cov=pd.DataFrame(root @ root.T + np.eye(k) * 1e-5, index=factor_names, columns=factor_names),
        specific_var=pd.Series(rng.uniform(1e-4, 4e-4, n_assets), index=assets),
        r_squared=pd.Series(0.5, index=assets),
    )


# --------------------------------------------------------------------------------------
# V1: self-inclusion diagnostics
# --------------------------------------------------------------------------------------
def test_basket_variance_shares_sum_to_100_and_flag_dominant_name(self_inclusion_panel):
    returns, _ = self_inclusion_panel
    shares = basket_variance_shares(returns, LONG, SHORT)
    assert shares["var_share_pct"].sum() == pytest.approx(100.0, abs=1e-8)
    assert shares["var_share_pct"].idxmax() == "ZZZ"


def test_leave_one_out_factor_does_not_depend_on_excluded_name(self_inclusion_panel):
    returns, baseline = self_inclusion_panel
    loo = leave_one_out_factors(returns, baseline, LONG, SHORT, window=120, refit_every=10)
    assert set(loo) == set(LONG + SHORT)

    shocked = returns.assign(ZZZ=returns["ZZZ"] * 3.0)
    loo_shocked = leave_one_out_factors(shocked, baseline, LONG, SHORT, window=120, refit_every=10)
    pd.testing.assert_series_equal(loo["ZZZ"], loo_shocked["ZZZ"])
    assert not np.allclose(loo["L1"], loo_shocked["L1"])


def test_leave_one_out_requires_two_names_per_leg(self_inclusion_panel):
    returns, baseline = self_inclusion_panel
    with pytest.raises(ValueError):
        leave_one_out_factors(returns, baseline, ("L1",), SHORT, window=120)


def test_self_inclusion_creates_mechanical_exposure(self_inclusion_panel):
    returns, baseline = self_inclusion_panel
    raw = build_raw_glp1_basket(returns, LONG, SHORT)
    factor = orthogonalize_factor(raw, baseline, window=120, refit_every=10).factor
    loo = leave_one_out_factors(returns, baseline, LONG, SHORT, window=120, refit_every=10)

    table = mechanical_exposure_table(returns, baseline, factor, {t: loo[t] for t in ("ZZZ", "L1")}, window=252)
    assert table.loc["ZZZ", "g_standard"] > 0.5, "ZZZ has no true loading but co-moves with itself"
    assert abs(table.loc["ZZZ", "g_loo"]) < 0.3, "leave-one-out removes the mechanical part"
    assert table.loc["L1", "g_loo"] > 0.25, "a genuine loading survives leave-one-out"
    assert {"theme_vol_standard", "theme_vol_loo", "corr_factor_loo"} <= set(table.columns)


# --------------------------------------------------------------------------------------
# Construction hooks
# --------------------------------------------------------------------------------------
def test_snapshot_subset_restricts_assets(rng):
    snap = _snapshot(rng, ("Mkt-RF", "XLV"))
    sub = snap.subset(["S1", "S3"])
    assert sub.asset_names == ("S1", "S3")
    assert list(sub.specific_var.index) == ["S1", "S3"]
    pd.testing.assert_frame_equal(sub.factor_cov, snap.factor_cov)
    with pytest.raises(KeyError):
        snap.subset(["S1", "NOT_AN_ASSET"])


def test_dual_neutral_trojan_horse_satisfies_both_exposure_sets(rng):
    factors = ("Mkt-RF", "SMB", "XLV", "XLP", GLP1_FACTOR)
    aug = _snapshot(rng, factors)
    base_x = aug.exposures[list(factors[:-1])].to_numpy() + rng.normal(0, 0.3, (40, 4))
    base = _snapshot(rng, factors[:-1], exposures=base_x)

    portfolio = construct_trojan_horse(aug, extra_neutral_exposures=dual_neutral_exposures(base))
    w = portfolio.weights
    for name in TROJAN_NEUTRAL_FACTORS:
        assert abs(aug.exposures[name] @ w) < TOL
        assert abs(base.exposures[name] @ w) < TOL
    assert abs(w.sum()) < TOL


def test_extra_neutral_exposures_must_cover_every_asset(rng):
    factors = ("Mkt-RF", "XLV", "XLP", GLP1_FACTOR)
    aug = _snapshot(rng, factors)
    base = _snapshot(rng, factors[:-1])
    with pytest.raises(ValueError):
        construct_trojan_horse(aug, extra_neutral_exposures=dual_neutral_exposures(base).iloc[:-1])


def test_min_variance_portfolio_is_long_only_and_beats_equal_weight(rng):
    snap = _snapshot(rng, ("Mkt-RF", "XLV"), n_assets=30)
    w = min_variance_portfolio(snap, max_weight=0.10)
    cov = snap.asset_cov().to_numpy()
    equal = np.full(30, 1 / 30)
    assert w.sum() == pytest.approx(1.0, abs=TOL)
    assert (w >= -TOL).all() and (w <= 0.10 + TOL).all()
    assert w.to_numpy() @ cov @ w.to_numpy() < equal @ cov @ equal


def test_alpha_portfolio_is_dollar_and_factor_neutral(rng):
    snap = _snapshot(rng, ("Mkt-RF", "SMB", "XLV"), n_assets=40)
    alpha = pd.Series(rng.normal(size=40), index=snap.asset_names)
    w = alpha_portfolio(snap, alpha)
    assert abs(w.sum()) < TOL
    np.testing.assert_allclose(snap.exposures.T.to_numpy() @ w.to_numpy(), 0.0, atol=TOL)
    assert alpha @ w > 0


def test_momentum_signal_uses_only_past_data(synthetic_market):
    returns = synthetic_market.asset_returns
    asof = returns.index[300]
    signal = momentum_signal(returns, asof, lookback=252, skip=21)
    shocked = returns.mul(np.where(returns.index > asof, 5.0, 1.0), axis=0)
    pd.testing.assert_series_equal(signal, momentum_signal(shocked, asof, lookback=252, skip=21))
    assert signal.mean() == pytest.approx(0.0, abs=1e-10)
    with pytest.raises(ValueError):
        momentum_signal(returns, returns.index[100], lookback=252)


def test_walk_forward_hooks_respect_universe_and_record_exposure(synthetic_market):
    models = build_theme_models(synthetic_market, GLP1_THEME, CFG)
    universe = [t for t in synthetic_market.asset_returns.columns if t not in GLP1_THEME.members]
    seen: list[set[str]] = []
    default = trojan_constructor(CFG)

    def recording_constructor(aug, base):
        seen.append(set(aug.asset_names) | set(base.asset_names))
        return default(aug, base)

    bt = walk_forward_backtest(
        synthetic_market.asset_returns, models.baseline, models.augmented,
        constructor=recording_constructor, universe=universe,
    )
    assert seen and all(names <= set(universe) for names in seen)
    assert "theme_exposure" in bt.columns
    assert (bt.index > bt["formed_on"]).all()


# --------------------------------------------------------------------------------------
# V7: forecast-comparison inference
# --------------------------------------------------------------------------------------
def test_diebold_mariano_identical_and_dominated(rng):
    loss = pd.Series(rng.normal(1.0, 0.5, 1000))
    same = diebold_mariano(loss, loss)
    assert same.stat == 0.0 and same.pvalue == 1.0

    worse = loss + 0.1 + rng.normal(0, 0.05, 1000)
    result = diebold_mariano(loss, worse)
    assert result.stat < -5 and result.pvalue < 1e-3 and result.mean_diff < 0


def test_qlike_prefers_correct_forecast(rng):
    vol = pd.Series(rng.uniform(0.005, 0.02, 20_000))
    realized = pd.Series(rng.normal(size=20_000)) * vol
    correct = qlike_loss(realized, vol).mean()
    assert correct < qlike_loss(realized, vol / 2).mean()
    assert correct < qlike_loss(realized, vol * 2).mean()


def test_block_bootstrap_bias_difference(rng):
    vol = pd.Series(rng.uniform(0.005, 0.02, 3000))
    realized = pd.Series(rng.normal(size=3000)) * vol
    ci = block_bootstrap_bias_diff(realized, vol / 1.25, vol, block=21, n_boot=400, seed=1)
    assert ci.estimate == pytest.approx(0.25, abs=0.05)
    assert 0.15 < ci.low < ci.estimate < ci.high < 0.35


# --------------------------------------------------------------------------------------
# V5: placebo themes
# --------------------------------------------------------------------------------------
def _placebo_sector_map() -> pd.Series:
    pharma = {f"P{i}": "Pharma" for i in range(8)}
    staples = {f"C{i}": "Staples" for i in range(9)}
    return pd.Series({**pharma, **staples})


def test_matched_placebos_preserve_sector_composition():
    sectors = _placebo_sector_map()
    real = ThemeSpec("real", ("P0", "P1"), ("C0", "C1", "C2"))
    placebos = matched_placebo_themes(real, sectors, n=10, seed=0)

    assert len(placebos) == 10
    assert len({(p.long_leg, p.short_leg) for p in placebos}) == 10, "placebos are unique"
    for p in placebos:
        assert not set(p.members) & set(real.members)
        assert not set(p.long_leg) & set(p.short_leg)
        assert sectors[list(p.long_leg)].value_counts().to_dict() == {"Pharma": 2}
        assert sectors[list(p.short_leg)].value_counts().to_dict() == {"Staples": 3}

    with pytest.raises(ValueError):
        matched_placebo_themes(ThemeSpec("too-big", tuple(f"P{i}" for i in range(5)), ("C0",)), sectors, n=1, seed=0)


def test_random_placebos_exclude_real_names():
    sectors = _placebo_sector_map()
    real = ThemeSpec("real", ("P0", "P1"), ("C0", "C1", "C2"))
    for p in random_placebo_themes(real, list(sectors.index), n=5, seed=0):
        assert len(p.long_leg) == 2 and len(p.short_leg) == 3
        assert not set(p.members) & set(real.members)


def test_placebo_distribution_smoke(synthetic_market):
    result = placebo_distribution(synthetic_market, GLP1_THEME, CFG, n_matched=3, n_random=2, seed=0)
    assert set(result.table["kind"]) == {"real", "matched", "random"}
    assert np.isfinite(result.table["gap"]).all()
    assert 1 <= result.rank <= 4
    assert 0.0 < result.p_value <= 1.0


# --------------------------------------------------------------------------------------
# V4 / V6: prevalence and residual structure
# --------------------------------------------------------------------------------------
def test_random_portfolio_dose_response(synthetic_market):
    models = build_theme_models(synthetic_market, GLP1_THEME, CFG)
    df = random_portfolio_dose_response(
        synthetic_market.asset_returns, models.baseline, models.augmented, n_portfolios=60, n_names=8, seed=0
    )
    assert len(df) == 60
    assert {"avg_abs_exposure", "bias_baseline", "bias_augmented"} <= set(df.columns)
    summary = dose_response_summary(df)
    assert len(summary.by_tercile) == 3
    gap = summary.by_tercile["bias_baseline"] - summary.by_tercile["bias_augmented"]
    assert gap.iloc[-1] > gap.iloc[0], "a true theme should produce a dose-response"


def test_residual_structure_detects_theme_in_non_basket_names(synthetic_market):
    models = build_theme_models(synthetic_market, GLP1_THEME, CFG)
    structure = residual_structure(
        synthetic_market.asset_excess_returns, synthetic_market.baseline_factors, models.factor.factor,
        end=models.augmented.latest().date, window=252, exclude=GLP1_THEME.members,
        sector_map=synthetic_market.sector_map, n_components=4,
    )
    offdiag = structure.offdiag
    assert offdiag.loc["augmented", "mean_abs_corr"] < offdiag.loc["baseline", "mean_abs_corr"]
    assert len(structure.components) == 4
    assert "corr_with_theme" in structure.components.columns


def test_run_validation_smoke(synthetic_market):
    report = run_validation(synthetic_market, cfg=CFG, n_matched=2, n_random=1, n_portfolios=20, seed=0)
    assert not report.variance_shares.empty
    assert not report.mechanical_exposures.empty
    assert "TH original" in report.constructions.index
    assert report.placebos.rank >= 1
    text = format_validation_report(report)
    for heading in ("Self-inclusion", "Construction", "Placebo", "Residual", "Pre-registered"):
        assert heading in text

    criteria = criteria_scorecard(report)
    assert list(criteria.index) == [
        "1. placebo rank (p <= 0.05)", "2. DM: dual-neutral TH + a Baseline-only book",
        "3. dose-response (rho > 0, p < 0.05)", "4. non-basket residual corr falls", "ALL PASS",
    ]
    assert criteria["passed"].dtype == bool
    assert criteria.loc["ALL PASS", "passed"] == criteria["passed"].iloc[:4].all()
