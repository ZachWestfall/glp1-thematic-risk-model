"""Validation suite: does the thematic factor carry risk information that is not circular?

V1  self-inclusion   how much of each constituent's exposure is the stock correlating with itself
V2  construction     Trojan Horse variants (dual-neutral, excluding the basket names)
V3  Baseline-only    portfolios built without the Augmented model (min-variance, momentum)
V4  prevalence       random portfolios: does forecast improvement grow with theme exposure?
V5  placebos         see ``src.placebo``
V6  residuals        does the theme explain residual co-movement among NON-basket names?
V7  inference        QLIKE + Diebold-Mariano, see ``src.backtest``
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.backtest import ANNUALIZE_VOL, Constructor, evaluate_backtest, walk_forward_backtest
from src.config import (
    DOSE_RESPONSE_NAMES,
    DOSE_RESPONSE_PORTFOLIOS,
    GLP1_FACTOR,
    INVERSE_VOL_WINDOW,
    MOMENTUM_LOOKBACK,
    MOMENTUM_SKIP,
    PLACEBO_MATCHED_DEFAULT,
    PLACEBO_RANDOM_DEFAULT,
    PREREGISTERED_ALPHA,
    ROLLING_WINDOW,
    TROJAN_GROSS_LEVERAGE,
    VALIDATION_REFIT_EVERY,
    ThemeConfig,
)
from src.data_loader import MarketData
from src.experiment import GLP1_THEME, ThemeModels, ThemeSpec, build_theme_models, trojan_constructor
from src.factor_builder import basket_components, leave_one_out_factors
from src.placebo import (  # re-exported: part of the validation API
    PlaceboResult,
    matched_placebo_themes,
    placebo_distribution,
    random_placebo_themes,
    run_theme_experiment,
)
from src.portfolio_construction import PortfolioConstructionError, alpha_portfolio, min_variance_portfolio
from src.risk_model import RiskModelResult
from src.robust import fit_huber

__all__ = [
    "DoseResponse", "PlaceboResult", "ResidualStructure", "ValidationReport", "basket_variance_shares",
    "construction_scorecard", "criteria_scorecard", "default_constructors", "dose_response_summary",
    "format_validation_report",
    "leave_one_out_factors", "matched_placebo_themes", "mechanical_exposure_table", "momentum_signal",
    "placebo_distribution", "random_placebo_themes", "random_portfolio_dose_response", "residual_structure",
    "run_theme_experiment", "run_validation",
]

logger = logging.getLogger(__name__)

PCT = 100.0
_THEME_COL = "__theme__"
_TOP_LOADINGS = 5


@dataclass(frozen=True)
class DoseResponse:
    by_tercile: pd.DataFrame  # median exposure and biases per exposure tercile
    spearman_rho: float  # corr(exposure, bias_baseline - bias_augmented); > 0 = dose-response
    spearman_pvalue: float


@dataclass(frozen=True)
class ResidualStructure:
    offdiag: pd.DataFrame  # rows baseline/augmented: mean and mean |corr| among non-basket residuals
    components: pd.DataFrame  # PCA of Baseline residual correlation
    sector_channel: pd.Series  # corr(theme, sector-average Baseline residual of non-basket names)


@dataclass(frozen=True)
class ValidationReport:
    theme: ThemeSpec
    cfg: ThemeConfig
    variance_shares: pd.DataFrame
    mechanical_exposures: pd.DataFrame
    constructions: pd.DataFrame
    dose_response: DoseResponse
    placebos: PlaceboResult
    residuals: ResidualStructure


# --------------------------------------------------------------------------------------
# V1: self-inclusion
# --------------------------------------------------------------------------------------
def basket_variance_shares(
    asset_returns: pd.DataFrame,
    long_leg: Sequence[str],
    short_leg: Sequence[str],
    weighting: str = "equal",
    vol_window: int = INVERSE_VOL_WINDOW,
) -> pd.DataFrame:
    """Each constituent's share of the raw basket's variance, Cov(c_j r_j, G) / Var(G) (sums to 100)."""
    components = basket_components(asset_returns, long_leg, short_leg, weighting, vol_window).dropna()
    basket = components.sum(axis=1)
    share = components.apply(lambda s: s.cov(basket)) / basket.var() * PCT
    return pd.DataFrame({
        "avg_weight": (components / asset_returns.reindex(components.index)[components.columns]).mean(),
        "ann_vol": asset_returns.reindex(components.index)[components.columns].std() * ANNUALIZE_VOL,
        "var_share_pct": share,
    })


def _theme_beta(y: pd.Series, baseline: pd.DataFrame, factor: pd.Series, end, window: int) -> tuple[float, float]:
    frame = pd.concat([baseline, factor.rename(_THEME_COL)], axis=1, join="inner").dropna()
    frame = (frame.loc[:end] if end is not None else frame).iloc[-window:]
    target = y.reindex(frame.index)
    mask = target.notna().to_numpy()
    if mask.sum() < frame.shape[1] + 2:
        raise ValueError(f"Too few observations to estimate the theme beta of {y.name}")
    fit = fit_huber(frame.to_numpy()[mask], target.to_numpy()[mask])
    return float(fit.coef[-1]), float(frame[_THEME_COL].std() * ANNUALIZE_VOL)


def mechanical_exposure_table(
    asset_excess_returns: pd.DataFrame,
    baseline: pd.DataFrame,
    factor: pd.Series,
    loo_factors: Mapping[str, pd.Series],
    window: int = ROLLING_WINDOW,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Standard vs leave-one-out theme beta, also in vol units (beta x factor vol, annualized)."""
    rows = {}
    for ticker, loo in loo_factors.items():
        y = asset_excess_returns[ticker]
        g_std, vol_std = _theme_beta(y, baseline, factor, end, window)
        g_loo, vol_loo = _theme_beta(y, baseline, loo, end, window)
        rows[ticker] = {
            "g_standard": g_std, "g_loo": g_loo,
            "theme_vol_standard": g_std * vol_std, "theme_vol_loo": g_loo * vol_loo,
            "corr_factor_loo": float(factor.corr(loo)),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


# --------------------------------------------------------------------------------------
# V2 / V3: construction variants and Baseline-only portfolios
# --------------------------------------------------------------------------------------
def momentum_signal(
    asset_returns: pd.DataFrame, asof: pd.Timestamp, lookback: int = MOMENTUM_LOOKBACK, skip: int = MOMENTUM_SKIP
) -> pd.Series:
    """Cross-sectional z-score of the (lookback, skip) momentum return, using data <= asof only."""
    history = asset_returns.loc[asset_returns.index <= pd.Timestamp(asof)]
    if len(history) < lookback:
        raise ValueError(f"Need {lookback} days of history before {asof}, have {len(history)}")
    window = history.iloc[-lookback: len(history) - skip] if skip > 0 else history.iloc[-lookback:]
    cumulative = (1.0 + window.fillna(0.0)).prod() - 1.0
    spread = cumulative.std(ddof=0)
    z = (cumulative - cumulative.mean()) / spread if spread > 0 else cumulative * 0.0
    return z.rename("momentum")


def default_constructors(
    asset_returns: pd.DataFrame, theme: ThemeSpec, asset_names: Sequence[str]
) -> dict[str, tuple[Constructor, list[str] | None]]:
    """Portfolio constructors scored by ``construction_scorecard`` (label -> (builder, universe))."""
    plain, dual = trojan_constructor(ThemeConfig()), trojan_constructor(ThemeConfig(dual_neutral=True))
    outside = [t for t in asset_names if t not in set(theme.members)]

    def baseline_min_variance(augmented, baseline):
        return min_variance_portfolio(baseline)

    def baseline_momentum(augmented, baseline):
        try:
            signal = momentum_signal(asset_returns, baseline.date)
        except ValueError as exc:
            raise PortfolioConstructionError(str(exc)) from exc
        return alpha_portfolio(baseline, signal)

    return {
        "TH original": (plain, None),
        "TH dual-neutral": (dual, None),
        "TH excl. basket": (plain, outside),
        "TH dual-neutral excl. basket": (dual, outside),
        "Baseline min-variance (long-only)": (baseline_min_variance, None),
        "Baseline momentum (factor-neutral)": (baseline_momentum, None),
    }


def construction_scorecard(
    asset_returns: pd.DataFrame, models: ThemeModels, constructors: Mapping[str, tuple[Constructor, list[str] | None]]
) -> pd.DataFrame:
    rows: dict[str, dict] = {}
    for label, (constructor, universe) in constructors.items():
        try:
            backtest = walk_forward_backtest(
                asset_returns, models.baseline, models.augmented, constructor=constructor, universe=universe
            )
            rows[label] = evaluate_backtest(backtest)
        except ValueError as exc:
            logger.warning("%s: not evaluable (%s)", label, exc)
            rows[label] = {}
    return pd.DataFrame.from_dict(rows, orient="index")


# --------------------------------------------------------------------------------------
# V4: random-portfolio dose-response
# --------------------------------------------------------------------------------------
def _random_weights(
    rng: np.random.Generator, n_portfolios: int, n_assets: int, n_names: int, gross: float
) -> np.ndarray:
    weights = np.zeros((n_portfolios, n_assets))
    for j in range(n_portfolios):
        idx = rng.choice(n_assets, n_names, replace=False)
        z = rng.normal(size=n_names)
        z = z - z.mean()
        weights[j, idx] = z / np.abs(z).sum() * gross
    return weights


def random_portfolio_dose_response(
    asset_returns: pd.DataFrame,
    baseline: RiskModelResult,
    augmented: RiskModelResult,
    n_portfolios: int = DOSE_RESPONSE_PORTFOLIOS,
    n_names: int = DOSE_RESPONSE_NAMES,
    gross: float = TROJAN_GROSS_LEVERAGE,
    seed: int = 0,
    target_factor: str = GLP1_FACTOR,
) -> pd.DataFrame:
    """Random dollar-neutral strategies, redrawn every period; bias per strategy and model."""
    rng = np.random.default_rng(seed)
    realized, pred_base, pred_aug, exposure = [], [], [], []
    for current, following in zip(augmented.snapshots[:-1], augmented.snapshots[1:], strict=True):
        names = list(current.asset_names)
        if n_names > len(names):
            raise ValueError(f"n_names={n_names} exceeds the {len(names)} available assets")
        W = _random_weights(rng, n_portfolios, len(names), n_names, gross)
        in_period = (asset_returns.index > current.date) & (asset_returns.index <= following.date)
        hold = asset_returns.loc[in_period, names].fillna(0.0).to_numpy()
        if len(hold) == 0:
            continue
        cov_b = baseline.asof(current.date).asset_cov().loc[names, names].to_numpy()
        cov_a = current.asset_cov().to_numpy()
        days = len(hold)
        realized.append(hold @ W.T)
        pred_base.append(np.tile(np.sqrt(np.einsum("ij,jk,ik->i", W, cov_b, W)), (days, 1)))
        pred_aug.append(np.tile(np.sqrt(np.einsum("ij,jk,ik->i", W, cov_a, W)), (days, 1)))
        exposure.append(np.tile(np.abs(W @ current.exposures[target_factor].to_numpy()), (days, 1)))
    if not realized:
        raise ValueError("No holding periods available for the dose-response test")
    r, vb, va, b = (np.vstack(x) for x in (realized, pred_base, pred_aug, exposure))
    return pd.DataFrame({
        "avg_abs_exposure": b.mean(axis=0),
        "bias_baseline": (r / vb).std(axis=0, ddof=1),
        "bias_augmented": (r / va).std(axis=0, ddof=1),
    })


def dose_response_summary(results: pd.DataFrame) -> DoseResponse:
    terciles = pd.qcut(results["avg_abs_exposure"], 3, labels=["low", "mid", "high"])
    by_tercile = results.groupby(terciles, observed=True).median()
    rho, pvalue = spearmanr(results["avg_abs_exposure"], results["bias_baseline"] - results["bias_augmented"])
    return DoseResponse(by_tercile=by_tercile, spearman_rho=float(rho), spearman_pvalue=float(pvalue))


# --------------------------------------------------------------------------------------
# V6: residual structure
# --------------------------------------------------------------------------------------
def _window_residuals(asset_excess_returns: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    residuals = {}
    for ticker in asset_excess_returns.columns:
        y = asset_excess_returns[ticker].reindex(factors.index)
        mask = y.notna().to_numpy()
        if mask.sum() < factors.shape[1] + 2:
            continue
        fit = fit_huber(factors.to_numpy()[mask], y.to_numpy()[mask])
        residuals[ticker] = pd.Series(fit.residuals, index=factors.index[mask])
    return pd.DataFrame(residuals)


def _offdiag_stats(corr: pd.DataFrame) -> dict[str, float]:
    values = corr.to_numpy()[~np.eye(len(corr), dtype=bool)]
    return {"mean_corr": float(np.nanmean(values)), "mean_abs_corr": float(np.nanmean(np.abs(values)))}


def _residual_components(residuals: pd.DataFrame, theme: pd.Series, sector_map: pd.Series, k: int) -> pd.DataFrame:
    corr = residuals.corr().fillna(0.0)
    values, vectors = np.linalg.eigh(corr.to_numpy())
    order = np.argsort(values)[::-1][:k]
    standardized = ((residuals - residuals.mean()) / residuals.std()).fillna(0.0)
    rows = []
    for rank, i in enumerate(order, start=1):
        loading = pd.Series(vectors[:, i], index=corr.index)
        loading = loading * np.sign(loading[loading.abs().idxmax()])
        top = loading.abs().nlargest(_TOP_LOADINGS).index
        top_sectors = sector_map.reindex(top).dropna()
        rows.append({
            "component": f"PC{rank}",
            "var_share_pct": float(values[i] / values.sum() * PCT),
            "corr_with_theme": float((standardized @ loading).corr(theme.reindex(standardized.index))),
            "dominant_sector": str(top_sectors.mode().iloc[0]) if not top_sectors.empty else "",
            "top_loadings": ", ".join(f"{t}({loading[t]:+.2f})" for t in top),
        })
    return pd.DataFrame(rows).set_index("component")


def residual_structure(
    asset_excess_returns: pd.DataFrame,
    baseline: pd.DataFrame,
    factor: pd.Series,
    end: pd.Timestamp,
    window: int,
    exclude: Sequence[str],
    sector_map: pd.Series,
    n_components: int = 4,
) -> ResidualStructure:
    """What the Baseline model leaves in residuals, and whether the theme explains it."""
    frame = pd.concat([baseline, factor.rename(_THEME_COL)], axis=1, join="inner").dropna().loc[:end].iloc[-window:]
    resid_base = _window_residuals(asset_excess_returns, frame[list(baseline.columns)])
    resid_aug = _window_residuals(asset_excess_returns, frame)
    outside = [t for t in resid_base.columns if t not in set(exclude) and t in resid_aug.columns]

    offdiag = pd.DataFrame({
        "baseline": _offdiag_stats(resid_base[outside].corr()),
        "augmented": _offdiag_stats(resid_aug[outside].corr()),
    }).T
    theme = frame[_THEME_COL]
    sectors = sector_map.reindex(outside)
    channel = pd.Series({
        sector: float(resid_base[list(names.index)].mean(axis=1).corr(theme))
        for sector, names in sectors.groupby(sectors)
    }, name="corr_with_theme")
    return ResidualStructure(
        offdiag=offdiag,
        components=_residual_components(resid_base, theme, sector_map, n_components),
        sector_channel=channel.sort_values(),
    )


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def run_validation(
    data: MarketData,
    theme: ThemeSpec = GLP1_THEME,
    cfg: ThemeConfig | None = None,
    n_matched: int = PLACEBO_MATCHED_DEFAULT,
    n_random: int = PLACEBO_RANDOM_DEFAULT,
    n_portfolios: int = DOSE_RESPONSE_PORTFOLIOS,
    seed: int = 0,
    n_jobs: int = 1,
) -> ValidationReport:
    cfg = cfg or ThemeConfig(refit_every=VALIDATION_REFIT_EVERY)
    models = build_theme_models(data, theme, cfg, n_jobs=n_jobs)
    end = models.augmented.latest().date
    loo = leave_one_out_factors(
        data.asset_returns, models.baseline_factors, theme.long_leg, theme.short_leg,
        cfg.window, cfg.refit_every, weighting=cfg.weighting,
    )
    n_names = min(DOSE_RESPONSE_NAMES, len(models.augmented.latest().asset_names))
    return ValidationReport(
        theme=theme,
        cfg=cfg,
        variance_shares=basket_variance_shares(data.asset_returns, theme.long_leg, theme.short_leg, cfg.weighting),
        mechanical_exposures=mechanical_exposure_table(
            data.asset_excess_returns, models.baseline_factors, models.factor.factor, loo, cfg.window, end
        ),
        constructions=construction_scorecard(
            data.asset_returns, models,
            default_constructors(data.asset_returns, theme, models.augmented.latest().asset_names),
        ),
        dose_response=dose_response_summary(random_portfolio_dose_response(
            data.asset_returns, models.baseline, models.augmented, n_portfolios, n_names, seed=seed
        )),
        placebos=placebo_distribution(
            data, theme, cfg, n_matched, n_random, seed=seed, n_jobs=n_jobs, real_models=models
        ),
        residuals=residual_structure(
            data.asset_excess_returns, models.baseline_factors, models.factor.factor, end, cfg.window,
            theme.members, data.sector_map,
        ),
    )


BASELINE_ONLY_BOOKS = ("Baseline min-variance (long-only)", "Baseline momentum (factor-neutral)")


def _dm_favours_augmented(constructions: pd.DataFrame, label: str, alpha: float) -> bool:
    if label not in constructions.index:
        return False
    row = constructions.loc[label]
    return bool(row.get("dm_stat", np.nan) > 0 and row.get("dm_pvalue", np.nan) < alpha)


def criteria_scorecard(report: ValidationReport, alpha: float = PREREGISTERED_ALPHA) -> pd.DataFrame:
    """The four pre-registered pass criteria (fixed before the patched results were seen)."""
    placebos, dose, offdiag = report.placebos, report.dose_response, report.residuals.offdiag
    table = report.constructions
    dual_ok = _dm_favours_augmented(table, "TH dual-neutral", alpha)
    books_ok = any(_dm_favours_augmented(table, book, alpha) for book in BASELINE_ONLY_BOOKS)
    dm_text = ", ".join(
        f"{label}: DM {table.loc[label, 'dm_stat']:+.2f} (p={table.loc[label, 'dm_pvalue']:.3f})"
        for label in ("TH dual-neutral", *BASELINE_ONLY_BOOKS) if label in table.index
    )
    base_corr, aug_corr = offdiag.loc["baseline", "mean_abs_corr"], offdiag.loc["augmented", "mean_abs_corr"]
    rows = {
        "1. placebo rank (p <= 0.05)": (
            placebos.p_value <= alpha,
            f"gap {placebos.real_gap:+.3f} ranks {placebos.rank} of {placebos.n_reference + 1} "
            f"(p={placebos.p_value:.3f})",
        ),
        "2. DM: dual-neutral TH + a Baseline-only book": (dual_ok and books_ok, dm_text),
        "3. dose-response (rho > 0, p < 0.05)": (
            dose.spearman_rho > 0 and dose.spearman_pvalue < alpha,
            f"Spearman rho {dose.spearman_rho:+.3f} (p={dose.spearman_pvalue:.3f})",
        ),
        "4. non-basket residual corr falls": (
            aug_corr < base_corr, f"mean |corr| {base_corr:.4f} -> {aug_corr:.4f}",
        ),
    }
    passed = [bool(ok) for ok, _ in rows.values()]
    frame = pd.DataFrame({"passed": passed, "evidence": [text for _, text in rows.values()]}, index=list(rows))
    verdict = pd.DataFrame({"passed": [all(passed)], "evidence": [f"{sum(passed)} of {len(passed)} criteria met"]},
                           index=["ALL PASS"])
    return pd.concat([frame, verdict]).astype({"passed": bool})


def format_validation_report(report: ValidationReport) -> str:
    fmt = {"float_format": lambda x: f"{x:,.3f}"}
    placebos = report.placebos
    dose = report.dose_response
    matched = placebos.table.loc[placebos.table["kind"] == "matched", "gap"]
    sections = [
        f"Theme: {report.theme.name} | config: {report.cfg}",
        "V1 Self-inclusion: variance share of the raw basket\n" + report.variance_shares.to_string(**fmt),
        "V1 Self-inclusion: standard vs leave-one-out theme beta (latest window)\n"
        + report.mechanical_exposures.to_string(**fmt),
        "V2/V3 Construction scorecard (gap = bias_baseline - bias_augmented; dm_stat > 0 favours Augmented)\n"
        + report.constructions.to_string(**fmt),
        "V4 Dose-response (random portfolios, median by exposure tercile)\n" + dose.by_tercile.to_string(**fmt)
        + f"\nSpearman(exposure, gap) = {dose.spearman_rho:+.3f} (p = {dose.spearman_pvalue:.3f})",
        f"V5 Placebo: real gap {placebos.real_gap:+.3f} ranks {placebos.rank} of {placebos.n_reference + 1} "
        f"(p = {placebos.p_value:.3f}); matched placebo gaps median {matched.median():+.3f}, "
        f"max {matched.max():+.3f}\n"
        + placebos.table[["kind", "theme", "gap", "bias_baseline", "bias_augmented", "dm_stat"]].to_string(**fmt),
        "V6 Residual structure among non-basket names\n" + report.residuals.offdiag.to_string(**fmt)
        + "\n" + report.residuals.components.to_string(**fmt)
        + "\nSector channel (corr of theme with sector-average Baseline residual)\n"
        + report.residuals.sector_channel.to_string(**fmt),
        "Pre-registered criteria\n" + criteria_scorecard(report).to_string(),
    ]
    return "\n\n".join(sections)
