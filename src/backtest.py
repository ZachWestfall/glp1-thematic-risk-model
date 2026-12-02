"""Walk-forward forecast evaluation and paired model-comparison inference.

The walk-forward loop is strictly out-of-sample: a portfolio is formed at snapshot date t
from models estimated on data through t, held over (t, t_next], and each model's ex-ante
daily volatility is scored against realized daily P&L.

Model comparison uses QLIKE, the variance-forecast loss that is robust to the noise in a
squared-return proxy (Patton, 2011), with a Diebold-Mariano test (Newey-West HAC errors)
because both models are scored on the *same* returns, so their errors are correlated.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import AUGMENTED_MODEL, BASELINE_MODEL, GLP1_FACTOR, TRADING_DAYS_PER_YEAR
from src.portfolio_construction import PortfolioConstructionError, construct_trojan_horse
from src.risk_attribution import bias_statistic, decompose_snapshot, max_drawdown, var_breach_rate
from src.risk_model import RiskModelResult, RiskModelSnapshot

logger = logging.getLogger(__name__)

ANNUALIZE_VOL = np.sqrt(TRADING_DAYS_PER_YEAR)
BOOTSTRAP_BLOCK = 21
BOOTSTRAP_SAMPLES = 2000

Constructor = Callable[[RiskModelSnapshot, RiskModelSnapshot], pd.Series]


@dataclass(frozen=True)
class DieboldMarianoResult:
    stat: float  # negative => first model has lower loss
    pvalue: float  # two-sided
    mean_diff: float


@dataclass(frozen=True)
class BootstrapCI:
    estimate: float
    low: float
    high: float


def _default_trojan(augmented: RiskModelSnapshot, baseline: RiskModelSnapshot) -> pd.Series:
    return construct_trojan_horse(augmented).weights


def _pred_column(model: str) -> str:
    return f"{model}_pred_vol"


# --------------------------------------------------------------------------------------
# Walk-forward
# --------------------------------------------------------------------------------------
def walk_forward_backtest(
    asset_returns: pd.DataFrame,
    baseline: RiskModelResult,
    augmented: RiskModelResult,
    constructor: Constructor | None = None,
    universe: Sequence[str] | None = None,
    target_factor: str = GLP1_FACTOR,
) -> pd.DataFrame:
    """Daily realized return vs. each model's ex-ante vol for a rebalanced portfolio.

    ``constructor(augmented_snapshot, baseline_snapshot) -> weights`` builds the portfolio
    (default: the Augmented-model Trojan Horse). ``universe`` restricts both snapshots
    before construction and forecasting. Periods whose construction fails are skipped.
    """
    build = constructor or _default_trojan
    frames = []
    for current, following in zip(augmented.snapshots[:-1], augmented.snapshots[1:], strict=True):
        aug_snap, base_snap = current, baseline.asof(current.date)
        if universe is not None:
            aug_snap, base_snap = aug_snap.subset(universe), base_snap.subset(universe)
        try:
            w = build(aug_snap, base_snap)
        except PortfolioConstructionError as exc:
            logger.warning("Skipping holding period after %s: %s", current.date.date(), exc)
            continue

        in_period = (asset_returns.index > current.date) & (asset_returns.index <= following.date)
        holding = asset_returns.loc[in_period, list(w.index)]
        if holding.empty:
            continue
        # decompose_snapshot raises if a weighted asset is missing from a snapshot.
        forecasts = {
            _pred_column(label): decompose_snapshot(w, snap, annualize=False)[0].total_vol
            for label, snap in ((BASELINE_MODEL, base_snap), (AUGMENTED_MODEL, aug_snap))
        }
        exposure = (
            float(aug_snap.exposures.loc[w.index, target_factor] @ w)
            if target_factor in aug_snap.factor_names else np.nan
        )
        realized = holding.fillna(0.0).to_numpy() @ w.to_numpy()
        frames.append(pd.DataFrame(
            {"realized_return": realized, **forecasts, "theme_exposure": exposure, "formed_on": current.date},
            index=holding.index,
        ))
    if not frames:
        raise ValueError("Backtest produced no holding periods; need at least two snapshots")
    return pd.concat(frames)


def backtest_trojan_horse(
    asset_returns: pd.DataFrame, baseline: RiskModelResult, augmented: RiskModelResult, **trojan_kwargs
) -> pd.DataFrame:
    """Walk-forward test of the Augmented-model Trojan Horse (kept for backward compatibility)."""
    def constructor(aug: RiskModelSnapshot, base: RiskModelSnapshot) -> pd.Series:
        return construct_trojan_horse(aug, **trojan_kwargs).weights

    return walk_forward_backtest(asset_returns, baseline, augmented, constructor=constructor)


def summarize_backtest(backtest: pd.DataFrame) -> pd.DataFrame:
    """Bias statistic, annualized forecast vs. realized vol, 99% VaR breach rate, drawdown."""
    realized = backtest["realized_return"]
    realized_vol = float(realized.std(ddof=1) * ANNUALIZE_VOL)
    rows = {}
    for label in (BASELINE_MODEL, AUGMENTED_MODEL):
        predicted = backtest[_pred_column(label)]
        rows[label] = {
            "bias_statistic": bias_statistic(realized, predicted),
            "avg_forecast_vol_ann": float(predicted.mean() * ANNUALIZE_VOL),
            "realized_vol_ann": realized_vol,
            "var99_breach_rate": var_breach_rate(realized, predicted),
            "realized_max_drawdown": max_drawdown(realized),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


# --------------------------------------------------------------------------------------
# Paired inference
# --------------------------------------------------------------------------------------
def qlike_loss(realized_returns: pd.Series, predicted_vol: pd.Series) -> pd.Series:
    """QLIKE in the form ln(h) + r^2/h with h = sigma_hat^2 (finite even when r = 0)."""
    h = predicted_vol.astype(float) ** 2
    if (h <= 0).any():
        raise ValueError("Predicted volatility must be strictly positive")
    return np.log(h) + realized_returns.astype(float) ** 2 / h


def _newey_west_variance(d: np.ndarray, lags: int) -> float:
    centered = d - d.mean()
    n = len(centered)
    variance = float(centered @ centered) / n
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1)  # Bartlett kernel
        variance += 2.0 * weight * float(centered[lag:] @ centered[:-lag]) / n
    return variance


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, lags: int | None = None) -> DieboldMarianoResult:
    """DM test of equal predictive accuracy on d_t = loss_a - loss_b (HAC standard error)."""
    d = (pd.Series(loss_a, dtype=float) - pd.Series(loss_b, dtype=float)).dropna().to_numpy()
    n = len(d)
    if n < 10:
        raise ValueError(f"Need at least 10 paired losses, got {n}")
    mean_diff = float(d.mean())
    nw_lags = lags if lags is not None else int(np.floor(4 * (n / 100) ** (2 / 9)))
    variance = _newey_west_variance(d, nw_lags)
    if variance <= 0:
        return DieboldMarianoResult(stat=0.0, pvalue=1.0, mean_diff=mean_diff)
    stat = mean_diff / np.sqrt(variance / n)
    return DieboldMarianoResult(stat=float(stat), pvalue=float(2 * norm.sf(abs(stat))), mean_diff=mean_diff)


def block_bootstrap_bias_diff(
    realized_returns: pd.Series,
    predicted_a: pd.Series,
    predicted_b: pd.Series,
    block: int = BOOTSTRAP_BLOCK,
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = 0,
    confidence: float = 0.95,
) -> BootstrapCI:
    """Moving-block bootstrap CI for bias(a) - bias(b), resampling days jointly for both models."""
    aligned = pd.concat([realized_returns, predicted_a, predicted_b], axis=1, join="inner").dropna().to_numpy()
    n = len(aligned)
    if n < 2 * block:
        raise ValueError(f"Need at least {2 * block} observations for block={block}")
    z_a, z_b = aligned[:, 0] / aligned[:, 1], aligned[:, 0] / aligned[:, 2]
    estimate = float(z_a.std(ddof=1) - z_b.std(ddof=1))

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    draws = z_a[idx].std(axis=1, ddof=1) - z_b[idx].std(axis=1, ddof=1)
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(draws, [tail, 1.0 - tail])
    return BootstrapCI(estimate=estimate, low=float(low), high=float(high))


def evaluate_backtest(backtest: pd.DataFrame) -> dict[str, float]:
    """One-row scorecard: biases, gap, forecast/realized vol, exposure and DM test on QLIKE."""
    realized = backtest["realized_return"]
    base_pred, aug_pred = backtest[_pred_column(BASELINE_MODEL)], backtest[_pred_column(AUGMENTED_MODEL)]
    bias_base, bias_aug = bias_statistic(realized, base_pred), bias_statistic(realized, aug_pred)
    dm = diebold_mariano(qlike_loss(realized, base_pred), qlike_loss(realized, aug_pred))
    return {
        "theme_exposure": float(backtest["theme_exposure"].mean()),
        "bias_baseline": bias_base,
        "bias_augmented": bias_aug,
        "gap": bias_base - bias_aug,
        "fcst_vol_baseline": float(base_pred.mean() * ANNUALIZE_VOL),
        "fcst_vol_augmented": float(aug_pred.mean() * ANNUALIZE_VOL),
        "realized_vol": float(realized.std(ddof=1) * ANNUALIZE_VOL),
        "dm_stat": dm.stat,  # > 0 => Augmented has lower QLIKE loss
        "dm_pvalue": dm.pvalue,
        "n_days": float(len(backtest)),
    }
