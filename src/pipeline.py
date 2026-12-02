"""End-to-end case study orchestration (shared by the CLI, notebook and Streamlit app).

    python -m src.pipeline            # uses cached data in data/ when available
    python -m src.pipeline --refresh  # re-download everything
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import (
    AUGMENTED_MODEL,
    BASELINE_MODEL,
    RISK_MODEL_REBALANCE_FREQ,
    ROLLING_WINDOW,
    TRADING_DAYS_PER_YEAR,
)
from src.data_loader import MarketData, load_dataset
from src.factor_builder import OrthogonalizedFactor, build_glp1_factor, factor_correlations
from src.risk_attribution import (
    TrojanHorsePortfolio,
    bias_statistic,
    compare_models,
    construct_trojan_horse,
    decompose_snapshot,
    max_drawdown,
    var_breach_rate,
)
from src.risk_model import RiskModelResult, run_baseline_and_augmented

logger = logging.getLogger(__name__)

ANNUALIZE_VOL = np.sqrt(TRADING_DAYS_PER_YEAR)


@dataclass(frozen=True)
class CaseStudyResult:
    data: MarketData
    glp1: OrthogonalizedFactor
    baseline: RiskModelResult
    augmented: RiskModelResult
    trojan_horse: TrojanHorsePortfolio  # built on the latest Augmented snapshot
    model_comparison: pd.DataFrame
    backtest: pd.DataFrame  # daily out-of-sample realized vs. forecast


def backtest_trojan_horse(
    asset_returns: pd.DataFrame,
    baseline: RiskModelResult,
    augmented: RiskModelResult,
    **trojan_kwargs,
) -> pd.DataFrame:
    """Walk-forward test: at each rebalance date build the Trojan Horse from the Augmented
    snapshot, hold it to the next rebalance, and record realized daily P&L alongside each
    model's ex-ante daily volatility forecast. Strictly out-of-sample."""
    frames = []
    snapshots = augmented.snapshots
    for current, following in zip(snapshots[:-1], snapshots[1:], strict=True):
        try:
            portfolio = construct_trojan_horse(current, **trojan_kwargs)
        except RuntimeError as exc:
            logger.warning("Skipping holding period after %s: %s", current.date.date(), exc)
            continue
        w = portfolio.weights

        in_period = (asset_returns.index > current.date) & (asset_returns.index <= following.date)
        holding = asset_returns.loc[in_period, list(w.index)]
        if holding.empty:
            continue
        # decompose_snapshot raises if a weighted asset is missing from a snapshot.
        forecasts = {
            f"{label}_pred_vol": decompose_snapshot(w, snap, annualize=False)[0].total_vol
            for label, snap in ((BASELINE_MODEL, baseline.asof(current.date)), (AUGMENTED_MODEL, current))
        }
        realized = holding.fillna(0.0).to_numpy() @ w.to_numpy()
        frames.append(
            pd.DataFrame({"realized_return": realized, **forecasts, "formed_on": current.date}, index=holding.index)
        )
    if not frames:
        raise ValueError("Backtest produced no holding periods; need at least two snapshots")
    return pd.concat(frames)


def summarize_backtest(backtest: pd.DataFrame) -> pd.DataFrame:
    """Bias statistic, annualized forecast vs. realized vol, 99% VaR breach rate, drawdown."""
    realized = backtest["realized_return"]
    realized_vol = float(realized.std(ddof=1) * ANNUALIZE_VOL)
    rows = {}
    for label in (BASELINE_MODEL, AUGMENTED_MODEL):
        predicted = backtest[f"{label}_pred_vol"]
        rows[label] = {
            "bias_statistic": bias_statistic(realized, predicted),
            "avg_forecast_vol_ann": float(predicted.mean() * ANNUALIZE_VOL),
            "realized_vol_ann": realized_vol,
            "var99_breach_rate": var_breach_rate(realized, predicted),
            "realized_max_drawdown": max_drawdown(realized),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def run_case_study(
    refresh: bool = False,
    window: int = ROLLING_WINDOW,
    rebalance_freq: int = RISK_MODEL_REBALANCE_FREQ,
    n_jobs: int = 1,
) -> CaseStudyResult:
    data = load_dataset(refresh=refresh)
    glp1 = build_glp1_factor(data.asset_returns, data.baseline_factors, window=window)
    baseline, augmented = run_baseline_and_augmented(
        data.asset_excess_returns,
        data.baseline_factors,
        glp1.factor,
        window=window,
        rebalance_freq=rebalance_freq,
        n_jobs=n_jobs,
    )
    trojan = construct_trojan_horse(augmented.latest())
    comparison = compare_models(
        trojan.weights,
        {BASELINE_MODEL: baseline.latest(), AUGMENTED_MODEL: augmented.latest()},
    )
    backtest = backtest_trojan_horse(data.asset_returns, baseline, augmented)
    return CaseStudyResult(data, glp1, baseline, augmented, trojan, comparison, backtest)


def _report(result: CaseStudyResult) -> str:
    fmt = {"float_format": lambda x: f"{x:,.4f}"}
    corr = factor_correlations(result.glp1.factor, result.data.baseline_factors)
    raw_corr = factor_correlations(result.glp1.raw, result.data.baseline_factors)
    th = result.trojan_horse.weights
    sections = [
        f"Sample: {result.data.asset_returns.index.min().date()} -> {result.data.asset_returns.index.max().date()}"
        f" | {result.data.asset_returns.shape[1]} assets",
        "Correlation with baseline factors (raw vs. orthogonalized):\n"
        + pd.concat([raw_corr.rename("raw"), corr.rename("ortho")], axis=1).to_string(**fmt),
        f"Timing: GLP1 ortho {result.glp1.elapsed_seconds:.1f}s | "
        f"Baseline {result.baseline.elapsed_seconds:.1f}s | Augmented {result.augmented.elapsed_seconds:.1f}s",
        "Average in-sample R^2 (latest snapshot): "
        f"Baseline {result.baseline.latest().r_squared.mean():.3f} | "
        f"Augmented {result.augmented.latest().r_squared.mean():.3f}",
        f"Trojan Horse ({result.augmented.latest().date.date()}) top positions:\n"
        + th[th != 0].sort_values().to_string(**fmt),
        "Factor exposures:\n" + result.trojan_horse.factor_exposures.to_string(**fmt),
        "Ex-ante risk (annualized) under each model:\n" + result.model_comparison.to_string(**fmt),
        "Walk-forward backtest:\n" + summarize_backtest(result.backtest).to_string(**fmt),
    ]
    return "\n\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description="GLP-1 thematic risk model case study")
    parser.add_argument("--refresh", action="store_true", help="re-download market data")
    parser.add_argument("--rebalance-freq", type=int, default=RISK_MODEL_REBALANCE_FREQ)
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    logging.getLogger("yfinance").setLevel(logging.WARNING)  # silence benign tz-cache notices
    result = run_case_study(refresh=args.refresh, rebalance_freq=args.rebalance_freq, n_jobs=args.n_jobs)
    logger.info("Case study complete\n\n%s", _report(result))


if __name__ == "__main__":
    main()
