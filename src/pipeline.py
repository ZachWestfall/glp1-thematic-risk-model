"""End-to-end case study orchestration (shared by the CLI, notebook and Streamlit app).

    python -m src.pipeline              # uses cached data in data/ when available
    python -m src.pipeline --refresh    # re-download everything
    python -m src.pipeline --validate   # circularity validation suite (placebos etc.)
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass

import pandas as pd

from src.backtest import backtest_trojan_horse, summarize_backtest  # noqa: F401 (re-exported API)
from src.config import (
    AUGMENTED_MODEL,
    BASELINE_MODEL,
    BASELINE_SETS,
    CONSTRUCTIONS,
    PLACEBO_MATCHED_DEFAULT,
    PLACEBO_RANDOM_DEFAULT,
    RISK_MODEL_REBALANCE_FREQ,
    ROLLING_WINDOW,
    validation_config,
)
from src.data_loader import MarketData, load_dataset
from src.factor_builder import OrthogonalizedFactor, build_glp1_factor, factor_correlations
from src.portfolio_construction import TrojanHorsePortfolio, construct_trojan_horse
from src.risk_attribution import compare_models
from src.risk_model import RiskModelResult, run_baseline_and_augmented

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CaseStudyResult:
    data: MarketData
    glp1: OrthogonalizedFactor
    baseline: RiskModelResult
    augmented: RiskModelResult
    trojan_horse: TrojanHorsePortfolio  # built on the latest Augmented snapshot
    model_comparison: pd.DataFrame
    backtest: pd.DataFrame  # daily out-of-sample realized vs. forecast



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
    parser.add_argument("--validate", action="store_true", help="run the circularity validation suite")
    parser.add_argument("--n-matched", type=int, default=PLACEBO_MATCHED_DEFAULT, help="sector-matched placebos")
    parser.add_argument("--n-random", type=int, default=PLACEBO_RANDOM_DEFAULT, help="random placebos")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", choices=CONSTRUCTIONS, default="original",
                        help="theme construction: original (circular) or patched (all fixes)")
    parser.add_argument("--baseline", choices=BASELINE_SETS, default="spec",
                        help="baseline factor set: spec (FF5+Mom+4 sectors) or institutional (+ industries)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    logging.getLogger("yfinance").setLevel(logging.WARNING)  # silence benign tz-cache notices
    if args.validate:
        from src.validation import format_validation_report, run_validation

        cfg = validation_config(args.config, args.baseline)
        report = run_validation(load_dataset(refresh=args.refresh), cfg=cfg, n_matched=args.n_matched,
                                n_random=args.n_random, seed=args.seed, n_jobs=args.n_jobs)
        logger.info("Validation complete\n\n%s", format_validation_report(report))
        return
    result = run_case_study(refresh=args.refresh, rebalance_freq=args.rebalance_freq, n_jobs=args.n_jobs)
    logger.info("Case study complete\n\n%s", _report(result))


if __name__ == "__main__":
    main()
