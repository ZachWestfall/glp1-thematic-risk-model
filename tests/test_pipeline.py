"""Offline tests for the end-to-end pipeline using a synthetic MarketData panel."""
from __future__ import annotations

import pytest

from src import pipeline
from src.config import AUGMENTED_MODEL, BASELINE_MODEL

WINDOW = 100
REBALANCE = 40


@pytest.fixture
def case_study(monkeypatch, synthetic_market) -> pipeline.CaseStudyResult:
    monkeypatch.setattr(pipeline, "load_dataset", lambda refresh=False: synthetic_market)
    return pipeline.run_case_study(window=WINDOW, rebalance_freq=REBALANCE)


def test_case_study_runs_end_to_end(case_study):
    assert case_study.augmented.dates.equals(case_study.baseline.dates)
    assert set(case_study.model_comparison.index) == {BASELINE_MODEL, AUGMENTED_MODEL}
    assert case_study.trojan_horse.weights.sum() == pytest.approx(0.0, abs=1e-6)


def test_backtest_is_strictly_out_of_sample(case_study):
    backtest = case_study.backtest
    assert (backtest.index > backtest["formed_on"]).all()
    assert backtest.index.is_unique and backtest.index.is_monotonic_increasing
    first_snapshot = case_study.augmented.dates[0]
    assert backtest.index.min() > first_snapshot
    assert (backtest[[f"{BASELINE_MODEL}_pred_vol", f"{AUGMENTED_MODEL}_pred_vol"]] > 0).all().all()


def test_summarize_backtest_reports_both_models(case_study):
    summary = pipeline.summarize_backtest(case_study.backtest)
    assert list(summary.index) == [BASELINE_MODEL, AUGMENTED_MODEL]
    assert (summary["bias_statistic"] > 0).all()
    assert (summary["realized_max_drawdown"] <= 0).all()
    # The hidden theme should make the Baseline model under-forecast relative to Augmented.
    assert summary.loc[BASELINE_MODEL, "bias_statistic"] > summary.loc[AUGMENTED_MODEL, "bias_statistic"]


def test_report_contains_key_sections(case_study):
    report = pipeline._report(case_study)
    for heading in ("Correlation with baseline factors", "Trojan Horse", "Walk-forward backtest"):
        assert heading in report
