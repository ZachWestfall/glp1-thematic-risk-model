"""Streamlit dashboard skeleton for the GLP-1 thematic risk model.

    streamlit run app.py
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    AUGMENTED_MODEL,
    BASELINE_MODEL,
    BASELINE_SETS,
    CONSTRUCTIONS,
    GLP1_FACTOR,
    TRADING_DAYS_PER_YEAR,
    validation_config,
)
from src.data_loader import load_dataset
from src.factor_builder import factor_correlations
from src.pipeline import CaseStudyResult, run_case_study, summarize_backtest
from src.risk_attribution import decompose_snapshot
from src.validation import ValidationReport, criteria_scorecard, run_validation

logging.basicConfig(level=logging.INFO)

SERIES_COLORS = ("#2a78d6", "#eb6834")  # categorical slots 1-2 (validated reference palette)
LINE_WIDTH = 2
REBALANCE_CHOICES = (5, 10, 21, 63)
APP_MATCHED_PLACEBOS = 20  # fewer than the CLI default (50) to keep the app responsive
APP_RANDOM_PLACEBOS = 5

st.set_page_config(page_title="GLP-1 Thematic Risk Model", layout="wide")


@st.cache_resource(show_spinner="Loading data and estimating risk models...")
def load_case_study(rebalance_freq: int) -> CaseStudyResult:
    return run_case_study(rebalance_freq=rebalance_freq)


@st.cache_resource(show_spinner="Running the validation suite (placebo themes)...")
def load_validation(construction: str, baseline_set: str) -> ValidationReport:
    return run_validation(load_dataset(), cfg=validation_config(construction, baseline_set),
                          n_matched=APP_MATCHED_PLACEBOS, n_random=APP_RANDOM_PLACEBOS, n_jobs=-1)


def _line_chart(frame: pd.DataFrame, title: str, y_title: str) -> go.Figure:
    fig = go.Figure()
    for color, column in zip(SERIES_COLORS, frame.columns, strict=False):
        fig.add_trace(go.Scatter(x=frame.index, y=frame[column], name=column, mode="lines",
                                 line={"width": LINE_WIDTH, "color": color}))
    fig.update_layout(title=title, yaxis_title=y_title, hovermode="x unified", legend_orientation="h")
    return fig


def _bar_chart(series: pd.Series, title: str, x_title: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=series.to_numpy(), y=series.index, orientation="h",
                           marker_color=SERIES_COLORS[0]))
    fig.update_layout(title=title, xaxis_title=x_title, bargap=0.25,
                      height=max(320, 22 * len(series)))
    return fig


def render_factor_tab(result: CaseStudyResult) -> None:
    glp1 = result.glp1
    cumulative = pd.concat([glp1.raw, glp1.factor], axis=1).add(1.0).cumprod().sub(1.0)
    st.plotly_chart(_line_chart(cumulative, "Cumulative return: raw basket vs. orthogonalized factor",
                                "Cumulative return"), width="stretch")
    corr = pd.concat(
        [factor_correlations(glp1.raw, result.data.baseline_factors).rename("Raw basket"),
         factor_correlations(glp1.factor, result.data.baseline_factors).rename(GLP1_FACTOR)],
        axis=1,
    )
    st.subheader("Correlation with baseline factors")
    st.dataframe(corr.style.format("{:+.3f}"), width="stretch")


def render_trojan_tab(result: CaseStudyResult) -> None:
    snapshot = result.augmented.latest()
    st.caption(f"Built on the {AUGMENTED_MODEL} snapshot dated {snapshot.date.date()}. "
               "Dollar-neutral; zero exposure to Mkt-RF, XLV and XLP.")
    st.subheader("Ex-ante annualized risk under each model")
    st.dataframe(result.model_comparison.style.format("{:.3f}"), width="stretch")

    left, right = st.columns(2)
    weights = result.trojan_horse.weights
    left.plotly_chart(_bar_chart(weights[weights != 0].sort_values(), "Position weights", "Weight"),
                      width="stretch")
    _, factors, _ = decompose_snapshot(weights, snapshot)
    right.plotly_chart(_bar_chart(factors["pct_contribution"].sort_values(),
                                  f"{AUGMENTED_MODEL} model: % contribution to risk", "% of variance"),
                       width="stretch")


def render_backtest_tab(result: CaseStudyResult) -> None:
    backtest = result.backtest
    ann = np.sqrt(TRADING_DAYS_PER_YEAR)
    window = TRADING_DAYS_PER_YEAR // 4
    forecast = backtest[[f"{BASELINE_MODEL}_pred_vol", f"{AUGMENTED_MODEL}_pred_vol"]].mul(ann)
    forecast = forecast.set_axis([f"{BASELINE_MODEL} forecast", f"{AUGMENTED_MODEL} forecast"], axis=1)
    realized = backtest["realized_return"].rolling(window).std().mul(ann).rename(f"Realized ({window}d)")
    st.plotly_chart(_line_chart(forecast, "Forecast vs. realized volatility (annualized)", "Volatility"),
                    width="stretch")
    st.line_chart(realized)  # separate chart: a third series would exceed the two-color comparison
    st.subheader("Out-of-sample forecast accuracy")
    st.dataframe(summarize_backtest(backtest).style.format("{:.3f}"), width="stretch")


def _placebo_histogram(report: ValidationReport) -> go.Figure:
    table = report.placebos.table
    gaps = table.loc[table["kind"] == "matched", "gap"]
    fig = go.Figure(go.Histogram(x=gaps, name="Matched placebos", marker_color=SERIES_COLORS[0], nbinsx=15))
    fig.add_vline(x=report.placebos.real_gap, line_width=LINE_WIDTH, line_color=SERIES_COLORS[1],
                  annotation_text=f"{report.theme.name} ({report.placebos.real_gap:+.3f})")
    fig.update_layout(title="Bias-statistic gap (Baseline − Augmented): real theme vs. placebos",
                      xaxis_title="Gap", yaxis_title="Placebo count", bargap=0.08, showlegend=False)
    return fig


def render_validation_tab() -> None:
    st.caption("Is the forecast improvement specific to GLP-1, or does any basket produce it? "
               f"Runs {APP_MATCHED_PLACEBOS} sector-matched placebo themes through the identical pipeline.")
    left, right = st.columns(2)
    construction = left.selectbox("Theme construction", CONSTRUCTIONS, index=1,
                                  help="patched = inverse-vol legs, leave-one-out, in-window FWL, dual-neutral")
    baseline_set = right.selectbox("Baseline", BASELINE_SETS, index=1,
                                   help="institutional adds industry ETF factors (JETS, IHI, IHF, ...)")
    if not st.toggle("Run validation (about a minute the first time)"):
        return
    report = load_validation(construction, baseline_set)

    st.subheader("Pre-registered criteria")
    st.dataframe(criteria_scorecard(report), width="stretch")
    st.plotly_chart(_placebo_histogram(report), width="stretch")
    st.subheader("Construction scorecard")
    st.caption("gap = bias_baseline − bias_augmented; dm_stat > 0 favours the Augmented model (QLIKE).")
    st.dataframe(report.constructions.style.format("{:.3f}"), width="stretch")
    st.subheader("Self-inclusion: standard vs leave-one-out theme beta")
    st.dataframe(report.mechanical_exposures.style.format("{:+.3f}"), width="stretch")


def main() -> None:
    st.title("GLP-1 Thematic Risk Model")
    st.caption("How an orthogonalized GLP-1 factor exposes risk that a Fama-French + Sector model misses.")
    with st.sidebar:
        rebalance_freq = st.select_slider("Risk-model rebalance (trading days)", REBALANCE_CHOICES, value=21)
        st.caption("First run downloads data and caches it in data/.")

    try:
        result = load_case_study(rebalance_freq)
    except Exception as exc:  # surface a readable message instead of a stack trace
        logging.exception("Case study failed")
        st.error(f"Could not run the case study: {exc}")
        st.stop()

    factor_tab, trojan_tab, backtest_tab, validation_tab = st.tabs(
        ["GLP-1 Factor", "Trojan Horse", "Backtest", "Validation"]
    )
    with factor_tab:
        render_factor_tab(result)
    with trojan_tab:
        render_trojan_tab(result)
    with backtest_tab:
        render_backtest_tab(result)
    with validation_tab:
        render_validation_tab()


main()
