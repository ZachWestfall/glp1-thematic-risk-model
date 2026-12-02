"""Shared offline fixtures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import BASELINE_FACTORS, GLP1_LONG, GLP1_SHORT
from src.data_loader import MarketData

SYNTHETIC_N_OBS = 420
N_OTHER_NAMES = 11


@pytest.fixture
def synthetic_market() -> MarketData:
    """Assets that load on the baseline factors plus a hidden theme driving the basket names."""
    rng = np.random.default_rng(7)
    n_obs = SYNTHETIC_N_OBS
    index = pd.bdate_range("2021-01-01", periods=n_obs)
    baseline = pd.DataFrame(
        rng.normal(0.0, 0.008, (n_obs, len(BASELINE_FACTORS))), index=index, columns=list(BASELINE_FACTORS)
    )
    theme = rng.normal(0.0, 0.01, n_obs)

    tickers = list(GLP1_LONG) + list(GLP1_SHORT) + [f"X{i}" for i in range(N_OTHER_NAMES)]
    theme_loading = np.array(
        [1.0] * len(GLP1_LONG) + [-1.0] * len(GLP1_SHORT) + list(rng.normal(0, 0.7, N_OTHER_NAMES))
    )
    returns = (
        baseline.to_numpy() @ rng.normal(0.0, 0.6, (len(BASELINE_FACTORS), len(tickers)))
        + np.outer(theme, theme_loading)
        + rng.normal(0.0, 0.006, (n_obs, len(tickers)))
    )
    asset_returns = pd.DataFrame(returns, index=index, columns=tickers)
    risk_free = pd.Series(0.0001, index=index, name="RF")
    return MarketData(
        asset_returns=asset_returns,
        asset_excess_returns=asset_returns.sub(risk_free, axis=0),
        baseline_factors=baseline,
        risk_free=risk_free,
        benchmark_returns=baseline["Mkt-RF"] + risk_free,
        sector_map=pd.Series("Synthetic", index=tickers),
    )
