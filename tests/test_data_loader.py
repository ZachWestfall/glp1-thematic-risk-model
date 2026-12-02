"""Offline tests for data-loader transformations (no network access)."""
from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd
import pytest

from src import data_loader
from src.config import BENCHMARK, FF_FACTORS, RISK_FREE, SECTOR_ETFS
from src.data_loader import _parse_french_csv, build_sector_factors, prices_to_returns, universe_tickers

FRENCH_CSV_SAMPLE = """This file was created using the 202510 CRSP database.
The 1-month TBill return is from Ibbotson and Associates Inc.

,Mkt-RF,SMB,HML,RMW,CMA,RF
20220103,   0.73,  -0.28,  -0.12,   0.40,  -0.05,  0.000
20220104,  -0.10,   0.30,   2.10,   0.77,   1.20,  0.000
20220105,  -2.20,  -0.33,   1.21,   0.88,   0.49,  0.000

Copyright 2025 Eugene F. Fama and Kenneth R. French
"""


def test_parse_french_csv_handles_preamble_and_footer():
    frame = _parse_french_csv(FRENCH_CSV_SAMPLE)
    assert list(frame.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    assert list(frame.index) == list(pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-05"]))
    assert frame.loc["2022-01-05", "Mkt-RF"] == pytest.approx(-2.20)


def test_parse_french_csv_rejects_headerless_text():
    with pytest.raises(ValueError):
        _parse_french_csv("no table here\njust text\n")


def test_prices_to_returns_simple_returns():
    prices = pd.DataFrame({"A": [100.0, 110.0, 99.0]}, index=pd.bdate_range("2024-01-01", periods=3))
    returns = prices_to_returns(prices)
    np.testing.assert_allclose(returns["A"].to_numpy(), [0.10, -0.10])


def test_sector_factors_relative_vs_excess():
    index = pd.bdate_range("2024-01-01", periods=2)
    etfs = pd.DataFrame({"XLV": [0.02, -0.01]}, index=index)
    spy = pd.Series([0.01, 0.01], index=index)
    rf = pd.Series([0.0001, 0.0001], index=index)
    np.testing.assert_allclose(build_sector_factors(etfs, spy, rf, relative=True)["XLV"], [0.01, -0.02])
    np.testing.assert_allclose(build_sector_factors(etfs, spy, rf, relative=False)["XLV"], [0.0199, -0.0101])


def test_universe_contains_required_names_without_duplicates():
    tickers = universe_tickers()
    required = {"LLY", "NVO", "AMGN", "VKTX", "DVA", "FMS", "DXCM", "PODD", "ISRG",
                "PEP", "KO", "MDLZ", "KHC", "MCD", "CMG", "DAL", "UAL"}
    assert required <= set(tickers)
    assert len(tickers) == len(set(tickers))
    assert 45 <= len(tickers) <= 55


# --------------------------------------------------------------------------------------
# Network-facing code, exercised with fakes (still fully offline)
# --------------------------------------------------------------------------------------
def test_load_or_fetch_uses_cache_until_refresh(tmp_path):
    calls = []

    def fetch():
        calls.append(1)
        return pd.DataFrame({"A": [1.0, 2.0]}, index=pd.bdate_range("2024-01-01", periods=2))

    path = tmp_path / "x.parquet"
    first = data_loader._load_or_fetch(path, fetch, refresh=False)
    second = data_loader._load_or_fetch(path, fetch, refresh=False)
    data_loader._load_or_fetch(path, fetch, refresh=True)
    assert len(calls) == 2
    pd.testing.assert_frame_equal(first, second, check_freq=False)


def _fake_yfinance(frames):
    """Module stub whose download() pops the next item (an Exception is raised)."""
    queue = list(frames)

    def download(*args, **kwargs):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return types.SimpleNamespace(download=download)


def test_fetch_prices_retries_and_drops_empty_tickers(monkeypatch):
    index = pd.date_range("2024-01-02", periods=3, freq="B", tz="America/New_York")
    columns = pd.MultiIndex.from_product([["Close", "Open"], ["AAA", "BBB"]], names=["Price", "Ticker"])
    raw = pd.DataFrame(np.nan, index=index, columns=columns)
    raw[("Close", "AAA")] = [10.0, 11.0, 12.0]
    monkeypatch.setitem(sys.modules, "yfinance", _fake_yfinance([ConnectionError("rate limited"), raw]))
    monkeypatch.setattr(data_loader.time, "sleep", lambda _: None)

    prices = data_loader.fetch_prices(["AAA", "BBB"], start="2024-01-01")
    assert list(prices.columns) == ["AAA"]
    assert prices.index.tz is None


def test_fetch_prices_raises_after_exhausting_retries(monkeypatch):
    failures = [ConnectionError("down")] * data_loader.MAX_DOWNLOAD_RETRIES
    monkeypatch.setitem(sys.modules, "yfinance", _fake_yfinance(failures))
    monkeypatch.setattr(data_loader.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError):
        data_loader.fetch_prices(["AAA"], start="2024-01-01")


def test_fetch_french_falls_back_to_direct_csv(monkeypatch):
    def broken_reader(*args, **kwargs):
        raise ImportError("pandas-datareader incompatible")

    monkeypatch.setattr("pandas_datareader.data.DataReader", broken_reader)
    monkeypatch.setattr(data_loader, "_fetch_french_direct", lambda _: _parse_french_csv(FRENCH_CSV_SAMPLE))
    frame = data_loader._fetch_french(data_loader.FF5_DATASET, start="2022-01-04")
    assert list(frame.index) == list(pd.to_datetime(["2022-01-04", "2022-01-05"]))


def test_fetch_fama_french_combines_and_converts_to_decimals(monkeypatch):
    index = pd.bdate_range("2024-01-01", periods=2)
    ff5 = pd.DataFrame(1.0, index=index, columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
    mom = pd.DataFrame({"Mom   ": [2.0, 4.0]}, index=index).rename(columns=str.strip)
    monkeypatch.setattr(
        data_loader, "_fetch_french", lambda name, start: ff5 if name == data_loader.FF5_DATASET else mom
    )
    factors = data_loader.fetch_fama_french("2024-01-01")
    assert list(factors.columns) == [*FF_FACTORS, RISK_FREE]
    np.testing.assert_allclose(factors["Mom"], [0.02, 0.04])
    np.testing.assert_allclose(factors["Mkt-RF"], [0.01, 0.01])


def test_load_dataset_aligns_and_builds_factors(monkeypatch):
    index = pd.bdate_range("2024-01-01", periods=6)
    tickers = ["LLY", "PEP", *SECTOR_ETFS, BENCHMARK]
    prices = pd.DataFrame(
        100.0 * np.cumprod(1 + np.linspace(0.001, 0.006, 6)[:, None] * np.arange(1, len(tickers) + 1), axis=0),
        index=index, columns=tickers,
    )
    ff = pd.DataFrame(0.001, index=index[2:], columns=[*FF_FACTORS, RISK_FREE])  # starts later
    monkeypatch.setattr(data_loader, "load_prices", lambda *a, **k: prices)
    monkeypatch.setattr(data_loader, "load_fama_french", lambda *a, **k: ff)

    market = data_loader.load_dataset()
    assert market.asset_returns.index.equals(ff.index)
    assert list(market.asset_returns.columns) == ["LLY", "PEP"]
    returns = prices_to_returns(prices).loc[ff.index]
    np.testing.assert_allclose(market.baseline_factors["XLV"], returns["XLV"] - returns[BENCHMARK])
    np.testing.assert_allclose(market.asset_excess_returns["LLY"], returns["LLY"] - 0.001)
    assert market.sector_map["PEP"] == "Consumer Staples"


def test_empty_download_is_not_cached(tmp_path):
    path = tmp_path / "empty.parquet"
    with pytest.raises(RuntimeError):
        data_loader._load_or_fetch(path, pd.DataFrame, refresh=False)
    assert not path.exists()


def test_french_missing_sentinels_become_nan(monkeypatch):
    index = pd.bdate_range("2024-01-01", periods=2)
    frame = pd.DataFrame({"SMB": [0.5, -99.99], "HML": [-999.0, 0.1]}, index=index)
    monkeypatch.setattr("pandas_datareader.data.DataReader", lambda *a, **k: {0: frame})
    cleaned = data_loader._fetch_french("any", start="2024-01-01")
    assert cleaned.isna().to_numpy().tolist() == [[False, True], [True, False]]
