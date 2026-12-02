"""Market data ingestion with local parquet caching.

Sources
-------
* Yahoo Finance (``yfinance``): split/dividend-adjusted daily closes for the stock
  universe, the sector ETFs and SPY.
* Ken French data library (``pandas-datareader``): daily Fama-French 5 factors and
  momentum. If pandas-datareader fails (it lags pandas releases), the official CSV zip
  is downloaded and parsed directly.

Every download is cached in ``data/`` as parquet, keyed by its request parameters, so
subsequent runs are instant. Pass ``refresh=True`` to pull fresh data.
"""
from __future__ import annotations

import hashlib
import io
import logging
import time
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import pandas as pd

from src.config import (
    BASELINE_FACTORS,
    BENCHMARK,
    DATA_DIR,
    FF_FACTORS,
    INDUSTRY_ETFS,
    RISK_FREE,
    ROLLING_WINDOW,
    SECTOR_ETFS,
    START_DATE,
    UNIVERSE,
)

logger = logging.getLogger(__name__)

FRENCH_BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FF5_DATASET = "F-F_Research_Data_5_Factors_2x3_daily"
MOM_DATASET = "F-F_Momentum_Factor_daily"
DOWNLOAD_TIMEOUT_SECONDS = 60
MAX_DOWNLOAD_RETRIES = 3
PERCENT = 100.0
FRENCH_MISSING_SENTINEL = -99.99  # Ken French files code missing values as -99.99 / -999

T = TypeVar("T")


@dataclass(frozen=True)
class MarketData:
    """Aligned daily panel used by every downstream module (all returns in decimals)."""

    asset_returns: pd.DataFrame  # simple returns of the stock universe
    asset_excess_returns: pd.DataFrame  # asset_returns - RF
    baseline_factors: pd.DataFrame  # Mkt-RF, SMB, HML, RMW, CMA, Mom, XLV, XLP, XLY, XLI
    risk_free: pd.Series
    benchmark_returns: pd.Series  # SPY
    sector_map: pd.Series  # ticker -> sub-industry label
    industry_factors: pd.DataFrame | None = None  # industry ETF minus parent sector ETF


# --------------------------------------------------------------------------------------
# Universe helpers
# --------------------------------------------------------------------------------------
def universe_tickers() -> tuple[str, ...]:
    """Unique stock tickers in configuration order."""
    return tuple(dict.fromkeys(t for group in UNIVERSE.values() for t in group))


def sector_map() -> pd.Series:
    pairs = {ticker: sector for sector, tickers in UNIVERSE.items() for ticker in tickers}
    return pd.Series(pairs, name="sector")


def all_tickers() -> tuple[str, ...]:
    return universe_tickers() + SECTOR_ETFS + tuple(INDUSTRY_ETFS) + (BENCHMARK,)


# --------------------------------------------------------------------------------------
# Caching
# --------------------------------------------------------------------------------------
def _cache_path(cache_dir: Path, prefix: str, *key_parts: str) -> Path:
    digest = hashlib.sha1("|".join(key_parts).encode()).hexdigest()[:10]
    return Path(cache_dir) / f"{prefix}_{digest}.parquet"


def _load_or_fetch(path: Path, fetch: Callable[[], pd.DataFrame], refresh: bool) -> pd.DataFrame:
    if path.exists() and not refresh:
        logger.info("Loaded cache %s", path.name)
        return pd.read_parquet(path)
    frame = fetch()
    if frame.empty:
        raise RuntimeError(f"Fetched an empty frame for {path.name}; refusing to cache it")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    logger.info("Cached %d rows x %d cols -> %s", *frame.shape, path.name)
    return frame


def _with_retries(action: Callable[[], T], description: str) -> T:
    """Run ``action`` with exponential back-off; re-raise as RuntimeError after the last try."""
    last_error: Exception | None = None
    for attempt in range(1, MAX_DOWNLOAD_RETRIES + 1):
        try:
            return action()
        except Exception as exc:  # network errors, rate limits, malformed payloads
            last_error = exc
            logger.warning("%s failed (attempt %d/%d): %s", description, attempt, MAX_DOWNLOAD_RETRIES, exc)
            if attempt < MAX_DOWNLOAD_RETRIES:
                time.sleep(2**attempt)
    raise RuntimeError(f"{description} failed after {MAX_DOWNLOAD_RETRIES} attempts") from last_error


def _naive_datetime_index(index: pd.Index) -> pd.DatetimeIndex:
    dt_index = pd.DatetimeIndex(pd.to_datetime(index))
    return dt_index.tz_convert(None) if dt_index.tz is not None else dt_index


# --------------------------------------------------------------------------------------
# Prices (Yahoo Finance)
# --------------------------------------------------------------------------------------
def fetch_prices(tickers: Iterable[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download adjusted daily closes; tickers without data are dropped with a warning."""
    import yfinance as yf  # lazy: keeps offline imports (tests) lightweight

    symbols = list(tickers)

    def download() -> pd.DataFrame:
        frame = yf.download(symbols, start=start, end=end, auto_adjust=True, progress=False, threads=True)
        if frame is None or frame.empty:
            raise RuntimeError("yfinance returned an empty frame")
        return frame

    raw = _with_retries(download, f"Price download ({len(symbols)} tickers)")
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
    else:  # single-ticker download
        close = raw[["Close"]].set_axis(symbols[:1], axis=1)
    close = close.dropna(axis=1, how="all").dropna(axis=0, how="all")

    missing = sorted(set(symbols) - set(close.columns))
    if missing:
        logger.warning("No price data for %d tickers (dropped): %s", len(missing), missing)
    ordered = [s for s in symbols if s in close.columns]
    return close[ordered].set_axis(_naive_datetime_index(close.index), axis=0).sort_index()


def load_prices(
    tickers: Iterable[str] | None = None,
    start: str = START_DATE,
    refresh: bool = False,
    cache_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    symbols = tuple(tickers) if tickers is not None else all_tickers()
    path = _cache_path(cache_dir, "prices", start, *sorted(symbols))
    return _load_or_fetch(path, lambda: fetch_prices(symbols, start), refresh)


def prices_to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns; the first (undefined) row is dropped."""
    return (prices / prices.shift(1) - 1.0).iloc[1:].dropna(how="all")


# --------------------------------------------------------------------------------------
# Fama-French factors (Ken French data library)
# --------------------------------------------------------------------------------------
def _parse_french_csv(text: str) -> pd.DataFrame:
    """Parse a Ken French daily CSV (preamble, ``,Col1,Col2`` header, YYYYMMDD rows, footer)."""
    lines = text.splitlines()
    header_idx = next((i for i, line in enumerate(lines) if line.strip().startswith(",")), None)
    if header_idx is None:
        raise ValueError("Could not locate the header row in the Ken French CSV")
    table = pd.read_csv(io.StringIO("\n".join(lines[header_idx:])), index_col=0, skipinitialspace=True)
    dates = pd.to_datetime(table.index.astype(str).str.strip(), format="%Y%m%d", errors="coerce")
    table = table.set_axis(dates, axis=0)
    table = table.loc[table.index.notna()].apply(pd.to_numeric, errors="coerce").dropna(how="all")
    return table.set_axis([str(c).strip() for c in table.columns], axis=1)


def _fetch_french_direct(dataset: str) -> pd.DataFrame:
    url = f"{FRENCH_BASE_URL}{dataset}_CSV.zip"

    def download() -> str:
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:  # noqa: S310 (fixed https URL)
            payload = response.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            csv_name = next((n for n in archive.namelist() if n.lower().endswith(".csv")), None)
            if csv_name is None:
                raise ValueError(f"No CSV file inside {url}")
            return archive.read(csv_name).decode("latin-1")

    return _parse_french_csv(_with_retries(download, f"Ken French download ({dataset})"))


def _fetch_french(dataset: str, start: str) -> pd.DataFrame:
    try:
        from pandas_datareader import data as pdr_data

        frame = pdr_data.DataReader(dataset, "famafrench", start=start)[0]
    except Exception as exc:  # pandas-datareader often breaks on new pandas releases
        logger.warning("pandas-datareader failed for %s (%s); downloading CSV directly", dataset, exc)
        frame = _fetch_french_direct(dataset)

    index = frame.index.to_timestamp() if isinstance(frame.index, pd.PeriodIndex) else frame.index
    frame = frame.set_axis(_naive_datetime_index(index), axis=0)
    frame = frame.set_axis([str(c).strip() for c in frame.columns], axis=1)
    frame = frame.mask(frame <= FRENCH_MISSING_SENTINEL)  # sentinel codes -> NaN
    return frame.loc[frame.index >= pd.Timestamp(start)]


def fetch_fama_french(start: str = START_DATE) -> pd.DataFrame:
    """Daily FF5 + Mom + RF in decimal units."""
    ff5 = _fetch_french(FF5_DATASET, start)
    mom = _fetch_french(MOM_DATASET, start)
    mom = mom.rename(columns=lambda c: "Mom" if c.lower().startswith("mom") else c)

    combined = ff5.join(mom[["Mom"]], how="inner")
    required = [*FF_FACTORS, RISK_FREE]
    missing = sorted(set(required) - set(combined.columns))
    if missing:
        raise ValueError(f"Fama-French download is missing columns: {missing}")
    return combined[required].astype(float) / PERCENT


def load_fama_french(start: str = START_DATE, refresh: bool = False, cache_dir: Path = DATA_DIR) -> pd.DataFrame:
    path = _cache_path(cache_dir, "fama_french", start)
    return _load_or_fetch(path, lambda: fetch_fama_french(start), refresh)


# --------------------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------------------
def build_industry_factors(returns: pd.DataFrame, mapping: Mapping[str, str]) -> pd.DataFrame:
    """Industry ETF return minus its parent sector ETF return (pure sub-industry component).

    ETFs (or parents) missing from ``returns`` are skipped with a warning.
    """
    available = {etf: parent for etf, parent in mapping.items() if etf in returns and parent in returns}
    skipped = sorted(set(mapping) - set(available))
    if skipped:
        logger.warning("Industry factors skipped (no data): %s", skipped)
    return pd.DataFrame({etf: returns[etf] - returns[parent] for etf, parent in available.items()})


def build_sector_factors(
    etf_returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    risk_free: pd.Series,
    relative: bool = True,
) -> pd.DataFrame:
    """Sector factor returns.

    ``relative=True`` (default) uses ETF minus SPY: the raw ETF return is ~90% market, so
    entering it next to Mkt-RF creates severe multicollinearity and unstable loadings.
    The SPY-relative spread isolates the pure sector component. ``relative=False`` uses
    ETF excess returns over the risk-free rate.
    """
    base = benchmark_returns if relative else risk_free
    return etf_returns.sub(base, axis=0)


def load_dataset(
    start: str = START_DATE,
    refresh: bool = False,
    cache_dir: Path = DATA_DIR,
    sector_relative: bool = True,
) -> MarketData:
    """Load (or download) and align prices and factors on common trading days."""
    returns = prices_to_returns(load_prices(all_tickers(), start, refresh, cache_dir))
    ff = load_fama_french(start, refresh, cache_dir)

    required_etfs = [*SECTOR_ETFS, BENCHMARK]
    missing_etfs = sorted(set(required_etfs) - set(returns.columns))
    if missing_etfs:
        raise RuntimeError(f"Missing required ETF data: {missing_etfs}")

    common = returns.index.intersection(ff.index)
    if len(common) < 2 * ROLLING_WINDOW:
        logger.warning("Only %d common trading days; need >= %d for a full analysis", len(common), 2 * ROLLING_WINDOW)
    returns, ff = returns.loc[common], ff.loc[common]
    logger.info(
        "Aligned sample %s -> %s (%d days). Note: Ken French data lags ~1-2 months.",
        common.min().date(), common.max().date(), len(common),
    )

    risk_free = ff[RISK_FREE]
    sectors = build_sector_factors(
        returns[list(SECTOR_ETFS)], returns[BENCHMARK], risk_free, relative=sector_relative
    )
    baseline = pd.concat([ff[list(FF_FACTORS)], sectors], axis=1)[list(BASELINE_FACTORS)]

    stocks = [t for t in universe_tickers() if t in returns.columns]
    asset_returns = returns[stocks]
    return MarketData(
        asset_returns=asset_returns,
        asset_excess_returns=asset_returns.sub(risk_free, axis=0),
        baseline_factors=baseline,
        risk_free=risk_free,
        benchmark_returns=returns[BENCHMARK],
        sector_map=sector_map().reindex(stocks),
        industry_factors=build_industry_factors(returns, INDUSTRY_ETFS),
    )
