"""Placebo themes: is the real theme's forecast improvement special, or does any basket do it?

Every placebo goes through exactly the same pipeline as the real theme (build basket ->
orthogonalize -> Augmented model -> Trojan Horse -> walk-forward). If arbitrary baskets
produce the same Baseline-vs-Augmented gap, the gap is a property of the method.

* matched placebos preserve the real basket's sector composition per leg and never reuse
  real constituents (controls for "pharma minus staples" industry structure);
* random placebos draw any non-constituent names;
* negative controls are economically unrelated baskets (e.g. airlines vs staples).
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.backtest import evaluate_backtest, walk_forward_backtest
from src.config import ThemeConfig
from src.data_loader import MarketData
from src.experiment import ThemeModels, ThemeSpec, build_theme_models, trojan_constructor
from src.risk_model import RiskModelResult

logger = logging.getLogger(__name__)

NEGATIVE_CONTROLS = (
    ThemeSpec("Airlines vs staples", ("DAL", "UAL", "AAL", "LUV", "ALK"), ("KO", "GIS", "HSY", "CAG", "CPB")),
)
_MAX_DRAW_ATTEMPTS_PER_PLACEBO = 50


@dataclass(frozen=True)
class PlaceboResult:
    table: pd.DataFrame  # one row per theme (kind, legs, biases, gap, DM test)
    real_gap: float
    rank: int  # 1 = real theme beats every reference placebo
    p_value: float  # (1 + #placebos with gap >= real) / (1 + #placebos)
    n_reference: int  # matched placebos (or random ones when none could be drawn)


# --------------------------------------------------------------------------------------
# Drawing placebo baskets
# --------------------------------------------------------------------------------------
def matched_placebo_themes(real: ThemeSpec, sector_map: pd.Series, n: int, seed: int = 0) -> tuple[ThemeSpec, ...]:
    """Unique baskets with the same per-leg sector counts as ``real``, excluding its names."""
    pool = sector_map.drop(labels=[t for t in real.members if t in sector_map.index])
    long_counts = sector_map.reindex(list(real.long_leg)).value_counts()
    short_counts = sector_map.reindex(list(real.short_leg)).value_counts()
    needed = long_counts.add(short_counts, fill_value=0)
    shortfall = needed - pool.value_counts().reindex(needed.index).fillna(0)
    if (shortfall > 0).any():
        raise ValueError(f"Not enough non-constituent names per sector: {shortfall[shortfall > 0].to_dict()}")

    rng = np.random.default_rng(seed)
    seen: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
    placebos: list[ThemeSpec] = []
    for _ in range(n * _MAX_DRAW_ATTEMPTS_PER_PLACEBO):
        if len(placebos) == n:
            break
        chosen: set[str] = set()
        legs = []
        for counts in (long_counts, short_counts):
            leg: list[str] = []
            for sector, k in counts.items():
                candidates = sorted(t for t in pool.index[pool == sector] if t not in chosen)
                picks = [str(t) for t in rng.choice(candidates, int(k), replace=False)]
                chosen.update(picks)
                leg.extend(picks)
            legs.append(tuple(sorted(leg)))
        key = (legs[0], legs[1])
        if key not in seen:
            seen.add(key)
            placebos.append(ThemeSpec(f"Matched placebo {len(placebos) + 1}", legs[0], legs[1]))
    if len(placebos) < n:
        logger.warning("Only %d unique matched placebos could be drawn (asked for %d)", len(placebos), n)
    return tuple(placebos)


def random_placebo_themes(real: ThemeSpec, universe: Sequence[str], n: int, seed: int = 0) -> tuple[ThemeSpec, ...]:
    """Baskets of the same leg sizes drawn from any non-constituent names."""
    pool = sorted(t for t in universe if t not in set(real.members))
    size = len(real.members)
    if len(pool) < size:
        raise ValueError(f"Universe has {len(pool)} non-constituent names; need {size}")
    rng = np.random.default_rng(seed)
    placebos = []
    for k in range(n):
        pick = [str(t) for t in rng.choice(pool, size, replace=False)]
        long_leg, short_leg = tuple(sorted(pick[: len(real.long_leg)])), tuple(sorted(pick[len(real.long_leg):]))
        placebos.append(ThemeSpec(f"Random placebo {k + 1}", long_leg, short_leg))
    return tuple(placebos)


# --------------------------------------------------------------------------------------
# Running experiments
# --------------------------------------------------------------------------------------
def _evaluate(models: ThemeModels, data: MarketData, cfg: ThemeConfig, kind: str) -> dict:
    backtest = walk_forward_backtest(
        data.asset_returns, models.baseline, models.augmented, constructor=trojan_constructor(cfg)
    )
    theme = models.theme
    return {"kind": kind, "theme": theme.name, "long": " ".join(theme.long_leg),
            "short": " ".join(theme.short_leg), **evaluate_backtest(backtest)}


def run_theme_experiment(
    data: MarketData, theme: ThemeSpec, cfg: ThemeConfig, baseline: RiskModelResult | None = None, kind: str = "theme"
) -> dict:
    """Build the theme's models and walk-forward-test its Trojan Horse; returns a scorecard row."""
    return _evaluate(build_theme_models(data, theme, cfg, baseline=baseline), data, cfg, kind)


def placebo_distribution(
    data: MarketData,
    real: ThemeSpec,
    cfg: ThemeConfig,
    n_matched: int,
    n_random: int,
    controls: Sequence[ThemeSpec] = NEGATIVE_CONTROLS,
    seed: int = 0,
    n_jobs: int = 1,
    real_models: ThemeModels | None = None,
) -> PlaceboResult:
    """Rank the real theme's gap within matched placebos (the pre-registered reference set)."""
    models = real_models or build_theme_models(data, real, cfg)
    available = set(data.asset_returns.columns)
    themes = (
        [("matched", t) for t in matched_placebo_themes(real, data.sector_map, n_matched, seed)]
        + [("random", t) for t in random_placebo_themes(real, sorted(available), n_random, seed + 1)]
        + [("control", c) for c in controls if set(c.members) <= available]
    )
    rows = [_evaluate(models, data, cfg, "real")]
    rows += Parallel(n_jobs=n_jobs)(
        delayed(run_theme_experiment)(data, theme, cfg, models.baseline, kind) for kind, theme in themes
    )
    table = pd.DataFrame(rows)

    real_gap = float(table.loc[table["kind"] == "real", "gap"].iloc[0])
    reference = table.loc[table["kind"] == "matched", "gap"]
    if reference.empty:
        reference = table.loc[table["kind"] == "random", "gap"]
    exceed = int((reference >= real_gap).sum())
    return PlaceboResult(
        table=table,
        real_gap=real_gap,
        rank=1 + exceed,
        p_value=(1 + exceed) / (1 + len(reference)),
        n_reference=len(reference),
    )
