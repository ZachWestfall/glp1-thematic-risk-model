"""Central configuration: investable universe, factor definitions and estimation constants."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

# --- Paths ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# --- Sample & estimation windows -----------------------------------------------------
START_DATE = "2022-01-01"
TRADING_DAYS_PER_YEAR = 252
ROLLING_WINDOW = 252  # trading days in every rolling estimation window
MIN_OBSERVATIONS = 126  # minimum non-missing returns for an asset regression
RISK_MODEL_REBALANCE_FREQ = 21  # trading days between risk-model re-estimations

# --- Huber robust regression ---------------------------------------------------------
HUBER_EPSILON = 1.35  # 95% Gaussian efficiency
HUBER_ALPHA = 1e-4  # tiny L2 penalty (applied on standardized data)
HUBER_MAX_ITER = 1000

# --- Factor names --------------------------------------------------------------------
FF_FACTORS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")
RISK_FREE = "RF"
SECTOR_ETFS = ("XLV", "XLP", "XLY", "XLI")
BENCHMARK = "SPY"
BASELINE_FACTORS = FF_FACTORS + SECTOR_ETFS
GLP1_RAW = "GLP1_Raw"
GLP1_FACTOR = "GLP1_Ortho"
AUGMENTED_FACTORS = BASELINE_FACTORS + (GLP1_FACTOR,)

BASELINE_MODEL = "Baseline"
AUGMENTED_MODEL = "Augmented"

# --- GLP-1 thematic basket -----------------------------------------------------------
GLP1_LONG = ("LLY", "NVO", "VKTX", "AMGN")
GLP1_SHORT = ("DVA", "FMS", "MDLZ", "PEP", "KHC")

# --- "Trojan Horse" portfolio constraints --------------------------------------------
TROJAN_NEUTRAL_FACTORS = ("Mkt-RF", "XLV", "XLP")
TROJAN_GROSS_LEVERAGE = 2.0  # 100% long / 100% short
TROJAN_MAX_WEIGHT = 0.10  # |w_i| cap per name

# --- Validation suite ------------------------------------------------------------------
VALIDATION_REFIT_EVERY = 5  # factor-loading refit cadence for theme/placebo experiments (speed)
PLACEBO_MATCHED_DEFAULT = 50
PLACEBO_RANDOM_DEFAULT = 20
DOSE_RESPONSE_PORTFOLIOS = 300
DOSE_RESPONSE_NAMES = 20
MOMENTUM_LOOKBACK = 252
MOMENTUM_SKIP = 21
PREREGISTERED_ALPHA = 0.05  # significance level fixed before seeing the patched results


WEIGHTINGS = ("equal", "inverse_vol")
BASELINE_SETS = ("spec", "institutional")
INVERSE_VOL_WINDOW = 63  # trailing days for inverse-volatility basket weights (lagged one day)

# Industry ETF -> parent sector ETF. Industry factor = industry ETF minus its parent, which
# isolates the sub-industry component and limits collinearity with the sector factors.
INDUSTRY_ETFS = MappingProxyType({
    "PPH": "XLV",   # pharmaceuticals
    "XBI": "XLV",   # biotech (equal-weight)
    "IHI": "XLV",   # medical devices
    "IHF": "XLV",   # healthcare providers / managed care
    "PBJ": "XLP",   # food & beverage
    "PEJ": "XLY",   # leisure & entertainment (restaurants)
    "JETS": "XLI",  # airlines
})


@dataclass(frozen=True)
class ThemeConfig:
    """How a thematic factor and its risk models are built (shared by real and placebo themes).

    The defaults reproduce the original (circular) construction; ``patched_config()``
    turns on every root-cause fix.
    """

    window: int = ROLLING_WINDOW
    rebalance_freq: int = RISK_MODEL_REBALANCE_FREQ
    refit_every: int = 1
    dual_neutral: bool = False  # Trojan Horse neutral under Baseline betas as well as Augmented
    weighting: str = "equal"  # basket leg weights: "equal" | "inverse_vol"
    leave_one_out: bool = False  # constituents' exposures estimated on a factor that excludes them
    in_window_ortho: bool = False  # orthogonalize the theme inside every risk-model window (FWL)
    baseline_set: str = "spec"  # "spec" (FF5+Mom+4 sectors) | "institutional" (+ industry factors)

    def __post_init__(self) -> None:
        if self.weighting not in WEIGHTINGS:
            raise ValueError(f"weighting must be one of {WEIGHTINGS}, got {self.weighting!r}")
        if self.baseline_set not in BASELINE_SETS:
            raise ValueError(f"baseline_set must be one of {BASELINE_SETS}, got {self.baseline_set!r}")


def patched_config(**overrides) -> ThemeConfig:
    """ThemeConfig with every circularity fix enabled (overridable)."""
    fixes = {"weighting": "inverse_vol", "leave_one_out": True, "in_window_ortho": True, "dual_neutral": True}
    return ThemeConfig(**{**fixes, **overrides})


CONSTRUCTIONS = ("original", "patched")


def validation_config(construction: str, baseline_set: str, refit_every: int = VALIDATION_REFIT_EVERY) -> ThemeConfig:
    """Config for a validation run: ``construction`` in CONSTRUCTIONS, ``baseline_set`` in BASELINE_SETS."""
    if construction not in CONSTRUCTIONS:
        raise ValueError(f"construction must be one of {CONSTRUCTIONS}, got {construction!r}")
    if construction == "patched":
        return patched_config(refit_every=refit_every, baseline_set=baseline_set)
    return ThemeConfig(refit_every=refit_every, baseline_set=baseline_set)


# --- Curated universe (~50 liquid US-listed names) -----------------------------------
UNIVERSE = MappingProxyType(
    {
        "Pharma & Biotech": (
            "LLY", "NVO", "AMGN", "VKTX", "PFE", "MRK", "ABBV", "BMY", "JNJ", "REGN",
        ),
        "Healthcare Services": ("DVA", "FMS", "UNH", "CVS", "CI", "HUM", "HIMS"),
        "MedTech": ("DXCM", "PODD", "ISRG", "MDT", "ABT", "TNDM", "RMD", "SYK", "BSX"),
        "Consumer Staples": (
            "PEP", "KO", "MDLZ", "KHC", "GIS", "HSY", "CAG", "CPB", "KDP", "MNST", "WMT", "COST",
        ),
        "Restaurants": ("MCD", "CMG", "YUM", "SBUX", "DPZ", "DRI", "WING"),
        "Airlines": ("DAL", "UAL", "AAL", "LUV", "ALK"),
    }
)
