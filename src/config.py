"""Central configuration: investable universe, factor definitions and estimation constants."""
from __future__ import annotations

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
