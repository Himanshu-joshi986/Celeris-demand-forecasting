"""Central configuration: paths and constants used across the pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "student_data"
OUT = ROOT / "outputs"
CLEAN = OUT / "clean"

TRAIN_END = "2026-10"          # last month of history
FC_START, FC_END = "2026-11", "2028-05"
HORIZON = 19

REGIONS = ["North America", "Europe", "Asia Pacific", "India", "Latin America", "Middle East & Africa"]
CHANNELS = ["Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export"]

REGION_MAP = {
    "india": "India", "asia pacific": "Asia Pacific", "apac": "Asia Pacific", "asia-pacific": "Asia Pacific",
    "europe": "Europe", "eu": "Europe", "latin america": "Latin America", "latam": "Latin America",
    "latin-america": "Latin America", "north america": "North America", "n. america": "North America",
    "middle east & africa": "Middle East & Africa", "middle east and africa": "Middle East & Africa",
    "me&a": "Middle East & Africa", "mea": "Middle East & Africa",
}
CHANNEL_MAP = {
    "tier-1 distributor": "Tier-1 Distributor", "tier 1 distributor": "Tier-1 Distributor",
    "t1 distributor": "Tier-1 Distributor", "direct oem": "Direct OEM", "direct-oem": "Direct OEM",
    "oem direct": "Direct OEM", "aftermarket": "Aftermarket", "after-market": "Aftermarket", "export": "Export",
}

# Backtest: rolling origins, each followed by a full 19-month horizon inside the history
BACKTEST_ORIGINS = ["2024-03", "2024-09", "2025-03"]
SEED = 42
