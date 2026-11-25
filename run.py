"""One-command pipeline:  python run.py

raw files (student_data/) -> cleaning + data-quality report -> anomaly register + unconstrained demand
-> drivers analysis -> backtest + final forecast -> outputs/ (read by the dashboard).
"""
import sys
import time
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

from src.anomalies import run_anomalies  # noqa: E402
from src.clean import run_cleaning  # noqa: E402
from src.config import OUT  # noqa: E402
from src.drivers import run_drivers  # noqa: E402
from src.forecast import run_models  # noqa: E402
from src.models import log  # noqa: E402


def main(skip_models=False):
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    log("1/4 Cleaning")
    c = run_cleaning()
    log(f"    {len(c['train']):,} clean rows; {len(c['issues'])} issue types logged")
    log("2/4 Anomalies & unconstrained demand")
    hist, prof, reg = run_anomalies(c)
    log(f"    register: {len(reg):,} entries; {prof.lost_account.sum()} lost accounts")
    log("3/4 Drivers (macro lead/lag, EV shift)")
    run_drivers(hist, c["macro"])
    if skip_models:
        return
    log("4/4 Backtest + final forecast")
    out, bt, meta = run_models(hist, prof, c["sku"], c["test"], c["macro"], c["events"])
    log(f"    backtest WAPE final={meta['final_wape']:.3f} vs seasonal-naive={meta['baseline_wape']:.3f}")
    log(f"    submission rows: {len(out):,} -> outputs/submission.csv")
    log(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main(skip_models="--skip-models" in sys.argv)
