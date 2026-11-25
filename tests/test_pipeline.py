"""Tests: unit tests for cleaning helpers + contract tests on pipeline outputs.

Run:  python -m pytest -q        (after `python run.py`)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clean import build_customer_map, norm_sku, parse_month  # noqa: E402
from src.config import OUT, REGIONS, CHANNELS, DATA  # noqa: E402


# ---------------------------------------------------------------- unit tests
@pytest.mark.parametrize("raw,exp", [("2024/02", "2024-02"), ("Apr 2024", "2024-04"), ("Mar-2025", "2025-03"),
                                     ("2022-03-01", "2022-03"), ("01-2022", "2022-01"), ("2026-10", "2026-10")])
def test_parse_month(raw, exp):
    assert parse_month(raw) == exp


@pytest.mark.parametrize("raw,exp", [("thm-007", "THM-007"), ("BSS032", "BSS-032"), ("CSS-31", "CSS-031"),
                                     (" BSS-002", "BSS-002"), ("PMP_001", "PMP-001")])
def test_norm_sku(raw, exp):
    assert norm_sku(raw) == exp


def test_customer_map_fuzzy():
    names = pd.Series(["Vantara Auto"] * 1500 + ["Apex Tier One"] * 1500 + ["Vantara Auo", "APEX TIER ONE",
                                                                             "Apex Tier One Inc.", "Vantara  Auto"])
    m = build_customer_map(names)
    assert m["Vantara Auo"] == "Vantara Auto" and m["APEX TIER ONE"] == "Apex Tier One"
    assert m["Apex Tier One Inc."] == "Apex Tier One" and m["Vantara  Auto"] == "Vantara Auto"


# ---------------------------------------------------------------- output contracts
needs_outputs = pytest.mark.skipif(not (OUT / "history.parquet").exists(), reason="run `python run.py` first")


@pytest.fixture(scope="module")
def clean():
    return pd.read_parquet(OUT / "clean" / "train_clean.parquet")


@needs_outputs
def test_one_row_per_key(clean):
    assert not clean.duplicated(["Date", "SKU_ID", "Region"]).any()


@needs_outputs
def test_labels_canonical(clean):
    assert set(clean.Region) <= set(REGIONS)
    assert set(clean.Sales_Channel) <= set(CHANNELS)
    assert clean.Customer_Name.nunique() == 12
    sku = pd.read_csv(OUT / "clean" / "sku_master_clean.csv")
    assert set(clean.SKU_ID) <= set(sku.SKU_ID)


@needs_outputs
def test_dates_valid(clean):
    assert clean.Date.str.fullmatch(r"\d{4}-\d{2}").all()
    assert clean.Date.between("2019-01", "2026-10").all()
    assert (clean.Year == clean.Date.str[:4].astype(int)).all()


@needs_outputs
def test_numbers_reconcile(clean):
    c = clean.dropna(subset=["Units_Sold"])
    assert (c.Units_Sold >= 0).all()
    assert np.allclose(c.Revenue_USD, c.Units_Sold * c.Unit_Price_USD, atol=0.02)
    # rule 4: one price per SKU-month (surcharge-aware), small rounding tolerance
    p = clean[clean.Unit_Price_USD > 0].groupby(["SKU_ID", "Date"]).Unit_Price_USD.agg(lambda x: x.max() / x.min())
    assert (p > 1.01).mean() < 0.005


@needs_outputs
def test_family_bu_unique():
    sku = pd.read_csv(OUT / "clean" / "sku_master_clean.csv")
    assert (sku.groupby("Product_Family").Business_Unit.nunique() == 1).all()


@needs_outputs
def test_missing_not_zero():
    h = pd.read_parquet(OUT / "history.parquet")
    erp = h[(h.Region == "Latin America") & h.Date.between("2023-03", "2023-05")]
    assert erp.demand.isna().sum() > 100          # not silently zero-filled


@needs_outputs
def test_unconstrained_ge_shipped_in_stockouts():
    h = pd.read_parquet(OUT / "history.parquet")
    s = h[h.stockout_listed]
    assert (s.demand >= s.shipped.fillna(0)).mean() > 0.95


@needs_outputs
def test_dq_report_machine_readable():
    rep = json.loads((OUT / "dq_report.json").read_text())
    assert {"before", "after", "issues"} <= set(rep)
    assert all({"file", "issue", "rows_affected", "action"} <= set(i) for i in rep["issues"])


@needs_outputs
def test_anomaly_register():
    r = pd.read_csv(OUT / "anomaly_register.csv", low_memory=False)
    assert {"type", "category", "reason", "action"} <= set(r.columns)
    assert r.category.str.contains("Data error").any() and r.category.str.contains("Real event").any()


# ---------------------------------------------------------------- submission
subm = pytest.mark.skipif(not (OUT / "submission.csv").exists(), reason="run `python run.py` first")


@subm
def test_submission_format():
    s = pd.read_csv(OUT / "submission.csv")
    t = pd.read_csv(DATA / "test.csv")
    assert list(s.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
    assert len(s) == len(t)
    assert s.merge(t, on=["Date", "SKU_ID", "Region"]).shape[0] == len(t)
    assert s.Units_Sold_Forecast.notna().all() and (s.Units_Sold_Forecast >= 0).all()
    assert pd.api.types.is_integer_dtype(s.Units_Sold_Forecast)


@subm
def test_lifecycle_rules():
    s = pd.read_csv(OUT / "submission.csv")
    sku = pd.read_csv(OUT / "clean" / "sku_master_clean.csv", dtype=str)
    m = s.merge(sku[["SKU_ID", "EOL_Date", "Launch_Date"]], on="SKU_ID")
    assert (m[m.EOL_Date.notna() & (m.Date > m.EOL_Date)].Units_Sold_Forecast == 0).all()
    assert (m[m.Date < m.Launch_Date].Units_Sold_Forecast == 0).all()
    launches = sku[sku.Lifecycle_Status == "Planned Launch"].SKU_ID
    assert m[m.SKU_ID.isin(launches)].Units_Sold_Forecast.sum() > 0      # new launches get volume


@subm
def test_quantiles_ordered_and_coherent():
    f = pd.read_parquet(OUT / "forecast.parquet")
    assert (f.P10 <= f.P50 + 1e-6).all() and (f.P50 <= f.P90 + 1e-6).all() and (f.P10 >= 0).all()
    # bottom-up: family totals equal the sum of their SKU-region forecasts
    tot = f.P50.sum()
    assert abs(f.groupby("Product_Family").P50.sum().sum() - tot) < 1e-6 * tot
    assert abs(f.groupby(["Region", "Date"]).P50.sum().sum() - tot) < 1e-6 * tot


@subm
def test_forecast_plausible_level():
    f = pd.read_parquet(OUT / "forecast.parquet")
    h = pd.read_parquet(OUT / "history.parquet")
    hist_month = h[h.Date >= "2025-11"].groupby("Date").demand.sum().mean()
    fc_month = f.groupby("Date").P50.sum().mean()
    assert 0.7 < fc_month / hist_month < 1.3


# ---------------------------------------------------------------- dashboard smoke tests
@pytest.mark.parametrize("filters", [{}, {1: ["PMP-020"]}, {2: ["Latin America"]}, {0: ["Hydraulic Systems"]}],
                         ids=["no-filter", "new-launch-no-history", "one-region", "one-family"])
def test_dashboard_renders(filters):
    """Every view renders without an exception or warning, including a SKU with no history."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=300)
    at.run()
    for idx, value in filters.items():
        at.sidebar.multiselect[idx].set_value(value).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.warning, [w.value for w in at.warning]
    assert len(at.tabs) == 12
