"""Workstream 1 - Cleaning.

Turns the raw ERP extract and reference files into clean, typed tables and logs every
change in two places:
  * DQLog.issues    - one line per issue type (for the data-quality report / Data health view)
  * DQLog.row_fixes - one line per changed row (feeds the anomaly register)
"""
from __future__ import annotations

import difflib
import json
import re

import numpy as np
import pandas as pd

from .config import CHANNEL_MAP, CLEAN, DATA, OUT, REGION_MAP, REGIONS, TRAIN_END


# ----------------------------------------------------------------------------------------
class DQLog:
    def __init__(self):
        self.issues: list[dict] = []
        self.row_fixes: list[pd.DataFrame] = []

    def add(self, file, issue, rows, action, category="Error", example=""):
        self.issues.append(dict(file=file, issue=issue, rows_affected=int(rows), action=action,
                                category=category, example=str(example)[:160]))

    def rows(self, df, issue, field, before, after, action, category="Error"):
        if len(df) == 0:
            return
        cols = [c for c in ["Record_ID", "Date", "SKU_ID", "Region", "Customer_Name"] if c in df.columns]
        r = df[cols].copy()
        r["issue"], r["field"], r["action"], r["category"] = issue, field, action, category
        tostr = lambda v: [None if (x is None or (isinstance(x, float) and np.isnan(x))) else str(x)
                           for x in np.asarray(v, dtype=object)]
        r["value_before"] = tostr(before)
        r["value_after"] = tostr(after)
        self.row_fixes.append(r)


# ----------------------------------------------------------------------------------------
_DATE_FORMATS = ("%Y-%m", "%Y/%m", "%b %Y", "%b-%Y", "%m-%Y", "%Y-%m-%d", "%m/%Y", "%B %Y")


def parse_month(s) -> str | None:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return None
    s = str(s).strip()
    for f in _DATE_FORMATS:
        try:
            return pd.to_datetime(s, format=f).strftime("%Y-%m")
        except (ValueError, TypeError):
            continue
    return None


def norm_sku(s) -> str | None:
    m = re.match(r"^\s*([A-Za-z]{3})[\s_\-]*(\d+)\s*$", str(s))
    return f"{m.group(1).upper()}-{int(m.group(2)):03d}" if m else None


def _squash(s: str) -> str:
    s = re.sub(r"\s+", " ", str(s).strip())
    s = re.sub(r"\s+inc\.?$", "", s, flags=re.I)
    return s.lower().replace(" ", "")


def build_customer_map(names: pd.Series) -> dict:
    """Canonical customers = frequent spellings; everything else maps to its closest canonical."""
    vc = names.dropna().value_counts()
    canon = [n for n, c in vc.items() if c >= 1000]
    keys = {_squash(c): c for c in canon}
    out = {}
    for n in vc.index:
        k = _squash(n)
        if k in keys:
            out[n] = keys[k]
        else:
            best = difflib.get_close_matches(k, list(keys), n=1, cutoff=0.75)
            out[n] = keys[best[0]] if best else None
    return out


# ----------------------------------------------------------------------------------------
def load_raw():
    rd = lambda f: pd.read_csv(DATA / f, dtype=str)
    return dict(train=rd("train.csv"), test=rd("test.csv"), sku=rd("sku_master.csv"),
                macro=rd("macro_indicators.csv"), events=rd("events_calendar.csv"),
                stock=rd("inventory_stockouts.csv"))


# ----------------------------------------------------------------------------------------
def clean_sku_master(sku: pd.DataFrame, log: DQLog) -> pd.DataFrame:
    s = sku.copy()
    s["SKU_ID"] = s.SKU_ID.map(norm_sku)
    # Rule: each family belongs to exactly one BU -> majority BU per family is the truth
    fam_bu = s.groupby("Product_Family").Business_Unit.agg(lambda x: x.value_counts().index[0])
    bad = s.Business_Unit != s.Product_Family.map(fam_bu)
    if bad.any():
        log.add("sku_master.csv", "Business_Unit contradicts family->BU rule", bad.sum(),
                "Set BU to the family's BU (transactions agree)", example=s.loc[bad, "SKU_ID"].tolist())
        log.rows(s[bad], "Master BU contradicts family", "Business_Unit", s.loc[bad, "Business_Unit"],
                 s.loc[bad, "Product_Family"].map(fam_bu), "Corrected in master")
        s.loc[bad, "Business_Unit"] = s.loc[bad, "Product_Family"].map(fam_bu)
    return s


def clean_train(tr: pd.DataFrame, sku: pd.DataFrame, log: DQLog) -> pd.DataFrame:
    F = "train.csv"
    t = tr.copy()
    n0 = len(t)
    log.add(F, "Raw rows", n0, "Profiled", category="Info")

    # 1. Duplicate loads (rule 2): keep the latest Load_Timestamp per Record_ID
    t["Load_TS"] = pd.to_datetime(t.Load_Timestamp, errors="coerce")
    exact = t.duplicated().sum()
    dup = t.Record_ID.duplicated(keep=False)
    t = t.sort_values("Load_TS").drop_duplicates("Record_ID", keep="last")
    log.add(F, "Duplicate Record_ID (row loaded twice)", n0 - len(t),
            f"Kept latest Load_Timestamp ({exact} were exact copies)", example=f"{dup.sum()} rows involved")

    # 2. Dates (rule 1: Date is authoritative). Parse mixed formats, then repair impossible years.
    raw_date = t.Date.copy()
    t["Date"] = t.Date.map(parse_month)
    fmt = ~raw_date.str.fullmatch(r"\d{4}-\d{2}", na=False)
    log.add(F, "Non-standard Date format", fmt.sum(), "Parsed to YYYY-MM",
            example=raw_date[fmt].value_counts().index[:6].tolist())
    load_month = (t.Load_TS.dt.to_period("M") - 1).astype(str)
    bad_year = t.Date.isna() | (t.Date > TRAIN_END) | (t.Date < "2019-01")
    if bad_year.any():
        log.rows(t[bad_year], "Impossible date (digit transposition, e.g. 2062)", "Date",
                 raw_date[bad_year], load_month[bad_year], "Date set to load month - 1 (ERP loads 1 month later)")
        log.add(F, "Impossible Date year (e.g. 2062 for 2026)", bad_year.sum(),
                "Repaired from Load_Timestamp (always exactly 1 month after Date)",
                example=raw_date[bad_year].unique()[:5].tolist())
        t.loc[bad_year, "Date"] = load_month[bad_year]
    disagree_load = (t.Date != load_month).sum()
    log.add(F, "Date vs Load_Timestamp-1 disagreement after cleaning", disagree_load, "Checked (should be 0)",
            category="Check")
    ym_bad = (t.Year != t.Date.str[:4]) | (pd.to_numeric(t.Month, errors="coerce") != t.Date.str[5:].astype(int))
    log.add(F, "Year/Month disagree with Date", ym_bad.sum(), "Recomputed Year/Month from Date")
    t["Year"] = t.Date.str[:4].astype(int)
    t["Month"] = t.Date.str[5:].astype(int)

    # 3. SKU ids
    raw_sku = t.SKU_ID.copy()
    t["SKU_ID"] = t.SKU_ID.map(norm_sku)
    ch = raw_sku != t.SKU_ID
    log.add(F, "Inconsistent SKU_ID format (case, spaces, _ , missing dash/zeros)", ch.sum(),
            "Normalised to FAM-NNN", example=raw_sku[ch].unique()[:6].tolist())
    unknown = ~t.SKU_ID.isin(sku.SKU_ID)
    log.add(F, "SKU not in master", unknown.sum(), "Dropped" if unknown.any() else "None found", category="Check")
    t = t[~unknown]

    # 4. Reference attributes from master (fills nulls, removes contradictions)
    m = sku.set_index("SKU_ID")
    for col in ["Product_Family", "Business_Unit", "SKU_Description"]:
        nulls = t[col].isna().sum()
        diff = (t[col].notna() & (t[col] != t.SKU_ID.map(m[col]))).sum()
        log.add(F, f"{col} missing / inconsistent with master", nulls + diff,
                f"Filled from sku_master ({nulls} missing, {diff} different)")
        t[col] = t.SKU_ID.map(m[col])

    # 5. Labels
    raw_ch = t.Sales_Channel.copy()
    t["Sales_Channel"] = t.Sales_Channel.str.strip().str.lower().map(CHANNEL_MAP)
    log.add(F, "Sales_Channel label variants", (raw_ch != t.Sales_Channel).sum(), "Mapped to 4 canonical channels",
            example=raw_ch[raw_ch != t.Sales_Channel].unique()[:6].tolist())
    cmap = build_customer_map(t.Customer_Name)
    raw_c = t.Customer_Name.copy()
    t["Customer_Name"] = t.Customer_Name.map(cmap)
    log.add(F, "Customer_Name variants (case, spacing, 'Inc.', typos)", (raw_c != t.Customer_Name).sum(),
            f"Fuzzy-matched {len(cmap)} spellings to {len(set(cmap.values()))} customers",
            example=raw_c[raw_c != t.Customer_Name].unique()[:6].tolist())
    raw_r = t.Region.copy()
    t["Region"] = t.Region.str.strip().str.lower().map(REGION_MAP)
    log.add(F, "Region label variants", (raw_r.notna() & (raw_r != t.Region)).sum(), "Mapped to 6 regions",
            example=raw_r[raw_r.notna() & (raw_r != t.Region)].unique()[:6].tolist())

    # 6. Missing Region: recover from (SKU, Customer, Channel) history + the region still free that month
    t = _recover_region(t, log)

    # 7. Numbers
    t = _fix_numbers(t, log)

    # 8. One row per Date-SKU-Region
    k = ["Date", "SKU_ID", "Region"]
    dk = t.duplicated(k, keep=False)
    if dk.any():
        log.add(F, "Multiple rows per Date-SKU-Region after cleaning", dk.sum(), "Kept latest Load_Timestamp")
        t = t.sort_values("Load_TS").drop_duplicates(k, keep="last")
    log.add(F, "Clean rows", len(t), "One row per Date-SKU-Region", category="Info")
    return t.sort_values(k).reset_index(drop=True)


def _recover_region(t: pd.DataFrame, log: DQLog) -> pd.DataFrame:
    miss = t.Region.isna()
    n = miss.sum()
    if n == 0:
        return t
    known = t[~miss]
    combos = known.groupby(["SKU_ID", "Customer_Name", "Sales_Channel"]).Region.agg(set)
    used = known.groupby(["Date", "SKU_ID"]).Region.agg(set)
    fixed = []
    for idx, r in t[miss].iterrows():
        cand = combos.get((r.SKU_ID, r.Customer_Name, r.Sales_Channel), set()) - used.get((r.Date, r.SKU_ID), set())
        if len(cand) == 1:
            fixed.append((idx, next(iter(cand))))
    for idx, reg in fixed:
        t.at[idx, "Region"] = reg
    rec = t.loc[[i for i, _ in fixed]]
    log.rows(rec, "Missing Region", "Region", [None] * len(rec), rec.Region,
             "Recovered: only free region for that SKU+customer+channel in that month")
    still = t.Region.isna()
    log.add("train.csv", "Missing Region", n,
            f"Recovered {len(fixed)} from SKU+Customer+Channel; dropped {still.sum()} unresolvable")
    return t[~still]


def _fix_numbers(t: pd.DataFrame, log: DQLog) -> pd.DataFrame:
    F = "train.csv"
    for c in ["Units_Sold", "Unit_Price_USD", "Revenue_USD"]:
        raw = t[c]
        t[c] = pd.to_numeric(raw, errors="coerce")
        bad = raw.notna() & t[c].isna()
        if bad.any():
            log.add(F, f"Non-numeric {c}", bad.sum(), "Set to missing then repaired below",
                    example=raw[bad].unique()[:5].tolist())
    t["Units_raw"], t["Price_raw"], t["Revenue_raw"] = t.Units_Sold, t.Unit_Price_USD, t.Revenue_USD

    # --- Prices. Rule 4: one USD price per SKU per year (plus calendar surcharges) ---
    yr = t.Date.str[:4]
    pos = t.Unit_Price_USD > 0
    # Reference = median price of the same SKU in the same month across regions (errors are rare,
    # so the median is the list price incl. surcharges such as the 6% in Jul-Dec 2022).
    # Fallback for thin SKU-months: yearly base price x calendar surcharge (6% Jul-Dec 2022, events EV-027)
    sf = np.where(t.Date.between("2022-07", "2022-12"), 1.06, 1.0)
    base = (t.Unit_Price_USD / sf)[pos].groupby([t.SKU_ID[pos], yr[pos]]).median()
    sm_all = t[pos].groupby(["SKU_ID", "Date"]).Unit_Price_USD.agg(["median", "size"])
    key_sm = pd.Series(list(zip(t.SKU_ID, t.Date)), index=t.index)
    ref = key_sm.map(sm_all["median"].where(sm_all["size"] >= 3))
    t["_sy"] = ref.fillna(pd.Series(list(zip(t.SKU_ID, yr)), index=t.index).map(base) * sf)
    r = t.Unit_Price_USD / t._sy
    ok = r.between(0.97, 1.03)
    sm_med = t[ok].groupby(["SKU_ID", "Date"]).Unit_Price_USD.median()
    exp = key_sm.map(sm_med).fillna(t._sy)
    p = t.Unit_Price_USD.copy()
    cents = r.between(85, 125)
    x10 = r.between(8.5, 12.5)
    eur = (t.Region == "Europe") & r.between(0.84, 0.92)
    zero = (p.isna() | (p <= 0)) & (t.Units_Sold.fillna(0) != 0)
    other = ~(ok | cents | x10 | eur | zero) & p.notna() & (p > 0)
    p[cents] = p[cents] / 100
    p[x10] = p[x10] / 10
    p[eur | zero | other] = exp[eur | zero | other]
    for mask, name, action in [
        (cents, "Price recorded in cents (x100)", "Divided by 100"),
        (x10, "Price shifted by a factor of 10", "Divided by 10"),
        (eur, "Europe price recorded in EUR (x0.89), Jan-Mar 2022", "Replaced by USD list price"),
        (zero, "Price zero/missing on a non-zero sale", "Filled with SKU-month list price"),
        (other, "Price off list by unexplained factor", "Replaced by SKU-month list price"),
    ]:
        log.add(F, name, mask.sum(), action, example=t.loc[mask, "Unit_Price_USD"].head(3).tolist())
        log.rows(t[mask], name, "Unit_Price_USD", t.loc[mask, "Unit_Price_USD"], p[mask].round(2), action)
    t["Unit_Price_USD"] = p.round(2)

    # --- Units ---
    u = t.Units_Sold.copy()
    neg = u < 0
    log.add(F, "Negative Units_Sold (sign error: |value| matches normal order size, revenue also negative)",
            neg.sum(), "Absolute value taken")
    log.rows(t[neg], "Negative units (sign error)", "Units_Sold", u[neg], -u[neg], "abs()")
    u[neg] = -u[neg]
    rev = t.Revenue_USD.abs()
    rr = rev / (u * t.Unit_Price_USD)
    # Units x10 / x100: revenue (with the correct price) says the true quantity is 10x/100x smaller
    u10 = rr.between(0.09, 0.11)
    u100 = rr.between(0.009, 0.011) & ~cents
    for mask, f, name in [(u10, 10, "Units_Sold inflated x10 (revenue/price disagree)"),
                          (u100, 100, "Units_Sold inflated x100 (revenue/price disagree)")]:
        newu = (u[mask] / f).round()
        log.add(F, name, mask.sum(), f"Divided by {f} (confirmed by revenue)")
        log.rows(t[mask], name, "Units_Sold", u[mask], newu, f"/{f}")
        u[mask] = newu
    # Missing units: recover from revenue / price when that gives (almost) an integer
    miss = u.isna()
    cand = (rev / t.Unit_Price_USD)
    rec = miss & cand.notna() & ((cand - cand.round()).abs() < 0.05)
    log.add(F, "Missing Units_Sold", miss.sum(),
            f"Recovered {rec.sum()} as Revenue/Price; {(miss & ~rec).sum()} left missing (missing != zero)")
    log.rows(t[rec], "Missing units recovered from revenue", "Units_Sold", [None] * rec.sum(), cand[rec].round(),
             "Revenue / Price")
    u[rec] = cand[rec].round()
    t["Units_Sold"] = u
    t["units_missing"] = u.isna()

    # --- Revenue = units x price ---
    newrev = (u * t.Unit_Price_USD).round(2)
    mism = rev.notna() & newrev.notna() & ((rev - newrev).abs() > 0.01 * newrev.abs() + 1)
    log.add(F, "Revenue_USD != Units x Price (after fixing units/price)", mism.sum(),
            "Recomputed (incl. x10 revenue errors)",
            example=(rev[mism] / newrev[mism]).round(2).value_counts().index[:5].tolist())
    log.rows(t[mism], "Revenue does not reconcile", "Revenue_USD", rev[mism], newrev[mism], "Units x Price")
    log.add(F, "Missing Revenue_USD", t.Revenue_raw.isna().sum(), "Recomputed as Units x Price")
    t["Revenue_USD"] = newrev
    return t.drop(columns=["_sy"])


# ----------------------------------------------------------------------------------------
def clean_macro(macro: pd.DataFrame, log: DQLog) -> pd.DataFrame:
    F = "macro_indicators.csv"
    m = macro.copy()
    m["Date"] = m.Date.map(parse_month)
    d = m.Date.duplicated(keep="last").sum()
    m = m.drop_duplicates("Date", keep="last").sort_values("Date").reset_index(drop=True)
    log.add(F, "Duplicate month", d, "Kept last")
    cols = [c for c in m.columns if c not in ("Date", "Year", "Month")]
    for c in cols:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    # Auto production YoY: early rows stored as a fraction (-0.015) instead of percent (-1.5)
    a = m.Auto_Production_YoY_Pct
    frac = (m.Date < "2020-01") & (a.abs() < 1)
    log.add(F, "Auto_Production_YoY_Pct stored as fraction, not percent (2019)", frac.sum(), "Multiplied by 100")
    m.loc[frac, "Auto_Production_YoY_Pct"] = a[frac] * 100
    # Decimal-shift spikes: value ~10x away from neighbours
    for c in cols:
        s = m[c]
        nb = s.rolling(5, center=True, min_periods=3).median()
        ratio = s / nb
        bad = (ratio < 0.2) | (ratio > 5)
        bad &= nb.abs() > 5        # ratios are meaningless for growth rates near 0
        if bad.any():
            log.add(F, f"{c}: decimal-shift error", bad.sum(), "x10 / /10 to match neighbours",
                    example=m.loc[bad, ["Date", c]].values.tolist())
            fac = np.where(ratio[bad] < 1, 10.0, 0.1)
            m.loc[bad, c] = s[bad] * fac
    n = m[cols].isna().sum().sum()
    m[cols] = m[cols].interpolate(limit_direction="both")
    log.add(F, "Missing indicator values", n, "Linear interpolation")
    m["Year"] = m.Date.str[:4].astype(int)
    m["Month"] = m.Date.str[5:].astype(int)
    return m


def clean_events(ev: pd.DataFrame, log: DQLog) -> pd.DataFrame:
    e = ev.copy()
    e["start_month"] = e.Start_Date.map(parse_month)
    e["end_month"] = e.End_Date.map(parse_month)
    e["Start_Date_parsed"] = pd.to_datetime(e.Start_Date, errors="coerce")
    e["End_Date_parsed"] = pd.to_datetime(e.End_Date, errors="coerce")
    log.add("events_calendar.csv", "Mixed date precision (month vs day)", e.Start_Date.str.len().ne(7).sum(),
            "Parsed both; month-level start/end added", category="Info")
    log.add("events_calendar.csv", "Open-ended events (no End_Date)", e.End_Date.isna().sum(),
            "Treated as permanent from start", category="Info")
    return e


def clean_stockouts(so: pd.DataFrame, valid_skus, log: DQLog) -> pd.DataFrame:
    F = "inventory_stockouts.csv"
    s = so.copy()
    s["Date"] = s.Date.map(parse_month)
    s["SKU_ID"] = s.SKU_ID.map(norm_sku)
    s["Region"] = s.Region.str.strip().str.lower().map(REGION_MAP)
    for c in ["Requested_Units", "Carried_In_Units", "Shipped_Units", "Backordered_Units", "Lost_Units",
              "Fill_Rate_Pct", "Stockout_Days"]:
        s[c] = pd.to_numeric(s[c], errors="coerce")
    d = s.duplicated(["Date", "SKU_ID", "Region"]).sum()
    s = s.drop_duplicates(["Date", "SKU_ID", "Region"], keep="last")
    log.add(F, "Duplicate Date-SKU-Region", d, "Kept last")
    bal = s.Requested_Units + s.Carried_In_Units - s.Shipped_Units - s.Backordered_Units - s.Lost_Units
    log.add(F, "Unit balance does not close (Req+Carry-Ship-Backorder-Lost)", (bal.abs() > 0).sum(), "Checked",
            category="Check")
    log.add(F, "Stockout file incomplete (per spec)", 0,
            "Unlisted stockout months detected in anomaly step", category="Info")
    return s[s.SKU_ID.isin(valid_skus)].reset_index(drop=True)


# ----------------------------------------------------------------------------------------
def master_vs_transactions(t: pd.DataFrame, sku: pd.DataFrame, log: DQLog) -> pd.DataFrame:
    """Expert: reference data that contradicts the transactions (lifecycle dates)."""
    s = sku.copy()
    first = t[t.Units_Sold > 0].groupby("SKU_ID").Date.min()
    last = t[t.Units_Sold > 0].groupby("SKU_ID").Date.max()
    early = s.SKU_ID.map(first) < s.Launch_Date
    if early.any():
        log.add("sku_master.csv", "Sales before master Launch_Date (master wrong)", early.sum(),
                "Launch_Date moved to first sale month",
                example=list(zip(s.SKU_ID[early], s.Launch_Date[early], s.SKU_ID[early].map(first))))
        log.rows(s[early], "Master Launch_Date later than first sale", "Launch_Date", s.Launch_Date[early],
                 s.SKU_ID[early].map(first), "Master corrected")
        s.loc[early, "Launch_Date"] = s.SKU_ID[early].map(first)
    late = s.EOL_Date.notna() & (s.SKU_ID.map(last) > s.EOL_Date)
    log.add("sku_master.csv", "Sales after EOL_Date", late.sum(), "Checked", category="Check")
    st = s.Lifecycle_Status
    incons = ((st == "Discontinued") & s.EOL_Date.isna()) | ((st == "Planned Launch") & (s.Launch_Date <= TRAIN_END))
    log.add("sku_master.csv", "Lifecycle_Status inconsistent with dates", incons.sum(), "Checked", category="Check")
    return s


def write_dq_report(log: DQLog, before: dict, after: dict):
    issues = pd.DataFrame(log.issues)
    issues.to_csv(OUT / "dq_issues.csv", index=False)
    rep = dict(before=before, after=after, issues=log.issues)
    (OUT / "dq_report.json").write_text(json.dumps(rep, indent=2, default=str))
    fixes = pd.concat(log.row_fixes, ignore_index=True) if log.row_fixes else pd.DataFrame()
    return issues, fixes


def profile(df: pd.DataFrame) -> dict:
    return dict(rows=int(len(df)), columns=int(df.shape[1]), nulls=int(df.isna().sum().sum()),
                null_by_col={k: int(v) for k, v in df.isna().sum().items() if v})


def run_cleaning():
    CLEAN.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    log = DQLog()
    before = {k: profile(v) for k, v in raw.items()}
    before["train"]["distinct"] = {c: int(raw["train"][c].nunique()) for c in
                                   ["SKU_ID", "Region", "Sales_Channel", "Customer_Name", "Date"]}
    sku = clean_sku_master(raw["sku"], log)
    train = clean_train(raw["train"], sku, log)
    sku = master_vs_transactions(train, sku, log)
    macro = clean_macro(raw["macro"], log)
    events = clean_events(raw["events"], log)
    stock = clean_stockouts(raw["stock"], set(sku.SKU_ID), log)
    test = raw["test"].copy()
    test["Year"], test["Month"] = test.Year.astype(int), test.Month.astype(int)
    assert set(test.Region) <= set(REGIONS)
    after = dict(train=profile(train), macro=profile(macro), sku=profile(sku), stock=profile(stock))
    after["train"]["distinct"] = {c: int(train[c].nunique()) for c in
                                  ["SKU_ID", "Region", "Sales_Channel", "Customer_Name", "Date"]}
    issues, fixes = write_dq_report(log, before, after)

    train.to_parquet(CLEAN / "train_clean.parquet", index=False)
    sku.to_csv(CLEAN / "sku_master_clean.csv", index=False)
    macro.to_csv(CLEAN / "macro_clean.csv", index=False)
    events.to_csv(CLEAN / "events_clean.csv", index=False)
    stock.to_csv(CLEAN / "stockouts_clean.csv", index=False)
    test.to_csv(CLEAN / "test_keys.csv", index=False)
    fixes.to_parquet(CLEAN / "row_fixes.parquet", index=False)
    return dict(train=train, sku=sku, macro=macro, events=events, stock=stock, test=test, issues=issues,
                fixes=fixes)
