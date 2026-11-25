"""Workstream 2 - Anomalies and unconstrained demand.

Builds the monthly panel (one row per Date-SKU-Region, gaps kept as *missing*, never zero),
estimates unconstrained demand, and writes the anomaly register that separates
data errors (fixed in cleaning) from real business events (modelled or excluded).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import OUT, TRAIN_END


def month_range(a, b):
    return pd.period_range(a, b, freq="M").strftime("%Y-%m").tolist()


def mdiff(a, b):
    """Months from b to a (a - b), vectorised for YYYY-MM strings."""
    a = pd.PeriodIndex(pd.Series(a).astype(str), freq="M").asi8
    b = pd.PeriodIndex(pd.Series(b).astype(str), freq="M").asi8
    return a - b


# ----------------------------------------------------------------------------------------
def build_panel(train: pd.DataFrame, sku: pd.DataFrame, stock: pd.DataFrame) -> pd.DataFrame:
    key = ["SKU_ID", "Region"]
    first = train.groupby(key).Date.min().rename("start")
    st = stock.groupby(key).Date.min().rename("st_start")
    span = pd.concat([first, st], axis=1)
    span["start"] = span.start.fillna(span.st_start).where(
        span.st_start.isna() | (span.start.fillna("9999") <= span.st_start.fillna("9999")), span.st_start)
    eol = sku.set_index("SKU_ID").EOL_Date
    rows = []
    for (s, r), row in span.iterrows():
        end = TRAIN_END
        e = eol.get(s)
        if isinstance(e, str) and e < end:
            end = e
        for d in month_range(row.start, end):
            rows.append((d, s, r))
    g = pd.DataFrame(rows, columns=["Date", "SKU_ID", "Region"])
    cols = ["Date", "SKU_ID", "Region", "Customer_Name", "Sales_Channel", "Units_Sold", "Unit_Price_USD",
            "Revenue_USD", "units_missing"]
    p = g.merge(train[cols], on=["Date", "SKU_ID", "Region"], how="left")
    p["row_present"] = p.Customer_Name.notna()
    p = p.sort_values(key + ["Date"]).reset_index(drop=True)
    p[["Customer_Name", "Sales_Channel"]] = p.groupby(key)[["Customer_Name", "Sales_Channel"]].ffill()
    p[["Customer_Name", "Sales_Channel"]] = p.groupby(key)[["Customer_Name", "Sales_Channel"]].bfill()
    m = sku.set_index("SKU_ID")
    for c in ["Product_Family", "Business_Unit", "Powertrain_Application", "Size_Class"]:
        p[c] = p.SKU_ID.map(m[c])
    p["shipped"] = p.Units_Sold            # NaN = no row or units unknown (missing != zero, rule 3)
    p["missing_reason"] = np.where(~p.row_present, "no row in extract",
                                   np.where(p.units_missing.fillna(False).astype(bool), "units missing", ""))
    return p


# ----------------------------------------------------------------------------------------
class Register:
    def __init__(self):
        self.items = []

    def add(self, df, type_, category, reason, action, before=None, after=None, scope="row"):
        if len(df) == 0:
            return
        r = pd.DataFrame({
            "Date": df.get("Date"), "SKU_ID": df.get("SKU_ID"), "Region": df.get("Region"),
            "Customer_Name": df.get("Customer_Name"),
        })
        r["scope"], r["type"], r["category"], r["reason"], r["action"] = scope, type_, category, reason, action
        r["value_before"] = before.values if isinstance(before, pd.Series) else before
        r["value_after"] = after.values if isinstance(after, pd.Series) else after
        self.items.append(r.reset_index(drop=True))

    def frame(self):
        f = pd.concat(self.items, ignore_index=True)
        f.insert(0, "anomaly_id", [f"AN-{i:06d}" for i in range(1, len(f) + 1)])
        return f


def _roll_median(p, col, w=13):
    return p.groupby(["SKU_ID", "Region"])[col].transform(
        lambda x: x.rolling(w, center=True, min_periods=5).median())


def unconstrained_demand(p: pd.DataFrame, stock: pd.DataFrame, events: pd.DataFrame, reg: Register):
    key = ["Date", "SKU_ID", "Region"]
    s = stock[key + ["Requested_Units", "Carried_In_Units", "Shipped_Units", "Backordered_Units", "Lost_Units",
                     "Fill_Rate_Pct", "Stockout_Days", "Reason"]]
    p = p.merge(s, on=key, how="left")
    p["stockout_listed"] = p.Requested_Units.notna()
    p["demand"] = p.shipped

    # (a) listed stockouts: true demand = Requested_Units
    L = p.stockout_listed
    no_row = L & p.shipped.isna()
    p.loc[no_row, "shipped"] = p.loc[no_row, "Shipped_Units"]
    reg.add(p[no_row], "Stockout month missing from sales extract", "Data error",
            "Listed in inventory_stockouts.csv but no train row", "Shipped units restored from stockout file",
            None, p.loc[no_row, "Shipped_Units"])
    p.loc[L, "demand"] = p.loc[L, "Requested_Units"]
    reg.add(p[L], "Stockout (listed)", "Real event", p.loc[L, "Reason"].fillna("Supply constraint"),
            "Demand set to Requested_Units (unconstrained)", p.loc[L, "shipped"], p.loc[L, "Requested_Units"])

    # (b) back-orders shipped next month inflate that month's sales -> remove them
    p["bo_prev"] = p.groupby(["SKU_ID", "Region"]).Backordered_Units.shift(1)
    nxt = p.bo_prev.fillna(0).gt(0) & ~L & p.shipped.notna()
    newd = (p.loc[nxt, "shipped"] - p.loc[nxt, "bo_prev"]).clip(lower=0)
    reg.add(p[nxt], "Back-order catch-up", "Real event", "Previous month's back-orders shipped this month",
            "Demand = shipped - carried-in back-orders", p.loc[nxt, "shipped"], newd)
    p.loc[nxt, "demand"] = newd

    # (c) unlisted stockouts (file is incomplete): sharp drop while the same SKU is short elsewhere
    #     or inside the semiconductor-allocation window, followed by a catch-up month.
    base_src = p.demand.where(~L & p.demand.gt(0))
    p["expected"] = _roll_median(p.assign(b=base_src), "b")
    sku_short = p[L].groupby(["Date", "SKU_ID"]).size().rename("n_short")
    p = p.join(sku_short, on=["Date", "SKU_ID"])
    zero_share = p.groupby(["SKU_ID", "Region"]).demand.transform(lambda x: (x == 0).mean())
    semi = events[events.Event_Type.eq("Supply Constraint")]
    in_semi = pd.Series(False, index=p.index)
    for _, e in semi.iterrows():
        in_semi |= (p.Product_Family == e.Scope_Value) & p.Date.between(e.start_month, e.end_month)
    nxt_ship = p.groupby(["SKU_ID", "Region"]).shipped.shift(-1)
    sus = (~L & p.shipped.notna() & (zero_share < 0.1) & p.expected.gt(10)
           & (p.shipped < 0.6 * p.expected)
           & ((p.n_short.fillna(0) >= 2) | in_semi)
           & (nxt_ship > 1.15 * p.expected))
    p["stockout_suspected"] = sus
    reg.add(p[sus], "Stockout (suspected, not in file)", "Real event",
            "Shipments < 60% of normal while SKU short elsewhere / chip allocation, then catch-up",
            "Demand = local expected level", p.loc[sus, "shipped"], p.loc[sus, "expected"].round())
    p.loc[sus, "demand"] = p.loc[sus, "expected"].round()
    p["lost_units"] = np.where(L, p.Lost_Units, np.where(sus, p.expected - p.shipped, 0))
    return p.drop(columns=["n_short"])


def flag_events(p: pd.DataFrame, events: pd.DataFrame, reg: Register) -> pd.DataFrame:
    # One-off bulk orders: real but non-repeatable. Kept in history, capped for model training.
    pos_med = p.groupby(["SKU_ID", "Region"]).demand.transform(lambda x: x[x > 0].median())
    ratio = p.demand / pos_med
    one = ratio > 5
    cap = (3 * pos_med).round()
    p["oneoff"] = one
    reg.add(p[one], "One-off bulk order", "Real event",
            "Quantity > 5x the series' typical order with consistent price/revenue",
            "Kept in history; capped at 3x typical for model training", p.loc[one, "demand"], cap[one])
    # Statistical outliers not explained above (kept, just flagged)
    lr = np.log1p(p.demand) - np.log1p(p.expected)
    mad = lr.groupby([p.SKU_ID, p.Region]).transform(lambda x: (x - x.median()).abs().median()) + 0.05
    z = (lr - lr.groupby([p.SKU_ID, p.Region]).transform("median")) / (1.4826 * mad)
    so = (z.abs() > 4.5) & ~one & ~p.stockout_listed & ~p.stockout_suspected & p.demand.gt(0)
    reg.add(p[so], "Statistical outlier", "Real event (unexplained)",
            f"Robust z-score > 4.5 vs local level", "Kept; no repeatable cause found", p.loc[so, "demand"], None)
    p["demand_model"] = np.where(one, np.minimum(p.demand, cap), p.demand)

    # Missing data that must NOT be treated as zero
    erp = (p.Region == "Latin America") & p.Date.between("2023-03", "2023-05") & p.demand.isna()
    reg.add(p[erp], "Units not migrated (LatAm ERP migration)", "Data error",
            "events EV-033: transactions not migrated", "Left missing; excluded from training (not zero)")
    oth = p.demand.isna() & ~erp
    reg.add(p[oth], "Missing month", "Data error", p.loc[oth, "missing_reason"],
            "Left missing; excluded from training (rule 3: missing row != zero)")

    # Segment-level real events from the calendar
    p["covid"] = False
    for _, e in events[events.Description.str.contains("COVID", na=False)].iterrows():
        m = (p.Region == e.Scope_Value) & p.Date.between(e.start_month, e.end_month)
        p.loc[m, "covid"] = True
    seg = p[p.covid].groupby(["Date", "Region"]).size().reset_index()
    reg.add(seg.assign(SKU_ID="ALL"), "COVID-19 lockdown", "Real event (structural break)",
            "events calendar", "Flag feature in model; not repeated in forecast", scope="segment")
    p["prebuy"] = p.Date.isin(["2022-11", "2022-12"])
    p["postbuy"] = p.Date.isin(["2023-01", "2023-02"])
    tot = p.groupby("Date").demand.sum()
    pb = pd.DataFrame({"Date": ["2022-12", "2023-01"], "SKU_ID": "ALL", "Region": "ALL"})
    reg.add(pb, "Early buying before 9% price rise", "Real event",
            "Announced 15-Nov-2022: Dec +7% vs Nov, Jan -24%. No such effect for 2-5% rises",
            "Modelled with price-rise features (size-dependent)",
            [round(tot["2022-12"]), round(tot["2023-01"])], None, scope="segment")
    for _, e in events[events.Event_Type.eq("Customer Event")].iterrows():
        cust, rg = [x.strip() for x in e.Scope_Value.split("|")]
        if e.start_month > TRAIN_END:
            continue
        end = e.end_month if isinstance(e.end_month, str) else TRAIN_END
        m = (p.Customer_Name == cust) & (p.Region == rg) & p.Date.between(e.start_month, end)
        seg = p[m].groupby("Date").demand.sum().reset_index()
        reg.add(seg.assign(SKU_ID="ALL", Region=rg, Customer_Name=cust), e.Description[:60], "Real event",
                "Customer event (calendar)", "Modelled via customer-event feature", seg.demand, None, scope="segment")
    return p


def series_profile(p: pd.DataFrame, reg: Register, test: pd.DataFrame) -> pd.DataFrame:
    """Per-series behaviour: demand class, ordering cycle, customer switch, lost account."""
    out = []
    for (s, r), g in p.groupby(["SKU_ID", "Region"], sort=False):
        g = g[g.demand.notna()]
        d = g.demand.values
        dates = g.Date.values
        rec = g[g.Date >= "2024-11"]
        x = rec.demand.values
        nz = x[x > 0]
        adi = len(x) / max(len(nz), 1)
        cv2 = (nz.std() / nz.mean()) ** 2 if len(nz) > 1 else 0
        cls = ("smooth" if adi < 1.32 and cv2 < 0.49 else "erratic" if adi < 1.32 else
               "intermittent" if cv2 < 0.49 else "lumpy")

        def cycle(dts, vals):
            per = pd.PeriodIndex(dts[vals > 0], freq="M").asi8
            if len(per) < 3:
                return np.nan, np.nan
            gaps = np.diff(per)
            mode = pd.Series(gaps).mode().iloc[0]
            return int(mode), float((gaps == mode).mean())
        per, regu = cycle(rec.Date.values, x)
        old = g[g.Date < "2022-01"]
        per_old, _ = cycle(old.Date.values, old.demand.values) if len(old) > 6 else (np.nan, np.nan)
        last_pos = dates[d > 0].max() if (d > 0).any() else None
        months_since = int(mdiff([TRAIN_END], [last_pos])[0]) if last_pos else 99
        custs = g.Customer_Name.ne(g.Customer_Name.shift()).cumsum()
        n_cust = g.Customer_Name.nunique()
        switch_date = g.Date[custs.diff().fillna(0).gt(0)].max() if n_cust > 1 else None
        out.append(dict(SKU_ID=s, Region=r, Customer_Name=g.Customer_Name.iloc[-1] if len(g) else None,
                        demand_class=cls, adi=round(adi, 2), cv2=round(cv2, 2),
                        cycle=per if (regu or 0) >= 0.6 else 1, cycle_regularity=regu, cycle_old=per_old,
                        last_order=last_pos, months_since_order=months_since, switch_date=switch_date,
                        mean_12m=float(np.nanmean(g.demand.values[-12:])) if len(g) else 0,
                        zero_share_24m=float((x == 0).mean()) if len(x) else np.nan))
    prof = pd.DataFrame(out)
    prof["cycle"] = prof.cycle.fillna(1).astype(int)
    tk = set(zip(test.SKU_ID, test.Region))
    prof["in_test"] = [k in tk for k in zip(prof.SKU_ID, prof.Region)]
    # Lost account: silent for >= max(9 months, 3 cycles) but still listed in test
    prof["lost_account"] = prof.in_test & (prof.months_since_order >= np.maximum(9, 3 * prof.cycle))
    la = prof[prof.lost_account]
    reg.add(la.assign(Date=la.last_order), "Lost account", "Real event",
            "No order for >= 9 months / 3 ordering cycles", "Forecast 0 for the whole horizon",
            la.months_since_order, 0, scope="series")
    cc = prof[prof.cycle_old.notna() & (prof.cycle_old != prof.cycle) & prof.cycle_regularity.ge(0.6)]
    reg.add(cc.assign(Date="2024-11"), "Ordering-cycle change", "Real event",
            "Modal gap between orders changed (2019-21 vs last 24 months)", "Forecast uses the recent cycle",
            cc.cycle_old, cc.cycle, scope="series")
    sw = prof[prof.switch_date.notna()]
    for _, row in sw.iterrows():
        g = p[(p.SKU_ID == row.SKU_ID) & (p.Region == row.Region)]
        b = g[g.Date < row.switch_date].demand.tail(12).mean()
        a = g[g.Date >= row.switch_date].demand.head(12).mean()
        reg.add(pd.DataFrame([dict(Date=row.switch_date, SKU_ID=row.SKU_ID, Region=row.Region,
                                   Customer_Name=row.Customer_Name)]),
                "Customer switch", "Real event", "Account moved to a new customer",
                "Model uses months-since-switch; pre-switch level down-weighted", round(b, 1), round(a, 1),
                scope="series")
    return prof


def structural_breaks(p: pd.DataFrame, reg: Register):
    """Level shifts per customer-region (e.g. Helios India capacity increase, MEA entry)."""
    g = p.groupby(["Customer_Name", "Region", "Date"]).demand.sum().reset_index()
    rows = []
    for (c, r), x in g.groupby(["Customer_Name", "Region"]):
        x = x.set_index("Date").demand
        x = x[x.index >= "2022-01"]            # after COVID / chip-shortage recovery
        if len(x) < 30:
            continue
        best = None
        for i in range(12, len(x) - 9):
            a, b = x.iloc[i - 12:i], x.iloc[i:i + 12]
            pooled = np.sqrt((a.var() + b.var()) / 2) + 1e-9
            t = (b.mean() - a.mean()) / (pooled * np.sqrt(2 / 12))
            if best is None or abs(t) > abs(best[1]):
                best = (x.index[i], t, a.mean(), b.mean())
        if best and abs(best[1]) > 4 and abs(best[3] / best[2] - 1) > 0.15:
            rows.append(dict(Date=best[0], SKU_ID="ALL", Region=r, Customer_Name=c, before=best[2], after=best[3]))
    br = pd.DataFrame(rows)
    if len(br):
        reg.add(br, "Structural break (level shift)", "Real event", "Sustained 12m-vs-12m mean shift, t-stat > 4",
                "Model uses recent level (lags/rolling windows)", br.before.round(), br.after.round(),
                scope="segment")
    return br


def run_anomalies(c):
    reg = Register()
    # data errors fixed in cleaning -> register
    f = c["fixes"]
    if len(f):
        reg.add(f, "", "Data error", "", "", scope="row")
        last = reg.items.pop()
        last["type"], last["reason"], last["action"] = f.issue.values, f.field.values, f.action.values
        last["value_before"], last["value_after"] = f.value_before.values, f.value_after.values
        reg.items.append(last)
    p = build_panel(c["train"], c["sku"], c["stock"])
    p = unconstrained_demand(p, c["stock"], c["events"], reg)
    p = flag_events(p, c["events"], reg)
    prof = series_profile(p, reg, c["test"])
    structural_breaks(p, reg)
    register = reg.frame()
    register.to_csv(OUT / "anomaly_register.csv", index=False)
    keep = ["Date", "SKU_ID", "Region", "Customer_Name", "Sales_Channel", "Product_Family", "Business_Unit",
            "Powertrain_Application", "Size_Class", "shipped", "demand", "demand_model", "Unit_Price_USD",
            "Revenue_USD", "row_present", "missing_reason", "stockout_listed", "stockout_suspected", "lost_units",
            "Requested_Units", "Fill_Rate_Pct", "Reason", "oneoff", "covid", "prebuy", "postbuy"]
    hist = p[keep].copy()
    hist.to_parquet(OUT / "history.parquet", index=False)
    prof.to_csv(OUT / "series_profile.csv", index=False)
    return hist, prof, register
