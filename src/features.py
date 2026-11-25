"""Workstream 3 - Features for a direct multi-horizon global model.

A training row = (series, forecast origin T, horizon h). Everything is computed from data
available at T only (no leakage), plus information that is genuinely known in advance for
the target month (calendar, published events, lifecycle dates, macro values supplied in the file).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FC_END, TRAIN_END

MACRO_COLS = ["ISM_Manufacturing_PMI", "New_Vehicle_Orders_Index", "Auto_Production_YoY_Pct",
              "Vehicle_Inventory_Days", "Raw_Material_Cost_Index", "EV_Adoption_Index",
              "Industrial_Util_Rate_Pct", "Fuel_Price_Index"]
MACRO_LAGS = [0, 3, 6]
CAT_COLS = ["family", "region", "channel", "customer", "powertrain", "size_class"]


class Panel:
    """Matrix view of the history: series x months."""

    def __init__(self, hist: pd.DataFrame, sku: pd.DataFrame, test: pd.DataFrame, macro: pd.DataFrame,
                 events: pd.DataFrame):
        self.months = pd.period_range("2019-01", FC_END, freq="M").strftime("%Y-%m").tolist()
        self.midx = {m: i for i, m in enumerate(self.months)}
        self.T_end = self.midx[TRAIN_END]
        keys_h = hist[["SKU_ID", "Region"]].drop_duplicates()
        keys_t = test[["SKU_ID", "Region"]].drop_duplicates()
        keys = pd.concat([keys_h, keys_t]).drop_duplicates().sort_values(["SKU_ID", "Region"])
        self.keys = keys.reset_index(drop=True)
        self.kidx = {(s, r): i for i, (s, r) in enumerate(zip(self.keys.SKU_ID, self.keys.Region))}
        n, m = len(self.keys), len(self.months)
        si = np.array([self.kidx[k] for k in zip(hist.SKU_ID, hist.Region)])
        mi = hist.Date.map(self.midx).values
        self.Y = np.full((n, m), np.nan, dtype=np.float32)       # demand used for modelling
        self.Y[si, mi] = hist.demand_model.values
        self.Yraw = np.full((n, m), np.nan, dtype=np.float32)
        self.Yraw[si, mi] = hist.demand.values
        self.W = np.ones((n, m), dtype=np.float32)               # training weight per target cell
        cust_codes = {c: i for i, c in enumerate(sorted(hist.Customer_Name.dropna().unique()))}
        self.cust_codes = cust_codes
        self.C = np.full((n, m), -1, dtype=np.int16)
        self.C[si, mi] = hist.Customer_Name.map(cust_codes).fillna(-1).values
        # forward-fill customers into the future using test.csv (customer is given there)
        ti = np.array([self.kidx[k] for k in zip(test.SKU_ID, test.Region)])
        self.C[ti, test.Date.map(self.midx).values] = test.Customer_Name.map(cust_codes).fillna(-1).values
        self.C = _ffill_int(self.C)
        self.covid = np.zeros((n, m), dtype=np.float32)
        self.covid[si, mi] = hist.covid.values.astype(np.float32)
        # static attributes
        s = sku.set_index("SKU_ID")
        k = self.keys
        last_cust = pd.Series(self.C[:, self.T_end]).where(lambda x: x >= 0)
        chan = pd.concat([hist[["SKU_ID", "Region", "Sales_Channel"]], test[["SKU_ID", "Region", "Sales_Channel"]]]
                         ).drop_duplicates(["SKU_ID", "Region"], keep="last")
        k = k.merge(chan, on=["SKU_ID", "Region"], how="left")
        self.static = pd.DataFrame({
            "family": k.SKU_ID.map(s.Product_Family).values, "region": k.Region.values,
            "channel": k.Sales_Channel.values, "powertrain": k.SKU_ID.map(s.Powertrain_Application).values,
            "size_class": k.SKU_ID.map(s.Size_Class).values,
        })
        for c in self.static.columns:
            self.static[c] = self.static[c].astype("category")
        self.launch = k.SKU_ID.map(s.Launch_Date).map(lambda d: self._mi(d)).values.astype(float)
        self.eol = k.SKU_ID.map(s.EOL_Date).map(lambda d: self._mi(d) if isinstance(d, str) else np.nan
                                                ).values.astype(float)
        obs = ~np.isnan(self.Y)
        self.start = np.where(obs.any(1), obs.argmax(1), 10 ** 6)
        self.pt_sign = k.SKU_ID.map(s.Powertrain_Application).map({"EV": 1, "ICE": -1}).fillna(0).values
        self._calendar(events, macro)

    def _mi(self, d):
        if not isinstance(d, str):
            return np.nan
        if d < self.months[0]:
            return (pd.Period(d, "M") - pd.Period(self.months[0], "M")).n
        return self.midx.get(d, len(self.months) + 12)

    def _calendar(self, ev: pd.DataFrame, macro: pd.DataFrame):
        m = len(self.months)
        regions = sorted(self.keys.Region.unique())
        self.regions = regions
        hol = np.zeros((len(regions), m), dtype=np.float32)
        for _, e in ev[ev.Event_Type == "Holiday"].iterrows():
            if e.Scope_Value not in regions:
                continue
            s = pd.to_datetime(e.Start_Date)
            en = pd.to_datetime(e.End_Date) if isinstance(e.End_Date, str) else s
            if len(str(e.End_Date)) == 7:          # month-level holiday -> whole month
                en = en + pd.offsets.MonthEnd(0)
            for d in pd.date_range(s, en, freq="D"):
                mm = d.strftime("%Y-%m")
                if mm in self.midx:
                    hol[regions.index(e.Scope_Value), self.midx[mm]] += 1
        self.hol = hol
        # price rises: % per year from calendar; pre-buy window = Nov/Dec before, post = Jan/Feb
        rise = {}
        for _, e in ev[ev.Event_Type == "Price Change"].iterrows():
            import re
            mt = re.search(r"([\d.]+)%", e.Description)
            if mt and "increase" in e.Description:
                rise[int(e.start_month[:4])] = float(mt.group(1))
        self.rise_up = np.zeros(m, dtype=np.float32)
        self.rise_post = np.zeros(m, dtype=np.float32)
        for i, mo in enumerate(self.months):
            y, mn = int(mo[:4]), int(mo[5:])
            if mn in (11, 12):
                self.rise_up[i] = rise.get(y + 1, 0)
            if mn in (1, 2):
                self.rise_post[i] = rise.get(y, 0)
        mac = macro.set_index("Date").reindex(self.months)[MACRO_COLS].ffill().bfill()
        self.macro = mac.values.astype(np.float32)


def _ffill_int(a):
    out = a.copy()
    for j in range(1, a.shape[1]):
        miss = out[:, j] < 0
        out[miss, j] = out[miss, j - 1]
    return out


def _nanmean(x, axis=1):
    with np.errstate(all="ignore"):
        cnt = (~np.isnan(x)).sum(axis)
        return np.where(cnt > 0, np.nansum(x, axis) / np.maximum(cnt, 1), np.nan)


def origin_state(P: Panel, o: int, rows: np.ndarray | None = None) -> pd.DataFrame:
    """Series-level features known at origin index o."""
    Y = P.Y if rows is None else P.Y[rows]
    idx = np.arange(len(P.keys)) if rows is None else rows
    lo = max(0, o - 35)
    H = Y[:, lo:o + 1]
    w = H.shape[1]
    f = {}
    for k in range(1, 13):
        f[f"lag{k}"] = H[:, w - k] if w - k >= 0 else np.nan
    for win in (3, 6, 12, 24, 36):
        f[f"mean{win}"] = _nanmean(H[:, -win:])
    with np.errstate(all="ignore"):
        f["std12"] = np.nanstd(H[:, -12:], axis=1)
        last12 = H[:, -12:]
        obs12 = (~np.isnan(last12)).sum(1)
        f["n_obs12"] = obs12
        f["zero_share12"] = np.where(obs12 > 0, (last12 == 0).sum(1) / np.maximum(obs12, 1), np.nan)
        pos = np.where(last12 > 0, last12, np.nan)
        f["nz_mean12"] = _nanmean(pos)
        pos24 = np.where(H[:, -24:] > 0, H[:, -24:], np.nan)
        f["nz_mean24"] = _nanmean(pos24)
        f["yoy_growth"] = f["mean12"] / (_nanmean(H[:, -24:-12]) + 1)
        f["max12"] = np.nanmax(np.where(np.isnan(last12), -1, last12), axis=1)
    # EWMA (nan-aware)
    e = np.full(len(idx), np.nan, dtype=np.float32)
    for j in range(w):
        x = H[:, j]
        ok = ~np.isnan(x)
        e = np.where(ok, np.where(np.isnan(e), x, 0.3 * x + 0.7 * e), e)
    f["ewm"] = e
    # time since last order and ordering cycle (modal gap over last 18 months)
    posm = H > 0
    last_pos = np.where(posm.any(1), w - 1 - np.argmax(posm[:, ::-1], axis=1), -1)
    f["months_since_order"] = np.where(last_pos >= 0, (w - 1) - last_pos, 99)
    per = np.ones(len(idx))
    reg = np.zeros(len(idx))
    recent = posm[:, -18:]
    for i in range(len(idx)):
        p_ = np.flatnonzero(recent[i])
        if len(p_) >= 3:
            g = np.diff(p_)
            vals, cnts = np.unique(g, return_counts=True)
            md = vals[cnts.argmax()]
            per[i], reg[i] = md, cnts.max() / len(g)
    f["cycle"] = np.where(reg >= 0.6, per, 1)
    f["cycle_reg"] = reg
    f["_last_pos_abs"] = np.where(last_pos >= 0, lo + last_pos, -999)
    # customer switch
    Cc = P.C[idx, :o + 1]
    cur = Cc[:, -1]
    diff = Cc != cur[:, None]
    lastdiff = np.where(diff.any(1), o - np.argmax(diff[:, ::-1], axis=1), -999)
    f["months_since_switch"] = np.where(lastdiff > -999, o - lastdiff, 99)
    f["age"] = o - P.start[idx]
    df = pd.DataFrame(f)
    df["series"] = idx
    df["origin"] = o
    return df


def make_rows(P: Panel, o: int, horizons=range(1, 20), rows=None, need_target=True, max_t=None) -> pd.DataFrame:
    st = origin_state(P, o, rows)
    st = st[(st.age >= 3)]
    out = []
    max_t = P.T_end if max_t is None else max_t
    seas_s, seas_g, gcode = seasonal_indices(P, o)
    scale = st.mean24.fillna(st.mean12).fillna(0).values + 1.0
    gtr = _grp_trend(P, o, gcode)
    for h in horizons:
        t = o + h
        if t >= len(P.months) or (need_target and t > max_t):
            break
        d = st.copy()
        d["h"] = h
        d["t"] = t
        si = d.series.values
        d["month"] = int(P.months[t][5:])
        d["y_t12"] = P.Y[si, t - 12] if t - 12 <= o else P.Y[si, t - 24]
        d["y_t24"] = P.Y[si, t - 24] if t - 24 <= o else np.nan
        d["y_t36"] = P.Y[si, t - 36] if t - 36 >= 0 and t - 36 <= o else np.nan
        moy = int(P.months[t][5:]) - 1
        d["seas_idx"] = seas_s[si, moy]                     # series' own month profile (data <= T)
        d["grp_seas_idx"] = seas_g[gcode[si], moy]          # family x region month profile (less noisy)
        d["scale"] = scale
        d["r_t12"] = d.y_t12 / scale
        d["r_lag1"] = d.lag1 / scale
        d["r_mean3"] = d.mean3 / scale
        d["r_mean12"] = d.mean12 / scale
        d["r_ewm"] = d["ewm"] / scale
        d["r_nz12"] = d.nz_mean12 / scale
        d["grp_trend"] = gtr[gcode[si]] if gtr is not None else np.nan
        cyc = d.cycle.values
        lp = d._last_pos_abs.values
        phase = np.where((cyc > 1) & (lp >= 0), (t - lp) % np.maximum(cyc, 1), 0)
        d["cycle_phase"] = phase
        d["order_month"] = np.where(cyc > 1, (phase == 0).astype(float), 1.0)
        d["exp_order"] = d.order_month * d.nz_mean12.fillna(0) + (1 - d.order_month) * 0
        launch, eol = P.launch[si], P.eol[si]
        d["months_since_launch"] = t - launch
        d["months_to_eol"] = np.where(np.isnan(eol), 120, eol - t)
        reg_i = P.static.region.cat.codes.values[si]
        reg_names = P.static.region.cat.categories
        hmap = np.array([P.regions.index(r) for r in reg_names])
        d["holiday_days"] = P.hol[hmap[reg_i], t]
        d["covid"] = P.covid[si, t] if t <= P.T_end else 0.0
        d["rise_up"] = P.rise_up[t]
        d["rise_post"] = P.rise_post[t]
        for j, c in enumerate(MACRO_COLS):
            for L in MACRO_LAGS:
                d[f"{c}_l{L}"] = P.macro[t - L, j]
        d["pmi_chg"] = P.macro[t, 0] - P.macro[o, 0]
        d["orders_chg"] = P.macro[t, 1] - P.macro[o, 1]
        d["ev_x"] = P.macro[t, 5] * P.pt_sign[si]
        d["customer"] = P.C[si, t]
        if need_target:
            d["y"] = P.Y[si, t]
            d["w"] = P.W[si, t]
        out.append(d)
    if not out:
        return pd.DataFrame()
    df = pd.concat(out, ignore_index=True)
    for c in ["family", "region", "channel", "powertrain", "size_class"]:
        df[c] = P.static[c].values[df.series.values]
    df["customer"] = pd.Categorical(df.customer, categories=list(range(-1, len(P.cust_codes))))
    if need_target:
        df = df[~np.isnan(df.y)]
    return df.drop(columns=["_last_pos_abs"])


_SEAS_CACHE: dict = {}


def seasonal_indices(P: Panel, o: int):
    """Month-of-year index (month mean / overall mean) per series and per family x region, using data <= o."""
    key = (id(P), o)
    if key in _SEAS_CACHE:
        return _SEAS_CACHE[key]
    Y = P.Y[:, :o + 1]
    moy = np.array([int(m[5:]) - 1 for m in P.months[:o + 1]])
    with np.errstate(all="ignore"):
        overall = np.nanmean(Y, axis=1)
        s = np.stack([np.nanmean(Y[:, moy == m], axis=1) for m in range(12)], axis=1) / overall[:, None]
        grp = (P.static.family.astype(str) + "|" + P.static.region.astype(str)).values
        gcode = pd.factorize(grp)[0]
        G = pd.DataFrame(np.nan_to_num(Y)).groupby(gcode).sum().values
        G = G[:, -48:]
        gm = moy[-48:]
        g = np.stack([G[:, gm == m].mean(1) for m in range(12)], axis=1) / G.mean(1, keepdims=True)
    s = np.where(np.isfinite(s), s, np.nan).astype(np.float32)
    _SEAS_CACHE[key] = (s, g.astype(np.float32), gcode)
    return _SEAS_CACHE[key]


def _grp_trend(P: Panel, o: int, gcode):
    """Family x region momentum: last 6 months vs same 6 months a year earlier."""
    Y = np.nan_to_num(P.Y[:, :o + 1])
    G = pd.DataFrame(Y).groupby(gcode).sum().values
    if G.shape[1] < 18:
        return None
    return (G[:, -6:].sum(1) / (G[:, -18:-12].sum(1) + 1)).astype(np.float32)


def training_set(P: Panel, cutoff: int, first_origin: int, step: int = 2) -> pd.DataFrame:
    parts = []
    for o in range(first_origin, cutoff, step):
        parts.append(make_rows(P, o, max_t=cutoff))
    df = pd.concat(parts, ignore_index=True)
    num = df.select_dtypes(include=["float64"]).columns
    df[num] = df[num].astype(np.float32)
    return df


FEATURES_DROP = ["series", "origin", "t", "y", "w", "y_true"]
