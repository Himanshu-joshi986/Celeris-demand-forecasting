"""Final forecast: train on all history, predict Nov-2026 .. May-2028, add P10/P90, lifecycle and events."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import FC_END, FC_START, OUT
from .features import Panel, make_rows, training_set
from .models import (FIRST_ORIGIN, accuracy_tables, apply_rules, backtest, choose_model, conformal, feat_cols,
                     fit_lgb, log, wape)


# ----------------------------------------------------------------------------------------
def succession_curves(hist: pd.DataFrame, sku: pd.DataFrame):
    """Ramp-up of a successor relative to its predecessor's pre-launch level, learnt from history."""
    pairs = sku[sku.Replaces_SKU.notna() & (sku.Lifecycle_Status != "Planned Launch")]
    rows = []
    for _, r in pairs.iterrows():
        for reg in hist.Region.unique():
            old = hist[(hist.SKU_ID == r.Replaces_SKU) & (hist.Region == reg)].set_index("Date").demand
            new = hist[(hist.SKU_ID == r.SKU_ID) & (hist.Region == reg)].set_index("Date").demand
            base = old[old.index < r.Launch_Date].tail(6).mean()
            if not base or np.isnan(base) or len(new) == 0:
                continue
            for k, m in enumerate(pd.period_range(r.Launch_Date, periods=18, freq="M").strftime("%Y-%m")):
                if m in new.index and not np.isnan(new[m]):
                    rows.append(dict(pair=r.SKU_ID, region=reg, k=k, ratio=new[m] / base))
    df = pd.DataFrame(rows)
    curve = df.groupby("k").ratio.quantile([0.1, 0.5, 0.9]).unstack()
    curve.columns = ["r10", "r50", "r90"]
    # smooth & extend: monotone ramp in the median, plateau after month 9
    curve["r50"] = curve.r50.rolling(3, min_periods=1, center=True).median().cummax()
    curve["r10"] = curve.r10.rolling(5, min_periods=1, center=True).median().clip(upper=curve.r50)
    curve["r90"] = curve.r90.rolling(5, min_periods=1, center=True).median().clip(lower=curve.r50)
    plateau = curve.loc[curve.index >= 9].median()
    full = pd.DataFrame(index=range(0, 24))
    full = full.join(curve).fillna(plateau)
    return full, df


def strike_factor(hist: pd.DataFrame):
    """Customer plant shutdown effect, measured on the Nexon Europe strike (Oct-Nov 2023)."""
    n = hist[(hist.Customer_Name == "Nexon Motor Group") & (hist.Region == "Europe")].groupby("Date").demand.sum()
    during = n[["2023-10", "2023-11"]].mean()
    normal = n[["2023-06", "2023-07", "2023-09", "2023-12", "2024-01", "2024-02"]].mean()
    return float(during / normal)


def lost_rule_validation(P: Panel):
    """How often did a series flagged 'lost' (>=9 months / 3 cycles silent) order again within 19 months?"""
    res = []
    for o in range(P.midx["2021-06"], P.midx["2025-03"] + 1, 3):
        H = P.Y[:, :o + 1]
        pos = H > 0
        has = pos.any(1)
        last = np.where(has, o - np.argmax(pos[:, ::-1], axis=1), -1)
        since = o - last
        obs_recent = (~np.isnan(H[:, -12:])).sum(1) > 0
        flag = has & (since >= 9) & obs_recent
        fut = P.Yraw[flag, o + 1:o + 20]
        res.append(dict(origin=P.months[o], flagged=int(flag.sum()),
                        resumed=int((np.nan_to_num(fut) > 0).any(1).sum())))
    return pd.DataFrame(res)


# ----------------------------------------------------------------------------------------
def run_models(hist, prof, sku, test, macro, events):
    P = Panel(hist, sku, test, macro, events)
    # exclude the Nexon strike months from training targets (one-off customer event, modelled by rule)
    nex = hist[(hist.Customer_Name == "Nexon Motor Group") & (hist.Region == "Europe")
               & hist.Date.isin(["2023-10", "2023-11"])]
    for s, r, d in zip(nex.SKU_ID, nex.Region, nex.Date):
        P.W[P.kidx[(s, r)], P.midx[d]] = 0.0

    # ---------------- backtest ----------------
    bt, imp = backtest(P, prof)
    summ, overall, route, bt = choose_model(bt)
    adj, cov = conformal(bt)
    log(f"Backtest WAPE by model:\n{overall.round(4)}")
    log(f"Routing per demand class: {route}")
    log(f"Interval coverage: {cov}")
    acc = accuracy_tables(bt)
    bt.to_parquet(OUT / "backtest_predictions.parquet", index=False)
    summ.to_csv(OUT / "backtest_summary.csv", index=False)
    acc.to_csv(OUT / "backtest_accuracy.csv", index=False)
    imp.to_csv(OUT / "feature_importance.csv", index=False)
    lv = lost_rule_validation(P)
    lv.to_csv(OUT / "lost_rule_validation.csv", index=False)

    # ---------------- final fit ----------------
    o = P.T_end
    log("Final training set")
    tr = training_set(P, cutoff=o + 1, first_origin=P.midx[FIRST_ORIGIN])
    models = {}
    needed = set()
    for v in route.values():
        base = v.replace("+rules", "")
        needed |= {"lgb_tweedie", "lgb_l1"} if base == "lgb_blend" else {base}
    for m in sorted(needed & {"lgb_tweedie", "lgb_l1"}):
        log(f"Final fit {m}")
        models[m] = fit_lgb(tr, m.replace("lgb_", ""))
    log("Final quantile fits")
    q10 = fit_lgb(tr, "quantile", 0.1, rounds=400, sample=0.5)
    q90 = fit_lgb(tr, "quantile", 0.9, rounds=400, sample=0.5)

    def predict(Pp):
        fr = make_rows(Pp, o, need_target=False).reset_index(drop=True)
        X = fr[feat_cols(fr)]
        from .models import baselines
        comp = baselines(Pp, o, fr)
        for m, mod in models.items():
            comp[m] = np.clip(mod.predict(X), 0, None)
        if "lgb_tweedie" in comp and "lgb_l1" in comp:
            comp["lgb_blend"] = 0.5 * comp.lgb_tweedie + 0.5 * comp.lgb_l1
        cls = fr.series.map(dict(zip(range(len(Pp.keys)), _class_of(Pp, prof)))).fillna("smooth")
        p50 = np.array([comp.at[i, route.get(c, "lgb_blend+rules").replace("+rules", "")]
                        for i, c in zip(range(len(fr)), cls)])
        p50 = apply_rules(Pp, o, fr, p50)
        return fr, comp, p50, X

    fr, comp, p50, X = predict(P)
    lo = np.clip(q10.predict(X), 0, None)
    hi = np.clip(q90.predict(X), 0, None)
    band = pd.cut(fr.h, [0, 6, 12, 19], labels=["1-6", "7-12", "13-19"]).astype(str).map(adj).values
    scale = fr.mean12.fillna(0).values + 1
    p10 = np.clip(np.minimum(lo, p50) - band * scale, 0, None)
    p90 = np.maximum(hi, p50) + band * scale
    zero = p50 == 0
    p10[zero], p90[zero] = 0, np.where(fr.months_since_order.values[zero] >= 9, 0, p90[zero])
    eol = P.eol[fr.series.values]
    after = ~np.isnan(eol) & (fr.t.values > eol)
    p90[after] = 0
    fc = pd.DataFrame({"SKU_ID": P.keys.SKU_ID.values[fr.series], "Region": P.keys.Region.values[fr.series],
                       "Date": np.array(P.months)[fr.t], "h": fr.h, "P10": p10, "P50": p50, "P90": p90,
                       "cycle": fr.cycle, "months_since_order": fr.months_since_order, "mean12": fr.mean12})
    fc["method"] = np.where(after, "EOL -> 0", np.where(fr.months_since_order >= np.maximum(9, 3 * fr.cycle),
                                                         "Lost account -> 0", "LightGBM global"))

    # ---------------- new launches via Replaces_SKU ----------------
    curve, curve_obs = succession_curves(hist, sku)
    curve.to_csv(OUT / "succession_curve.csv")
    new_rows = []
    for _, r in sku[sku.Lifecycle_Status == "Planned Launch"].iterrows():
        tk = test[test.SKU_ID == r.SKU_ID]
        for reg in tk.Region.unique():
            old = fc[(fc.SKU_ID == r.Replaces_SKU) & (fc.Region == reg) & (fc.Date < r.Launch_Date)]
            base = old.P50.tail(6).mean() if len(old) else np.nan
            if np.isnan(base):
                base = hist[(hist.SKU_ID == r.Replaces_SKU) & (hist.Region == reg)].demand.tail(12).mean()
            for d in tk[tk.Region == reg].Date:
                k = (pd.Period(d, "M") - pd.Period(r.Launch_Date, "M")).n
                c = curve.loc[min(max(k, 0), 23)]
                new_rows.append(dict(SKU_ID=r.SKU_ID, Region=reg, Date=d, P10=base * c.r10, P50=base * c.r50,
                                     P90=base * c.r90, method=f"New launch: ramp of {r.Replaces_SKU} x curve",
                                     h=(pd.Period(d, "M") - pd.Period(FC_START, "M")).n + 1))
    # Very recent launches (< 3 months of history, no predecessor): same ramp curve, scaled so that it
    # matches the months already observed.
    have = set(zip(fc.SKU_ID, fc.Region)) | {(r["SKU_ID"], r["Region"]) for r in new_rows}
    launch = sku.set_index("SKU_ID").Launch_Date
    for (s, reg), tk in test.groupby(["SKU_ID", "Region"]):
        if (s, reg) in have:
            continue
        hh = hist[(hist.SKU_ID == s) & (hist.Region == reg) & hist.demand.notna()]
        if len(hh) == 0:
            continue
        ks = [(pd.Period(d, "M") - pd.Period(launch[s], "M")).n for d in hh.Date]
        level = hh.demand.mean() / max(np.mean([curve.loc[min(max(k, 0), 23), "r50"] for k in ks]), 1e-6)
        for d in tk.Date:
            k = (pd.Period(d, "M") - pd.Period(launch[s], "M")).n
            c = curve.loc[min(max(k, 0), 23)]
            new_rows.append(dict(SKU_ID=s, Region=reg, Date=d, P10=level * c.r10, P50=level * c.r50,
                                 P90=level * c.r90, method="Recent launch: ramp curve fitted to first months",
                                 h=(pd.Period(d, "M") - pd.Period(FC_START, "M")).n + 1))
    fc = pd.concat([fc[~fc.SKU_ID.isin(sku[sku.Lifecycle_Status == "Planned Launch"].SKU_ID)],
                    pd.DataFrame(new_rows)], ignore_index=True)

    # ---------------- known events in the forecast window ----------------
    sf = strike_factor(hist)
    cust_t = test.set_index(["SKU_ID", "Region", "Date"]).Customer_Name
    fc["Customer_Name"] = [cust_t.get(k) for k in zip(fc.SKU_ID, fc.Region, fc.Date)]
    for _, e in events[(events.Event_Type == "Customer Event") & (events.start_month >= FC_START)].iterrows():
        cust, reg = [x.strip() for x in e.Scope_Value.split("|")]
        m = (fc.Customer_Name == cust) & (fc.Region == reg) & fc.Date.between(e.start_month, e.end_month)
        fc.loc[m, ["P10", "P50", "P90"]] *= sf
        fc.loc[m, "method"] += f" x {sf:.2f} (customer shutdown, measured on 2023 Nexon strike)"

    # ---------------- final assembly ----------------
    out = test.merge(fc.drop(columns=["Customer_Name"]), on=["SKU_ID", "Region", "Date"], how="left")
    miss = out.P50.isna()
    if miss.any():
        log(f"WARNING {miss.sum()} test rows without model forecast -> family-region median")
        fam_med = out.groupby(["Product_Family", "Region", "Date"]).P50.transform("median")
        for c in ["P10", "P50", "P90"]:
            out.loc[miss, c] = fam_med[miss].fillna(0)
        out.loc[miss, "method"] = "Fallback: family-region median"
    out["P10"] = np.minimum(out.P10, out.P50)
    out["P90"] = np.maximum(out.P90, out.P50)
    out["Units_Sold_Forecast"] = np.round(out.P50).astype(int).clip(lower=0)
    # revenue: last 2026 list price x announced increases (4.5% 2027, 4.0% 2028)
    last_price = hist[hist.Unit_Price_USD > 0].sort_values("Date").groupby("SKU_ID").Unit_Price_USD.last()
    fam_price = hist[hist.Unit_Price_USD > 0].groupby("Product_Family").Unit_Price_USD.median()
    pr = out.SKU_ID.map(last_price)
    pr = pr.fillna(out.SKU_ID.map(sku.set_index("SKU_ID").Replaces_SKU).map(last_price)).fillna(
        out.Product_Family.map(fam_price))
    yr = out.Date.str[:4].astype(int)
    out["Unit_Price_Fcst"] = pr * np.where(yr >= 2027, 1.045, 1.0) * np.where(yr >= 2028, 1.04, 1.0)
    out["Revenue_P50"] = out.P50 * out.Unit_Price_Fcst
    out.to_parquet(OUT / "forecast.parquet", index=False)
    sub = out[["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]]
    sub.to_csv(OUT / "submission.csv", index=False)

    # ---------------- what-if scenarios (model re-run with shocked macro path) ----------------
    scen = []
    base_agg = None
    for name, col, delta in [("Base", None, 0), ("PMI -3", 0, -3), ("PMI +3", 0, 3),
                             ("New vehicle orders -5", 1, -5), ("EV adoption +10", 5, 10)]:
        Pp = P
        if col is not None:
            import copy
            Pp = copy.copy(P)
            Pp.macro = P.macro.copy()
            Pp.macro[o + 1:, col] += delta
        frs, comp, p50s, _ = predict(Pp)
        d = pd.DataFrame({"Date": np.array(P.months)[frs.t],
                          "Product_Family": P.static.family.values[frs.series].astype(str),
                          "Region": P.keys.Region.values[frs.series], "units": p50s})
        a = d.groupby(["Date", "Product_Family", "Region"]).units.sum().reset_index()
        a["scenario"] = name
        scen.append(a)
    pd.concat(scen).to_parquet(OUT / "scenarios.parquet", index=False)

    meta = dict(route=route, conformal_adjustment=adj, coverage=cov, strike_factor=sf,
                backtest_overall=overall.reset_index().to_dict("records"),
                final_wape=float(wape(bt.y_true, bt.final)),
                baseline_wape=float(wape(bt.y_true, bt.seasonal_naive)),
                n_test_rows=int(len(out)), n_missing_before_fallback=int(miss.sum()))
    (OUT / "model_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    return out, bt, meta


def _class_of(P, prof):
    m = dict(zip(zip(prof.SKU_ID, prof.Region), prof.demand_class))
    return [m.get(k, "smooth") for k in zip(P.keys.SKU_ID, P.keys.Region)]
