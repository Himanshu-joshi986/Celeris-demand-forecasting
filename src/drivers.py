"""Workstream 3 (Advanced/Expert) - which macro indicator leads which family, at what lag,
and is that lag stable over time? Plus the EV-shift analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import OUT, TRAIN_END
from .features import MACRO_COLS

LEVEL_AS_IS = {"Auto_Production_YoY_Pct"}   # already a growth rate
WINDOWS = {"Full 2020-2026": ("2020-01", TRAIN_END), "2020-2022": ("2020-01", "2022-12"),
           "2023-2026": ("2023-01", TRAIN_END)}


def lead_lag(hist: pd.DataFrame, macro: pd.DataFrame, max_lag=12):
    fam = hist.groupby(["Product_Family", "Date"]).demand.sum().unstack(0).sort_index()
    yoy = np.log(fam / fam.shift(12))
    m = macro.set_index("Date")[MACRO_COLS]
    mx = m.copy()
    for c in MACRO_COLS:
        if c not in LEVEL_AS_IS:
            mx[c] = m[c] - m[c].shift(12)
    rows = []
    for f in yoy.columns:
        for c in MACRO_COLS:
            for L in range(0, max_lag + 1):
                x = mx[c].shift(L).reindex(yoy.index)
                for w, (a, b) in WINDOWS.items():
                    sel = (yoy.index >= a) & (yoy.index <= b)
                    d = pd.concat([yoy[f][sel], x[sel]], axis=1).dropna()
                    if len(d) > 12:
                        rows.append(dict(family=f, indicator=c, lag=L, window=w, corr=d.corr().iloc[0, 1], n=len(d)))
    ll = pd.DataFrame(rows)
    best = (ll.assign(a=ll["corr"].abs()).sort_values("a", ascending=False)
            .groupby(["family", "indicator", "window"]).head(1).drop(columns="a"))
    piv = best.pivot_table(index=["family", "indicator"], columns="window", values=["lag", "corr"])
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv.reset_index()
    piv["lag_stable"] = (piv["lag_2020-2022"] - piv["lag_2023-2026"]).abs() <= 2
    piv["sign_stable"] = np.sign(piv["corr_2020-2022"]) == np.sign(piv["corr_2023-2026"])
    ll.to_csv(OUT / "drivers_leadlag.csv", index=False)
    piv.to_csv(OUT / "drivers_best_lag.csv", index=False)
    return ll, piv


def ev_shift(hist: pd.DataFrame, macro: pd.DataFrame):
    d = hist.groupby([hist.Date.str[:4].rename("Year"), "Powertrain_Application"]).demand.sum().unstack()
    share = d.div(d.sum(1), axis=0)
    ev = macro.groupby(macro.Date.str[:4]).EV_Adoption_Index.mean()
    out = share.join(ev.rename("EV_Adoption_Index"))
    out.to_csv(OUT / "ev_shift.csv")
    return out


def run_drivers(hist, macro):
    ll, piv = lead_lag(hist, macro)
    ev = ev_shift(hist, macro)
    return ll, piv, ev
