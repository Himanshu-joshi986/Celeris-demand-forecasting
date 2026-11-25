"""Workstream 4 - Forecasting: baselines, global LightGBM, business rules, backtest, quantiles."""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import BACKTEST_ORIGINS, OUT, SEED
from .features import FEATURES_DROP, Panel, make_rows, training_set

LGB_BASE = dict(learning_rate=0.05, num_leaves=127, min_data_in_leaf=80, feature_fraction=0.8,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, num_threads=0)
N_ROUNDS = 700
FIRST_ORIGIN = "2020-12"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def feat_cols(df):
    return [c for c in df.columns if c not in FEATURES_DROP]


def fit_lgb(train: pd.DataFrame, objective: str, alpha: float | None = None, rounds=N_ROUNDS, sample=None,
            scaled=False, params=None, seed=SEED, drop=()):
    """scaled=True: learn y/scale (ratio to the series' normal level) with weight w*scale.
    For L1/quantile this is the same loss as on raw units (|y-f| = s|y/s-f/s|), but trees can share
    patterns across series of very different size."""
    d = train if sample is None else train.sample(frac=sample, random_state=seed)
    p = dict(LGB_BASE, objective=objective, seed=seed)
    p.update(params or {})
    if objective == "tweedie":
        p.setdefault("tweedie_variance_power", 1.2)
    if objective == "quantile":
        p["alpha"] = alpha
    cols = [c for c in feat_cols(d) if c not in drop]
    y, w = d.y.values, d.w.values
    if scaled:
        y, w = y / d.scale.values, w * d.scale.values
    ds = lgb.Dataset(d[cols], y, weight=w, categorical_feature="auto", free_raw_data=True)
    m = lgb.train(p, ds, num_boost_round=rounds)
    m.scaled_target, m.cols = scaled, cols
    return m


def predict_lgb(m, df: pd.DataFrame) -> np.ndarray:
    f = m.predict(df[m.cols])
    if getattr(m, "scaled_target", False):
        f = f * df.scale.values
    return np.clip(f, 0, None)


# ----------------------------------------------------------------------------------------
# Baselines (vectorised over series)
def baselines(P: Panel, o: int, rows: pd.DataFrame) -> pd.DataFrame:
    si, t = rows.series.values, rows.t.values
    Y = P.Y
    with np.errstate(all="ignore"):
        ma12 = np.nanmean(Y[:, max(0, o - 11):o + 1], axis=1)
    sn = np.where(t - 12 <= o, Y[si, np.minimum(t - 12, o)], Y[si, np.minimum(t - 24, o)])
    sn = np.where(np.isnan(sn), ma12[si], sn)
    # TSB (Teunter-Syntetos-Babai) for intermittent demand: probability x size, flat forecast
    a_p, a_z = 0.2, 0.2
    z = np.full(len(Y), np.nan)
    p = np.full(len(Y), np.nan)
    for j in range(max(0, o - 47), o + 1):
        x = Y[:, j]
        ok = ~np.isnan(x)
        occ = (x > 0) & ok
        p = np.where(ok, np.where(np.isnan(p), occ.astype(float), p + a_p * (occ - p)), p)
        z = np.where(occ, np.where(np.isnan(z), x, z + a_z * (x - z)), z)
    tsb = np.nan_to_num(p * z)
    out = pd.DataFrame({"seasonal_naive": np.nan_to_num(sn), "ma12": np.nan_to_num(ma12[si]), "tsb": tsb[si]})
    return out.clip(lower=0)


# ----------------------------------------------------------------------------------------
# Business rules applied after the model
def apply_rules(P: Panel, o: int, rows: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    si, t = rows.series.values, rows.t.values
    pred = pred.copy()
    eol = P.eol[si]
    pred[~np.isnan(eol) & (t > eol)] = 0                       # rule 5: no sales after EOL
    pred[t < P.launch[si]] = 0                                   # no sales before launch
    cyc = rows.cycle.values
    lost = rows.months_since_order.values >= np.maximum(9, 3 * cyc)
    pred[lost] = 0                                               # lost accounts
    return np.clip(pred, 0, None)


# ----------------------------------------------------------------------------------------
def wape(y, f):
    return float(np.abs(y - f).sum() / max(np.abs(y).sum(), 1e-9))


def bias(y, f):
    return float((f - y).sum() / max(np.abs(y).sum(), 1e-9))


def backtest(P: Panel, prof: pd.DataFrame):
    first = P.midx[FIRST_ORIGIN]
    preds = []
    imps = []
    for ob in BACKTEST_ORIGINS:
        o = P.midx[ob]
        log(f"Backtest origin {ob}: building training set")
        tr = training_set(P, cutoff=o, first_origin=first)
        te = make_rows(P, o, max_t=P.T_end)
        te = te[te.t <= o + 19]
        # evaluate on unconstrained demand (incl. one-offs) - what planners must cover
        te["y_true"] = P.Yraw[te.series.values, te.t.values]
        te = te[~np.isnan(te.y_true)]
        log(f"  train rows {len(tr):,}  test rows {len(te):,}")
        res = baselines(P, o, te)
        m_tw = fit_lgb(tr, "tweedie")
        res["lgb_tweedie"] = np.clip(m_tw.predict(te[feat_cols(te)]), 0, None)
        m_l1 = fit_lgb(tr, "l1")
        res["lgb_l1"] = np.clip(m_l1.predict(te[feat_cols(te)]), 0, None)
        res["lgb_blend"] = 0.5 * res.lgb_tweedie + 0.5 * res.lgb_l1
        for c in ["lgb_tweedie", "lgb_l1", "lgb_blend", "ma12", "tsb"]:
            res[c + "+rules"] = apply_rules(P, o, te, res[c].values)
        if ob == BACKTEST_ORIGINS[-1]:
            # quantile models on the last fold -> conformal calibration of the P10-P90 interval
            log("  quantile models for calibration")
            q10 = fit_lgb(tr, "quantile", 0.1, rounds=400, sample=0.5)
            q90 = fit_lgb(tr, "quantile", 0.9, rounds=400, sample=0.5)
            res["q10_raw"] = np.clip(q10.predict(te[feat_cols(te)]), 0, None)
            res["q90_raw"] = np.clip(q90.predict(te[feat_cols(te)]), 0, None)
        imps.append(pd.DataFrame({"feature": m_tw.feature_name(), "gain": m_tw.feature_importance("gain"),
                                  "fold": ob}))
        res = pd.concat([te[["series", "t", "h", "y_true", "cycle", "months_since_order", "nz_mean12",
                             "mean12"]].reset_index(drop=True), res.reset_index(drop=True)], axis=1)
        res["origin"] = ob
        preds.append(res)
    bt = pd.concat(preds, ignore_index=True)
    k = P.keys
    bt["SKU_ID"] = k.SKU_ID.values[bt.series]
    bt["Region"] = k.Region.values[bt.series]
    bt["Date"] = np.array(P.months)[bt.t]
    st = P.static
    bt["Product_Family"] = st.family.values[bt.series].astype(str)
    bt["Sales_Channel"] = st.channel.values[bt.series].astype(str)
    bt = bt.merge(prof[["SKU_ID", "Region", "demand_class"]], on=["SKU_ID", "Region"], how="left")
    imp = pd.concat(imps).groupby("feature").gain.mean().sort_values(ascending=False).reset_index()
    return bt, imp


def choose_model(bt: pd.DataFrame):
    models = [c for c in bt.columns if c in ("seasonal_naive", "ma12", "tsb", "lgb_tweedie", "lgb_l1", "lgb_blend")
              or c.endswith("+rules")]
    rows = []
    for m in models:
        for ob, g in bt.groupby("origin"):
            rows.append(dict(model=m, origin=ob, wape=wape(g.y_true, g[m]), bias=bias(g.y_true, g[m])))
    summ = pd.DataFrame(rows)
    overall = summ.groupby("model")[["wape", "bias"]].mean().sort_values("wape")
    # per demand class: pick the best model+rules variant (data-driven routing)
    cand = [m for m in models if m.endswith("+rules")]
    route = {}
    for cls, g in bt.groupby("demand_class"):
        route[cls] = min(cand, key=lambda m: wape(g.y_true, g[m]))
    bt["final"] = [r[route.get(c, "lgb_blend+rules")] for r, c in zip(bt.to_dict("records"), bt.demand_class)]
    return summ, overall, route, bt


def conformal(bt: pd.DataFrame):
    """Normalised CQR on the last fold: widen [q10,q90] so that 80% of outcomes fall inside, per horizon band."""
    g = bt[bt.origin == BACKTEST_ORIGINS[-1]].copy()
    lo = np.minimum(g.q10_raw, g.final)
    hi = np.maximum(g.q90_raw, g.final)
    scale = g.mean12.fillna(0).values + 1
    e = np.maximum((lo - g.y_true) / scale, (g.y_true - hi) / scale)
    g["band"] = pd.cut(g.h, [0, 6, 12, 19], labels=["1-6", "7-12", "13-19"])
    adj = {}
    for b, x in zip(g.band, e):
        adj.setdefault(b, []).append(x)
    adj = {str(b): float(np.quantile(v, 0.8)) for b, v in adj.items()}
    cov_raw = float(((g.y_true >= lo) & (g.y_true <= hi)).mean())
    q = g.band.astype(str).map(adj).values
    lo2, hi2 = np.clip(lo - q * scale, 0, None), hi + q * scale
    cov_cal = float(((g.y_true >= lo2) & (g.y_true <= hi2)).mean())
    return adj, dict(coverage_raw=cov_raw, coverage_calibrated=cov_cal, target=0.8)


def accuracy_tables(bt: pd.DataFrame, col="final"):
    out = []
    for dim in ["Product_Family", "Region", "h", "demand_class", "Sales_Channel"]:
        for v, g in bt.groupby(dim):
            out.append(dict(dimension=dim, value=str(v), wape=wape(g.y_true, g[col]), bias=bias(g.y_true, g[col]),
                            wape_baseline=wape(g.y_true, g["seasonal_naive"]), actual=float(g.y_true.sum())))
    return pd.DataFrame(out)
