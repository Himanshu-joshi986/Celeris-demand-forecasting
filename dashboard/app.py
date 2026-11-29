"""Celeris Planning Control Tower - Streamlit dashboard.

Run:  streamlit run dashboard/app.py
Reads only pipeline outputs in outputs/ (produced by `python run.py`), no hand-typed numbers.
"""
from __future__ import annotations

import io
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

OUT = Path(__file__).resolve().parents[1] / "outputs"
FC_START = "2026-11"
BT_COLS = ["SKU_ID", "Region", "Date", "Product_Family", "Sales_Channel", "h", "y_true", "final", "seasonal_naive",
           "ma12"]

# ---- palette (validated reference instance: categorical order, sequential blue, status) ----
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
HIST_C, FC_C, BAND_C = "#2a78d6", "#eb6834", "rgba(235,104,52,0.18)"
SEQ = ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = [[0, "#2a78d6"], [0.5, "#f0efec"], [1, "#e34948"]]
GRID = "rgba(128,128,128,0.18)"

st.set_page_config(page_title="Celeris Planning Control Tower", layout="wide", page_icon="📈")


def style(fig, h=380, legend=True):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="top", y=-0.2, x=0) if legend else None,
                      showlegend=legend, font=dict(size=12), colorway=SERIES)
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def mark_forecast(fig):
    fig.add_vrect(x0=FC_START, x1="2028-05", fillcolor="rgba(128,128,128,0.07)", line_width=0)
    fig.add_vline(x=FC_START, line_dash="dot", line_color="gray")
    fig.add_annotation(x=FC_START, y=1, yref="paper", text="  Forecast →", showarrow=False, xanchor="left",
                       font=dict(color="gray"))
    return fig


# ---------------------------------------------------------------------------------------------
# cache_resource: one shared read-only copy (cache_data would unpickle every table on each click)
@st.cache_resource(show_spinner="Loading pipeline outputs...")
def load():
    need = ["history.parquet", "forecast.parquet", "anomaly_register.csv", "dq_issues.csv", "dq_report.json"]
    missing = [f for f in need if not (OUT / f).exists()]
    if missing:
        return None, missing
    d = dict(
        hist=pd.read_parquet(OUT / "history.parquet"),
        fc=pd.read_parquet(OUT / "forecast.parquet"),
        reg=pd.read_csv(OUT / "anomaly_register.csv", low_memory=False),
        issues=pd.read_csv(OUT / "dq_issues.csv"),
        dq=json.loads((OUT / "dq_report.json").read_text()),
    )
    opt = {"bt": "backtest_predictions.parquet", "acc": "backtest_accuracy.csv", "summ": "backtest_summary.csv",
           "imp": "feature_importance.csv", "ll": "drivers_leadlag.csv", "best": "drivers_best_lag.csv",
           "scen": "scenarios.parquet", "prof": "series_profile.csv", "ev": "ev_shift.csv",
           "curve": "succession_curve.csv", "lostv": "lost_rule_validation.csv"}
    for k, f in opt.items():
        p = OUT / f
        if p.exists():
            d[k] = pd.read_parquet(p, columns=BT_COLS if k == "bt" else None) if f.endswith("parquet")                 else pd.read_csv(p)
    if "bt" in d and "prof" in d:
        d["bt"] = d["bt"].merge(d["prof"][["SKU_ID", "Region", "Customer_Name"]], on=["SKU_ID", "Region"], how="left")
    mp = OUT / "model_meta.json"
    d["meta"] = json.loads(mp.read_text()) if mp.exists() else {}
    d["sku"] = pd.read_csv(OUT / "clean" / "sku_master_clean.csv", dtype=str)
    return d, []


D, missing = load()
if D is None:
    st.error(f"Pipeline outputs missing: {missing}. Run `python run.py` first.")
    st.stop()

hist, fc, reg = D["hist"], D["fc"], D["reg"]

# ---------------------------------------------------------------------------------------------
# Shared filters (apply to both the training-data and the prediction parts)
st.sidebar.title("Filters")
st.sidebar.caption("Shared by every view")


def ms(label, options):
    return st.sidebar.multiselect(label, sorted([o for o in options if isinstance(o, str)]))


f_fam = ms("Product family", hist.Product_Family.unique())
sku_opts = hist[hist.Product_Family.isin(f_fam)].SKU_ID.unique() if f_fam else hist.SKU_ID.unique()
f_sku = ms("SKU", set(sku_opts) | (set(fc.SKU_ID) if not f_fam else set(fc[fc.Product_Family.isin(f_fam)].SKU_ID)))
f_reg = ms("Region", hist.Region.unique())
f_ch = ms("Sales channel", hist.Sales_Channel.unique())
f_cu = ms("Customer", hist.Customer_Name.unique())


def filt(df, fam="Product_Family", sku="SKU_ID", region="Region", ch="Sales_Channel", cu="Customer_Name"):
    m = pd.Series(True, index=df.index)
    for vals, col in [(f_fam, fam), (f_sku, sku), (f_reg, region), (f_ch, ch), (f_cu, cu)]:
        if vals and col in df.columns:
            m &= df[col].isin(vals)
    return df[m]


H, F = filt(hist), filt(fc)
active = [x for x in [f_fam, f_sku, f_reg, f_ch, f_cu] if x]
st.sidebar.markdown(f"**{len(H.groupby(['SKU_ID', 'Region'])):,}** series in selection")
if D.get("meta"):
    m = D["meta"]
    st.sidebar.metric("Backtest WAPE (19-month horizon)", f"{m['final_wape']:.1%}",
                      f"{m['final_wape'] - m['baseline_wape']:+.1%} vs seasonal naive", delta_color="inverse")

st.title("Celeris Automobili - Demand Planning Control Tower")
st.caption("History Jan 2019 - Oct 2026 (cleaned, stockout-corrected) · Forecast Nov 2026 - May 2028 · "
           "all figures read from pipeline outputs")

tabs = st.tabs(["Executive overview", "Data health", "Demand explorer", "Anomaly monitor", "Forecast & accuracy",
                "Macro lead/lag", "What-if", "Procurement (P90)", "Lifecycle", "Stockouts & lost sales",
                "Exceptions", "Download"])


class EmptyView(Exception):
    """Raised inside a view when the selection leaves nothing more to show."""


@contextmanager
def view(tab, needs_history=False, needs_forecast=False):
    """Render a tab; a filter combination with no data shows a message instead of an error."""
    with tab:
        if needs_history and H.empty:
            st.info("No sales history for this selection (for example a planned launch such as PMP-020). "
                    "See the **Lifecycle** and **Forecast & accuracy** views, or widen the filters.")
            yield False
            return
        if needs_forecast and F.empty:
            st.info("No forecast rows for this selection. Widen the filters.")
            yield False
            return
        try:
            yield True
        except EmptyView as e:
            st.info(str(e))
        except Exception as e:  # never show a stack trace to a planner
            st.warning(f"This view cannot be drawn for the current selection ({type(e).__name__}). "
                       "Widen the filters.")


def timeline(H, F, value="units"):
    if value == "units":
        h = H.groupby("Date").agg(shipped=("shipped", "sum"), demand=("demand", "sum")).reset_index()
        f = F.groupby("Date")[["P10", "P50", "P90"]].sum().reset_index()
    else:
        h = H.assign(rev=H.demand * H.Unit_Price_USD).groupby("Date").agg(demand=("rev", "sum"),
                                                                           shipped=("Revenue_USD", "sum")).reset_index()
        F2 = F.assign(r10=F.P10 * F.Unit_Price_Fcst, r50=F.P50 * F.Unit_Price_Fcst, r90=F.P90 * F.Unit_Price_Fcst)
        f = F2.groupby("Date")[["r10", "r50", "r90"]].sum().reset_index()
        f.columns = ["Date", "P10", "P50", "P90"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f.Date, y=f.P90, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=f.Date, y=f.P10, fill="tonexty", fillcolor=BAND_C, line=dict(width=0),
                             name="P10-P90 range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=h.Date, y=h.demand, name="Unconstrained demand (history)",
                             line=dict(color=HIST_C, width=2)))
    if value == "units":
        fig.add_trace(go.Scatter(x=h.Date, y=h.shipped, name="Shipped (constrained)",
                                 line=dict(color="#8a8984", width=1.5, dash="dot")))
    # join line so the forecast visibly continues the history
    if len(h) and len(f):
        fig.add_trace(go.Scatter(x=[h.Date.iloc[-1], f.Date.iloc[0]], y=[h.demand.iloc[-1], f.P50.iloc[0]],
                                 line=dict(color=FC_C, width=2, dash="dash"), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=f.Date, y=f.P50, name="Forecast P50", line=dict(color=FC_C, width=2, dash="dash")))
    fig.update_traces(mode="lines")
    return mark_forecast(style(fig, 420))


# ============================== 1. Executive overview ========================================
with view(tabs[0]) as ok:
    if ok:
        last19 = H[H.Date >= "2025-04"]
        u_f, u_h = F.P50.sum(), last19.demand.sum()
        r_f = (F.P50 * F.Unit_Price_Fcst).sum()
        r_h = (last19.demand * last19.Unit_Price_USD).sum()
        c = st.columns(4)
        c[0].metric("Forecast units, next 19 months", f"{u_f:,.0f}", f"{u_f / u_h - 1:+.1%} vs last 19 months" if u_h else "new: no history")
        c[1].metric("Forecast revenue, next 19 months", f"${r_f / 1e6:,.1f}M", f"{r_f / r_h - 1:+.1%}" if r_h else None)
        c[2].metric("P10 - P90 units", f"{F.P10.sum() / 1e6:,.2f}M - {F.P90.sum() / 1e6:,.2f}M",
                    help="Sum of series-level quantiles (conservative range)")
        c[3].metric("Series forecast", f"{len(F.groupby(['SKU_ID', 'Region'])):,}",
                    f"{(F.groupby(['SKU_ID', 'Region']).P50.sum() == 0).sum()} at zero (EOL / lost)", delta_color="off")
        a, b = st.columns(2)
        a.plotly_chart(timeline(H, F).update_layout(title="Units: history -> forecast"))
        b.plotly_chart(timeline(H, F, "revenue").update_layout(title="Revenue (USD): history -> forecast"))
        st.subheader("Mix - last 12 months of history vs 19-month forecast")
        cols = st.columns(3)
        for col, dim in zip(cols, ["Product_Family", "Region", "Sales_Channel"]):
            h12 = H[H.Date >= "2025-11"].groupby(dim).demand.sum()
            f19 = F.groupby(dim).P50.sum()
            mix = pd.DataFrame({"History (12m)": h12 / h12.sum(), "Forecast (19m)": f19 / f19.sum()}).fillna(0)
            mix = mix.sort_values("Forecast (19m)")
            fig = go.Figure()
            for i, s in enumerate(mix.columns):
                fig.add_trace(go.Bar(y=mix.index, x=mix[s], name=s, orientation="h", marker_color=SERIES[i],
                                     hovertemplate="%{y}: %{x:.1%}<extra>" + s + "</extra>"))
            fig.update_layout(barmode="group", title=dim.replace("_", " "), xaxis_tickformat=".0%")
            col.plotly_chart(style(fig, 360))

# ============================== 2. Data health ===============================================
with view(tabs[1]) as ok:
    if ok:
        iss = D["issues"]
        fixed = iss[~iss.category.isin(["Info", "Check"])]
        c = st.columns(4)
        b, a = D["dq"]["before"]["train"], D["dq"]["after"]["train"]
        c[0].metric("Raw train rows", f"{b['rows']:,}")
        c[1].metric("Clean rows (1 per Date-SKU-Region)", f"{a['rows']:,}", f"{a['rows'] - b['rows']:,}")
        c[2].metric("Issue types fixed", f"{(fixed.rows_affected > 0).sum()}")
        c[3].metric("Row-level fixes", f"{fixed.rows_affected.sum():,}")
        fig = px.bar(fixed[fixed.rows_affected > 0].sort_values("rows_affected"), x="rows_affected", y="issue",
                     color="file", orientation="h", color_discrete_sequence=SERIES,
                     hover_data=["action"], title="Issues by type and file (rows affected)")
        st.plotly_chart(style(fig, 620))
        st.subheader("Before vs after cleaning - distinct values")
        dist = pd.DataFrame({"Before": b.get("distinct", {}), "After": a.get("distinct", {})})
        dist["Expected"] = {"SKU_ID": "~600", "Region": "6", "Sales_Channel": "4", "Customer_Name": "12",
                            "Date": "94 months"}
        st.dataframe(dist, width="stretch")
        st.subheader("Full data-quality log")
        st.dataframe(iss, width="stretch", hide_index=True)
        st.caption("Machine-readable versions: outputs/dq_report.json, outputs/dq_issues.csv")

# ============================== 3. Demand explorer ===========================================
with view(tabs[2], needs_history=True) as ok:
    if ok:
        st.caption("Drill down family -> SKU -> region -> customer (click a tile). Last 24 months of demand.")
        @st.cache_data(show_spinner=False, max_entries=30)
        def treemap(fam, sku, region, ch, cu):
            """Slowest chart of the app; the arguments (the filter values) are the cache key."""
            tm = H[H.Date >= "2024-11"].groupby(["Product_Family", "SKU_ID", "Region", "Customer_Name"]).demand.sum()
            tm = tm[tm > 0].reset_index()
            return px.treemap(tm, path=[px.Constant("All"), "Product_Family", "SKU_ID", "Region", "Customer_Name"],
                              values="demand", color_discrete_sequence=SERIES)

        fig = treemap(f_fam, f_sku, f_reg, f_ch, f_cu)
        st.plotly_chart(style(fig, 520, legend=False))
        a, b = st.columns(2)
        sea = H[H.Date < FC_START].assign(Year=H.Date.str[:4], Month=H.Date.str[5:].astype(int))
        piv = sea.groupby(["Year", "Month"]).demand.sum().unstack()
        piv = piv.div(piv.mean(1), axis=0)
        fig = px.imshow(piv, color_continuous_scale=SEQ, aspect="auto", text_auto=".2f",
                        title="Seasonality: month / yearly average")
        a.plotly_chart(style(fig, 380, legend=False))
        z = H.assign(zero=H.demand.eq(0), miss=H.demand.isna()).groupby("Date")[["zero", "miss"]].mean().reset_index()
        fig = go.Figure([go.Scatter(x=z.Date, y=z.zero, name="Zero-order months", line=dict(color=SERIES[0], width=2)),
                         go.Scatter(x=z.Date, y=z.miss, name="Missing months", line=dict(color=SERIES[1], width=2))])
        fig.update_layout(title="Share of series with zero / missing months", yaxis_tickformat=".0%")
        b.plotly_chart(style(fig, 380))
        if "prof" in D:
            pr = filt(D["prof"].merge(D["sku"][["SKU_ID", "Product_Family", "Launch_Date", "EOL_Date",
                                                 "Lifecycle_Status", "Powertrain_Application"]], on="SKU_ID"))
            a, b = st.columns(2)
            fig = px.histogram(pr, x="demand_class", color="cycle", barmode="group",
                               color_discrete_sequence=SERIES, title="Demand class (ADI/CV²) by ordering cycle (months)")
            a.plotly_chart(style(fig, 340))
            if "ev" in D:
                ev = D["ev"]
                fig = go.Figure()
                for i, c_ in enumerate([c for c in ["Universal", "ICE", "EV"] if c in ev.columns]):
                    fig.add_trace(go.Bar(x=ev.Year.astype(str), y=ev[c_], name=c_, marker_color=SERIES[i]))
                fig.update_layout(barmode="stack", yaxis_tickformat=".0%", title="Lifecycle of the EV shift: unit share")
                b.plotly_chart(style(fig, 340))
            st.dataframe(pr[["SKU_ID", "Region", "Customer_Name", "demand_class", "cycle", "zero_share_24m",
                             "months_since_order", "Lifecycle_Status", "Launch_Date", "EOL_Date",
                             "Powertrain_Application"]], width="stretch", hide_index=True, height=300)

# ============================== 4. Anomaly monitor ===========================================
with view(tabs[3], needs_history=True) as ok:
    if ok:
        R = reg.copy()
        R = R[R.Date.notna()]
        cats = st.multiselect("Category", sorted(R.category.unique()), default=sorted(R.category.unique()))
        R = R[R.category.isin(cats)]
        Rf = R[R.SKU_ID.isin(H.SKU_ID.unique()) | (R.SKU_ID == "ALL")]
        if f_reg:
            Rf = Rf[Rf.Region.isin(f_reg) | (Rf.Region == "ALL")]
        c = st.columns(3)
        c[0].metric("Register entries (selection)", f"{len(Rf):,}")
        c[1].metric("Data errors fixed", f"{(Rf.category == 'Data error').sum():,}")
        c[2].metric("Real events modelled / excluded", f"{Rf.category.str.startswith('Real').sum():,}")
        ts = H.groupby("Date").demand.sum().reset_index()
        pts = Rf[Rf.scope == "row"].merge(H[["Date", "SKU_ID", "Region", "demand"]], on=["Date", "SKU_ID", "Region"])
        pts = pts.groupby(["Date", "type"]).size().reset_index(name="n").merge(ts, on="Date")
        fig = go.Figure(go.Scatter(x=ts.Date, y=ts.demand, name="Demand", line=dict(color="#8a8984", width=2)))
        top = pts.groupby("type").n.sum().sort_values(ascending=False).index[:8]
        for i, t in enumerate(top):
            p = pts[pts.type == t]
            fig.add_trace(go.Scatter(x=p.Date, y=p.demand, mode="markers", name=t[:45],
                                     marker=dict(size=np.clip(6 + np.sqrt(p.n), 8, 22), color=SERIES[i],
                                                 line=dict(color="white", width=2)),
                                     customdata=p.n, hovertemplate="%{x}: %{customdata} rows<extra>" + t + "</extra>"))
        seg = Rf[Rf.scope == "segment"]
        for _, s in seg.drop_duplicates("type").iterrows():
            fig.add_vline(x=s.Date, line_dash="dot", line_color="rgba(128,128,128,0.4)")
        fig.update_layout(title="Flagged points on the demand series (marker size = rows flagged that month)")
        st.plotly_chart(style(fig, 440))
        a, b = st.columns([1, 2])
        cnt = Rf.groupby(["category", "type"]).size().reset_index(name="entries").sort_values("entries", ascending=False)
        a.dataframe(cnt, hide_index=True, width="stretch", height=420)
        b.dataframe(Rf[["anomaly_id", "Date", "SKU_ID", "Region", "Customer_Name", "type", "category", "reason",
                        "action", "value_before", "value_after"]].head(5000), hide_index=True,
                    width="stretch", height=420)

# ============================== 5. Forecast & accuracy =======================================
with view(tabs[4]) as ok:
    if ok:
        st.plotly_chart(timeline(H, F).update_layout(title="Forecast vs history (selection)"))
        if "bt" in D:
            B = filt(D["bt"])
            if B.empty:
                raise EmptyView("No backtest rows for this selection (no history before the backtest origins, "
                                "e.g. a new launch). The forecast above uses the successor ramp curve - see Lifecycle.")

            def w(g, col):
                return np.abs(g.y_true - g[col]).sum() / max(g.y_true.sum(), 1e-9)

            def bi(g, col):
                return (g[col] - g.y_true).sum() / max(g.y_true.sum(), 1e-9)
            c = st.columns(4)
            c[0].metric("Backtest WAPE - final", f"{w(B, 'final'):.1%}")
            c[1].metric("Seasonal naive", f"{w(B, 'seasonal_naive'):.1%}")
            c[2].metric("Moving average 12m", f"{w(B, 'ma12'):.1%}")
            c[3].metric("Bias - final", f"{bi(B, 'final'):+.1%}")
            st.caption("Rolling-origin backtest: 3 origins (Mar-24, Sep-24, Mar-25), each forecast 19 months ahead, "
                       "scored on unconstrained demand.")
            a, b = st.columns(2)
            for col_, dim in zip([a, b], ["Product_Family", "Region"]):
                t = B.groupby(dim)[["y_true", "final", "seasonal_naive"]].apply(lambda g: pd.Series({"Final": w(g, "final"), "Seasonal naive":
                                         w(g, "seasonal_naive"), "Bias": bi(g, "final")})).reset_index()
                fig = go.Figure([go.Bar(x=t[dim], y=t["Final"], name="Final model", marker_color=SERIES[0]),
                                 go.Bar(x=t[dim], y=t["Seasonal naive"], name="Seasonal naive",
                                        marker_color="#b9b8b2")])
                fig.update_layout(barmode="group", title=f"WAPE by {dim.replace('_', ' ').lower()}",
                                  yaxis_tickformat=".0%")
                col_.plotly_chart(style(fig, 340))
            t = B.groupby("h")[["y_true", "final", "seasonal_naive"]].apply(lambda g: pd.Series({"WAPE": w(g, "final"), "Bias": bi(g, "final"),
                                                          "Naive": w(g, "seasonal_naive")})).reset_index()
            a, b = st.columns(2)
            fig = go.Figure([go.Scatter(x=t.h, y=t.WAPE, name="Final model", line=dict(color=SERIES[0], width=2)),
                             go.Scatter(x=t.h, y=t.Naive, name="Seasonal naive", line=dict(color="#8a8984", width=2,
                                                                                             dash="dot"))])
            fig.update_layout(title="WAPE by horizon (months ahead)", yaxis_tickformat=".0%")
            a.plotly_chart(style(fig, 320))
            fig = go.Figure(go.Bar(x=t.h, y=t.Bias, marker_color=np.where(t.Bias > 0, SERIES[1], SERIES[0])))
            fig.update_layout(title="Bias by horizon (+ = over-forecast)", yaxis_tickformat=".0%")
            b.plotly_chart(style(fig, 320, legend=False))
            if "summ" in D:
                s = D["summ"][~D["summ"].model.str.endswith("+rules")]
                s = s.groupby("model")[["wape", "bias"]].mean().sort_values("wape").reset_index()
                st.subheader("Model comparison (mean over backtest origins, all series)")
                st.dataframe(s.style.format({"wape": "{:.1%}", "bias": "{:+.1%}"}), hide_index=True,
                             width="stretch")
                lv = D.get("lostv")
                txt = ""
                if lv is not None and lv.flagged.sum():
                    txt = (f" Validated separately: across {len(lv)} past cut-offs, {lv.flagged.sum()} series met the "
                           f"lost-account rule and {lv.resumed.sum()} of them ordered again within 19 months.")
                st.caption("Business rules (EOL, lost account, before launch) leave the backtest score unchanged "
                           "because those months have no actuals to score: they matter only in the future window "
                           f"({fc.method.str.startswith('Lost').sum()} lost-account and "
                           f"{fc.method.str.startswith('EOL').sum()} post-EOL rows set to 0)." + txt)
            if D.get("meta"):
                st.caption(f"Routing per demand class (picked on backtest): {D['meta'].get('route')} · "
                           f"P10-P90 coverage after conformal calibration: "
                           f"{D['meta']['coverage']['coverage_calibrated']:.0%} (target 80%, raw "
                           f"{D['meta']['coverage']['coverage_raw']:.0%})")
            if "imp" in D:
                im = D["imp"].head(20).sort_values("gain")
                fig = px.bar(im, x="gain", y="feature", orientation="h", color_discrete_sequence=[SERIES[0]],
                             title="Top-20 drivers in the model (gain)")
                st.plotly_chart(style(fig, 520, legend=False))

# ============================== 6. Macro lead/lag ============================================
with view(tabs[5]) as ok:
    if ok:
        if "best" in D:
            best = D["best"]
            win = st.radio("Window", ["Full 2020-2026", "2020-2022", "2023-2026"], horizontal=True)
            a, b = st.columns(2)
            pc = best.pivot(index="family", columns="indicator", values=f"corr_{win}")
            pl = best.pivot(index="family", columns="indicator", values=f"lag_{win}")
            fig = px.imshow(pc, color_continuous_scale=DIVERGING, zmin=-1, zmax=1, aspect="auto", text_auto=".2f",
                            title="Strongest correlation: macro YoY change vs family demand YoY")
            a.plotly_chart(style(fig, 460, legend=False))
            fig = px.imshow(pl, color_continuous_scale=SEQ, aspect="auto", text_auto=True,
                            title="Lead (months) at which the indicator correlates best")
            b.plotly_chart(style(fig, 460, legend=False))
            st.subheader("Is the lag stable over time?")
            st.dataframe(best[["family", "indicator", "lag_2020-2022", "lag_2023-2026", "corr_2020-2022",
                               "corr_2023-2026", "lag_stable", "sign_stable"]].round(2), hide_index=True,
                         width="stretch")
            if "ll" in D:
                fam = st.selectbox("Cross-correlation curve for family", sorted(D["ll"].family.unique()))
                x = D["ll"][(D["ll"].family == fam) & (D["ll"].window == win)]
                fig = px.line(x, x="lag", y="corr", color="indicator", color_discrete_sequence=SERIES,
                              title=f"{fam}: correlation by lead (months)")
                st.plotly_chart(style(fig, 380))

# ============================== 7. What-if ===================================================
with view(tabs[6]) as ok:
    if ok:
        if "scen" in D:
            sc = filt(D["scen"], sku="__", ch="__", cu="__")
            names = [s for s in sc.scenario.unique() if s != "Base"]
            pick = st.selectbox("Scenario (model re-run with a shocked macro path from Nov 2026)", names)
            g = sc[sc.scenario.isin(["Base", pick])].groupby(["scenario", "Date"]).units.sum().unstack(0)
            fig = go.Figure([go.Scatter(x=g.index, y=g["Base"], name="Base", line=dict(color=SERIES[0], width=2)),
                             go.Scatter(x=g.index, y=g[pick], name=pick, line=dict(color=SERIES[1], width=2,
                                                                                    dash="dash"))])
            fig.update_layout(title="Forecast units - base vs scenario")
            st.plotly_chart(style(fig, 380))
            d = sc[sc.scenario.isin(["Base", pick])].groupby(["scenario", "Product_Family"]).units.sum().unstack(0)
            d["Change"] = d[pick] / d["Base"] - 1
            c = st.columns(2)
            c[0].metric("Total change over 19 months", f"{g[pick].sum() / g['Base'].sum() - 1:+.2%}")
            fig = px.bar(d.reset_index(), x="Product_Family", y="Change", color_discrete_sequence=[SERIES[1]],
                         title="Change by family")
            fig.update_layout(yaxis_tickformat=".1%")
            st.plotly_chart(style(fig, 340, legend=False))
            st.caption("Sensitivity comes from the macro features the model learnt; small effects mean history shows "
                       "weak macro links at SKU level (see Macro lead/lag).")

# ============================== 8. Procurement plan ==========================================
with view(tabs[7], needs_forecast=True) as ok:
    if ok:
        months = st.slider("Months to plan", 1, 19, 6)
        win = sorted(F.Date.unique())[:months]
        pp = F[F.Date.isin(win)].groupby(["SKU_ID", "Product_Family"]).agg(
            P50=("P50", "sum"), P90=("P90", "sum"), price=("Unit_Price_Fcst", "mean")).reset_index()
        pp["Safety stock (P90-P50)"] = pp.P90 - pp.P50
        pp["Buy qty (P90)"] = np.ceil(pp.P90)
        pp["Value at P90 (USD)"] = pp["Buy qty (P90)"] * pp.price
        c = st.columns(3)
        c[0].metric("Units to buy (P90)", f"{pp['Buy qty (P90)'].sum():,.0f}")
        c[1].metric("Safety stock units", f"{pp['Safety stock (P90-P50)'].sum():,.0f}")
        c[2].metric("Value at P90", f"${pp['Value at P90 (USD)'].sum() / 1e6:,.1f}M")
        m = F[F.Date.isin(win)].groupby(["Date", "Product_Family"]).P90.sum().reset_index()
        fig = px.bar(m, x="Date", y="P90", color="Product_Family", color_discrete_sequence=SERIES,
                     title="P90 requirement by month and family")
        st.plotly_chart(style(fig, 380))
        st.dataframe(pp.sort_values("Value at P90 (USD)", ascending=False).round(0), hide_index=True,
                     width="stretch", height=380)

# ============================== 9. Lifecycle =================================================
with view(tabs[8]) as ok:
    if ok:
        sk = D["sku"]
        lc = sk[sk.Lifecycle_Status != "Active"]
        st.dataframe(lc[["SKU_ID", "Product_Family", "SKU_Description", "Powertrain_Application", "Launch_Date",
                         "EOL_Date", "Replaces_SKU", "Lifecycle_Status"]], hide_index=True, width="stretch")
        pairs = sk[sk.Lifecycle_Status == "Planned Launch"]
        for _, r in pairs.iterrows():
            ids = [r.Replaces_SKU, r.SKU_ID]
            h = hist[hist.SKU_ID.isin(ids)].groupby(["Date", "SKU_ID"]).demand.sum().reset_index()
            f = fc[fc.SKU_ID.isin(ids)].groupby(["Date", "SKU_ID"]).P50.sum().reset_index()
            fig = go.Figure()
            for i, s in enumerate(ids):
                hh, ff = h[h.SKU_ID == s], f[f.SKU_ID == s]
                fig.add_trace(go.Scatter(x=hh.Date, y=hh.demand, name=f"{s} history", line=dict(color=SERIES[i], width=2)))
                fig.add_trace(go.Scatter(x=ff.Date, y=ff.P50, name=f"{s} forecast",
                                         line=dict(color=SERIES[i], width=2, dash="dash")))
            fig.update_layout(title=f"{r.Replaces_SKU} (EOL) -> {r.SKU_ID} (launch {r.Launch_Date})")
            fig.update_traces(mode="lines")
            fig.update_xaxes(range=["2024-01", "2028-05"])
            st.plotly_chart(mark_forecast(style(fig, 330)))
        if "curve" in D:
            cv = D["curve"].rename(columns={"Unnamed: 0": "k"})
            fig = go.Figure([go.Scatter(x=cv.k, y=cv.r90, line=dict(width=0), showlegend=False),
                             go.Scatter(x=cv.k, y=cv.r10, fill="tonexty", fillcolor="rgba(42,120,214,0.15)",
                                        line=dict(width=0), name="P10-P90 of past launches"),
                             go.Scatter(x=cv.k, y=cv.r50, name="Median ramp", line=dict(color=SERIES[0], width=2))])
            fig.update_layout(title="Successor ramp-up learnt from 6 historical replacements (ratio to predecessor)",
                              xaxis_title="Months since launch")
            st.plotly_chart(style(fig, 330))

# ============================== 10. Stockouts & lost sales ===================================
with view(tabs[9], needs_history=True) as ok:
    if ok:
        so = H[H.stockout_listed | H.stockout_suspected]
        c = st.columns(3)
        c[0].metric("Stockout series-months", f"{len(so):,}", f"{H.stockout_suspected.sum()} detected, not in file",
                    delta_color="off")
        c[1].metric("Demand restored (units)", f"{(so.demand - so.shipped).sum():,.0f}")
        c[2].metric("Lost units (never shipped)", f"{so.lost_units.sum():,.0f}")
        g = H.groupby("Date").agg(shipped=("shipped", "sum"), demand=("demand", "sum")).reset_index()
        g["gap"] = g.demand - g.shipped
        fig = go.Figure([go.Bar(x=g.Date, y=g.gap, name="Unconstrained - shipped", marker_color=SERIES[1])])
        fig.update_layout(title="Demand the supply chain could not serve, by month")
        st.plotly_chart(style(fig, 340, legend=False))
        r = so.groupby("Reason").agg(rows=("SKU_ID", "size"), lost=("lost_units", "sum")).reset_index()
        a, b = st.columns(2)
        a.plotly_chart(style(px.bar(r.sort_values("rows"), x="rows", y="Reason", orientation="h",
                                    color_discrete_sequence=[SERIES[0]], title="Stockouts by reason"), 300, False))
        fr = so.groupby("Product_Family").Fill_Rate_Pct.mean().reset_index()
        b.plotly_chart(style(px.bar(fr, x="Product_Family", y="Fill_Rate_Pct", color_discrete_sequence=[SERIES[0]],
                                    title="Average fill rate in stockout months (%)"), 300, False))

# ============================== 11. Exceptions ===============================================
with view(tabs[10], needs_forecast=True) as ok:
    if ok:
        st.caption("Series that need a planner's attention, ranked by forecast value at risk")
        g = F.groupby(["SKU_ID", "Region", "Product_Family", "Customer_Name"]).agg(
            P50=("P50", "sum"), P10=("P10", "sum"), P90=("P90", "sum"), price=("Unit_Price_Fcst", "mean"),
            method=("method", "first")).reset_index()
        h12 = H[H.Date >= "2025-11"].groupby(["SKU_ID", "Region"]).demand.mean().rename("hist_avg")
        g = g.join(h12, on=["SKU_ID", "Region"])
        g["fc_avg"] = g.P50 / 19
        g["change"] = g.fc_avg / g.hist_avg - 1
        g["uncertainty"] = (g.P90 - g.P10) / g.P50.replace(0, np.nan)
        reasons = []
        for _, r in g.iterrows():
            x = []
            if "EOL" in str(r.method):
                x.append("End of life")
            if "Lost" in str(r.method):
                x.append("Lost account")
            if "New launch" in str(r.method):
                x.append("New launch (no history)")
            if "shutdown" in str(r.method):
                x.append("Customer shutdown in window")
            if pd.notna(r.change) and abs(r.change) > 0.3 and r.P50 > 0:
                x.append(f"Forecast {r.change:+.0%} vs last 12m")
            if pd.notna(r.uncertainty) and r.uncertainty > 2:
                x.append("Very wide P10-P90")
            reasons.append("; ".join(x))
        g["reason"] = reasons
        g["value_at_risk"] = (g.P90 - g.P50) * g.price
        ex = g[g.reason != ""].sort_values("value_at_risk", ascending=False)
        st.metric("Exceptions", f"{len(ex):,}")
        st.dataframe(ex[["SKU_ID", "Region", "Customer_Name", "reason", "hist_avg", "fc_avg", "P10", "P50", "P90",
                         "value_at_risk", "method"]].round(1), hide_index=True, width="stretch", height=520)

# ============================== 12. Download =================================================
with view(tabs[11]) as ok:
    if ok:
        @st.fragment
        def downloads(F, H):
            """Build one file at a time, on request: serialising every table on each click is slow and memory-heavy."""
            files = {"Forecast (selection, P10/P50/P90)": (F, "forecast_selection.csv"),
                     "Clean history (selection)": (H, "history_selection.csv"),
                     "Anomaly register": (reg, "anomaly_register.csv"),
                     "Data-quality issues": (D["issues"], "dq_issues.csv"),
                     "Submission file (all test rows)": (OUT / "submission.csv", "submission.csv")}
            pick = st.selectbox("Choose the file to download", list(files), index=None,
                                placeholder="Select a file to prepare it")
            if pick:
                src, name = files[pick]
                data = src.read_bytes() if isinstance(src, Path) else src.to_csv(index=False).encode()
                st.download_button(f"Download {name} ({len(data) / 1e6:.1f} MB)", data, name, on_click="ignore")

        st.write("Download the data behind the selection.")
        downloads(F, H)
