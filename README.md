# Celeris Automobili - Demand Forecasting & Planning Control Tower

An end-to-end pipeline that cleans a messy ERP extract, separates data errors from real business
events, estimates unconstrained demand, forecasts 600 SKUs x 6 regions for Nov 2026 - May 2028
(P10/P50/P90), and serves a planner dashboard.

**Live dashboard:** https://celeris-demand-forecasting-klycatrp3kz25dnsqds3v5.streamlit.app/  ·  **Code:** https://github.com/Himanshu-joshi986/Celeris-demand-forecasting

## Results at a glance

| | |
|---|---|
| Raw train rows → clean rows | 248,248 → 244,566 (exactly one row per Date-SKU-Region) |
| Data-quality issue types found and logged | 41 (machine-readable: `outputs/dq_report.json`, `outputs/dq_issues.csv`) |
| Anomaly register | 17,929 entries, each marked **Data error (fixed)** or **Real event (modelled / excluded)** |
| Backtest WAPE, 19-month horizon, 3 rolling origins | **28.0 %** vs 36.0 % seasonal naive (−22 % error), bias −2 % |
| P10-P90 interval coverage (backtest, after conformal calibration) | 80 % (target 80 %, raw quantile models 76.5 %) |
| Test rows forecast | 58,219 / 58,219, non-negative integers, no blanks |
| Dashboard | 5 required + 7 optional views, one shared filter bar, history → forecast on one timeline |

## Coverage of the brief (every tier)

| Workstream | Core | Advanced | Expert |
|---|---|---|---|
| 1. Cleaning | Profiling, label/date standardisation, de-dup, 1 row per key | units × price = revenue reconciled; unit, cents and EUR errors fixed; missing ≠ zero; macro cleaned | One command (`python run.py`), 29 pytest tests, JSON data-quality report |
| 2. Anomalies | Register with error vs real event, reason, action | Structural breaks, pre-buy before price rises, holidays, listed + **unlisted** stockouts → unconstrained demand | Ordering-cycle changes, customer switches, lost accounts, master-data contradictions |
| 3. Features & drivers | Calendar, lags, rolling stats, ADI/CV² class | Lead/lag per family and indicator; event + lifecycle features | Lag stability 2020-22 vs 2023-26; EV shift |
| 4. Forecasting | Seasonal naive + MA12 + LightGBM, time-based backtest | TSB (intermittent), global LightGBM, rolling origin with 19-month horizon | Launches via `Replaces_SKU`, EOL, Orion shutdown in window, P10/P50/P90, bottom-up coherent hierarchy |
| 5. Dashboard | 5 required views | + 7 optional views | All 7 optional views, deployed on Streamlit Community Cloud |

## Quick start

```bash
pip install -r requirements.txt
python run.py                      # full pipeline, ~20-30 min on a laptop CPU
python -m pytest -q                # tests (unit + output contracts)
streamlit run dashboard/app.py     # dashboard at http://localhost:8501
```

`python run.py --skip-models` runs only cleaning, anomalies and drivers (about 1 minute).
Raw files are expected in `student_data/`. Everything the dashboard shows is read from `outputs/`.

## Repository layout

| Path | What it does |
|---|---|
| `run.py` | One-command pipeline |
| `src/clean.py` | Workstream 1: profiling, standardisation, de-duplication, unit/currency repair, DQ log |
| `src/anomalies.py` | Workstream 2: monthly panel, unconstrained demand, anomaly register, series profiles |
| `src/features.py` | Workstream 3: leakage-free direct multi-horizon features |
| `src/drivers.py` | Workstream 3: macro lead/lag by family, lag stability, EV shift |
| `src/models.py` | Workstream 4: baselines, global LightGBM, business rules, rolling-origin backtest, conformal |
| `src/forecast.py` | Final fit, P10/P90, new launches, events in window, revenue, what-if scenarios |
| `dashboard/app.py` | Workstream 5: Streamlit app, 5 required + 7 optional views, shared filters |
| `tests/` | pytest suite |

## Key outputs (`outputs/`)

| File | Content |
|---|---|
| `submission.csv` | Final forecast in the required format (58,219 rows) |
| `forecast.parquet` | P10 / P50 / P90, method used per row, projected price and revenue |
| `dq_report.json`, `dq_issues.csv` | Machine-readable data-quality report (before vs after, every issue type) |
| `anomaly_register.csv` | Every flagged point: type, Data error vs Real event, reason, action, before/after |
| `history.parquet` | Clean panel: shipped vs unconstrained demand, flags |
| `series_profile.csv` | Demand class (ADI/CV²), ordering cycle, lost accounts, customer switches |
| `backtest_*.csv/parquet` | Rolling-origin backtest predictions and WAPE/bias tables |
| `drivers_*.csv`, `ev_shift.csv` | Macro lead/lag analysis and EV shift |
| `scenarios.parquet` | What-if forecasts (PMI ±3, orders −5, EV +10) |

## Method

### 1. Cleaning: errors are fixed, not dropped
* **Duplicates**: the latest `Load_Timestamp` per `Record_ID` wins (rule 2).
* **Dates**: 8 formats parsed. Impossible years (e.g. `2062`, a transposed `2026`) are repaired with
  `Load_Timestamp`, which is always exactly one month after the delivery month. Year/Month are recomputed from Date (rule 1).
* **Labels**: SKU ids normalised (`bss032`, `PMP_001`, `CSS-31` → `FAM-NNN`), about 30 region spellings → 6,
  channels → 4, about 220 customer spellings (case, spacing, "Inc.", typos) fuzzy-matched → 12.
* **Missing regions** are recovered from the SKU + customer + channel history plus the only region still free for that SKU in that month.
* **Prices** (rule 4, one USD price per SKU-month): cents (×100), ×10 shifts, Europe Jan-Mar 2022 in EUR (×0.89)
  and zero prices are repaired against the SKU-month list price. The official 6 % Jul-Dec 2022 surcharge is kept as genuine.
* **Units**: sign errors (negative units at normal order size with negative revenue) are made positive. ×10/×100 inflations are confirmed
  by revenue ÷ price and divided back. Missing units are recovered as revenue ÷ price when that gives an integer. **Missing is never
  treated as zero** (rule 3).
* **Reference data**: PMP-004's business unit contradicted the family→BU rule, and BSS-018 sold four months before its
  master `Launch_Date`. Both are corrected in the master.
* **Macro**: duplicate month, 2019 auto-production growth stored as fractions, a PMI decimal shift (4.79 → 47.9), and gaps interpolated.

### 2. Anomalies and unconstrained demand
* Listed stockouts: demand = `Requested_Units`. Back-orders shipped the next month are removed from that month.
* **Unlisted stockouts** (the file is incomplete): a series drops below 60 % of its local level while the same SKU is short
  in other regions or inside the chip-allocation window, followed by a catch-up month.
* **One-off bulk orders** (more than 5× the typical order, with consistent price and revenue): real. Kept in history, capped for training.
* Latin America ERP migration (Mar-May 2023): units are missing, not zero, and are excluded from training.
* Real events: COVID, the early buying before the 9 % 2023 price rise (Dec +7 %, Jan −24 %, with *no* effect for 2-5 % rises), the
  Nexon strike, the Helios India capacity increase, MEA ramp-up level shifts, 23 customer switches, 27 ordering-cycle changes and
  16 **lost accounts** (silent for at least 9 months or 3 cycles while still listed in test).

### 3. Features and drivers
Lags, rolling means, EWMA, zero share, order size, **ordering cycle and phase** (20 % of series order every 2 or 3
months, about 92 % of them regularly), months since the last order and since a customer switch, lifecycle (months since launch / to EOL),
holiday days per region (Lunar New Year and Ramadan move between months), price-rise size, COVID, and macro values at 0/3/6-month lags.
The lead/lag study measures, per family, the best correlation lag of each indicator and checks stability (2020-22 vs 2023-26).

### 4. Forecasting
* Baselines: seasonal naive, 12-month moving average, TSB (intermittent demand).
* **Global LightGBM, direct multi-horizon** (one model for h = 1..19, trained on all series and origins), with Tweedie and L1
  objectives. The best variant per demand class is chosen on the backtest.
* **Rolling-origin backtest** with a full 19-month horizon from 3 origins (Mar-24, Sep-24, Mar-25), scored on unconstrained demand.
* **Business rules**: EOL → 0, lost accounts → 0, no sales before launch.
* **New launches** (PMP-020, PTC-029, THM-012): ramp curve learnt from the 6 historical `Replaces_SKU` pairs × predecessor level.
* **Events in window**: Orion Driveline NA shutdown (Jul-Aug 2027), scaled by the effect measured on the 2023 Nexon strike.
* **P10/P90**: LightGBM quantile models plus conformal calibration on the last backtest fold.
* **Hierarchy**: bottom-up, so every family, region and channel total is the exact sum of its SKU-region forecasts.
* **Why the "+rules" scores equal the raw model in the backtest**: the backtest can only score months that have actuals.
  Months after EOL or after an account was lost have no actuals, so the rules cannot change the score. They matter in
  the forecast window, where they zero out lost-account and post-EOL rows. The lost-account rule is validated on its own
  (`outputs/lost_rule_validation.csv`): at 16 past cut-offs, 19 series met the rule and none ordered again within 19 months.

## Assumptions
* The forecast is unconstrained demand by requested delivery month (rule 7).
* Prices for revenue use the last 2026 list price × announced increases (+4.5 % 2027, +4.0 % 2028).
* Aggregated P10/P90 in the dashboard are sums of series quantiles (a conservative range).

## Deployment (Streamlit Community Cloud)

The dashboard reads only the files in `outputs/`, which are committed, so the hosted app needs no pipeline run.
1. Push this repository to GitHub.
2. On https://share.streamlit.io choose **Create app → From existing repo**, select the repo, branch `main`,
   main file `dashboard/app.py`, Python 3.12, then **Deploy**.

The raw competition files are not committed (`student_data/` is in `.gitignore`). To rerun the pipeline, copy
`train.csv`, `test.csv`, `macro_indicators.csv`, `sku_master.csv`, `events_calendar.csv`, `inventory_stockouts.csv`
and `sample_submission.csv` into `student_data/` and run `python run.py`.
