# UIT-CocoFarm

Source code for the **CocoFarm** dataset paper — a multi-source dataset for forecasting the price direction of **coffee (ICE KC=F)** and **corn (CBOT ZC=F)** futures, built from market, weather, macroeconomic, positioning and crop-calendar data, **04/2004 – 10/2026**, daily and weekly.

This repository contains the code that builds the dataset, the validation checks, and the baseline models used in the paper. **The data itself is not stored here — it is published on Kaggle** (see [Data](#data)).

---

## Data

**Kaggle:** https://www.kaggle.com/datasets/zakhim/coffee-and-corn-futures-multi-source-dataset

The dataset consists of four integrated tables, one row per trading session (daily) or per week ending Monday (weekly):

| File | Rows | Columns (incl. `Date`) | Model features | Period |
|---|---:|---:|---:|---|
| `integrated_coffee_daily.csv` | 5,648 | 159 | 117 | 2004-04-30 → 2026-10-21 |
| `integrated_coffee_weekly.csv` | 1,167 | 142 | 101 | 2004-06-21 → 2026-10-26 |
| `integrated_corn_daily.csv` | 5,655 | 163 | 121 | 2004-04-30 → 2026-10-21 |
| `integrated_corn_weekly.csv` | 1,167 | 146 | 105 | 2004-06-21 → 2026-10-26 |

No file contains NaN or inf. "Model features" counts the columns that models may use (see `dataset/src/integration/feature_policy.py`); the rest are dates, targets, price levels kept for reference, and evaluation-only columns.

To use the code with the Kaggle files, put them where the pipeline writes them:

```
dataset/data/processed/integrated_{coffee,corn}_{daily,weekly}.csv
```

If the Kaggle release also includes the raw and intermediate files, they go to `dataset/data/raw/` and `dataset/data/interim/`.

### Sources

| Group | Source | Content |
|---|---|---|
| Market | Yahoo Finance | KC=F, ZC=F continuous futures (OHLCV), roll-adjusted price `Close_rolladj`, technical indicators |
| Weather | Open-Meteo archive API | 5 coffee regions in Brazil (Sul de Minas, Cerrado Mineiro, Mogiana, Matas de Minas, Cerrado Baiano), 5 corn states in the US (Iowa, Illinois, Nebraska, Minnesota, Indiana); agronomic features (frost/heat days, GDD, water balance, anomalies) |
| Macro | Yahoo Finance, US BLS | USD/BRL, VIX, US CPI (by release date) |
| Cross-asset | Yahoo Finance | USD index, S&P 500, Brent/WTI, soybeans, wheat, sugar (previous-day close) |
| Positioning | CFTC | Commitments of Traders, Legacy report (available the business day after release) |
| Climate | NOAA CPC | ENSO ONI (available after the season ends) |
| Calendar | `dataset/config/coordinates.json` | Harvest/planting flags, sin/cos week and month |

### Targets

All targets use `return_future = Close_rolladj[t+h] / Close_rolladj[t] − 1`, with h = 7 sessions (daily) or 1 week (weekly), on the USD price with contract-roll gaps removed.

| Column | Definition |
|---|---|
| `target_binary` | `return_future > 2.5%` (1.5% for corn weekly) |
| `target_multiclass`, `target_mc_{down,flat,up}` | down / flat / up around ±threshold (hard label and soft probabilities) |
| `target_soft` | soft version of the binary label |
| `target_reg` | `return_future` clipped to ±30% |

Two columns describe the thin pre-expiry contract that Yahoo keeps until its last trading day (LTD):

- `sessions_to_expiry` — sessions until the next LTD (known in advance from the exchange calendar); a normal feature.
- `eval_exclude` — `True` when the label window [t, t+h] touches the N sessions before an LTD, the LTD or the session after (coffee N = 20, corn N = 10, `dataset/config/expiry_policy.json`). It looks into the future, so it is **only** used to drop rows from validation/test, never as a feature.

### Leakage controls

| Step | Rule |
|---|---|
| Market anomalies (08, 09) | Detected and logged only; prices are never interpolated; the flag is shifted to t+1 |
| Weather despiking (05) | Rolling quartiles without centering; anomaly duration counted up to the current day |
| Missing values | Forward-fill only |
| CPI, COT, ONI, cross-asset | Indexed by the date the value became available |
| Lag analysis (12) | Cross-correlation computed on the training split only |
| Split | Chronological 70 / 10 / 20 with an embargo of h rows at each boundary |
| Scaling | Scalers fitted on the training split only |
| Evaluation | Train keeps every row; validation and test drop `eval_exclude` rows after the split |

`dataset/src/validation/00_sanity_checks.py` checks these rules (no NaN, no split overlap, no target or evaluation column in the model inputs, target direction, filtered row counts).

---

## Reproducing the dataset

Python 3.10+.

```bash
pip install -r requirements.txt

# 01 → 12 in order: ingestion, preprocessing, integration, lag analysis, integration again
python dataset/run_pipeline.py                 # downloads all raw data, then builds everything
python dataset/run_pipeline.py --from 05       # raw data already in dataset/data/raw/
python dataset/run_pipeline.py --list          # show the steps

python dataset/src/validation/00_sanity_checks.py
```

The date range of every source is set in `dataset/config/coordinates.json` → `date_range`. Every directory used by the code is defined once in `dataset/src/paths.py`, so scripts can be run from any working directory.

## Baseline models

```bash
python hoc-may-thong-ke/src/13_tensor_packing.py        # also 13b (multiclass), 13c (regression)
python hoc-may-thong-ke/src/14_lgbm_baseline.py         # LightGBM      (14b, 14c)
python hoc-may-thong-ke/src/15_rf_baseline.py           # Random Forest (15b, 15c)
python hoc-may-thong-ke/src/16_lstm_hybrid.py           # LSTM          (16b, 16c)
python hoc-may-thong-ke/src/17_tcn_hybrid.py            # TCN           (17b, 17c)
python hoc-may-thong-ke/src/18_stacking_ensemble.py     # stacking      (18b, 18c)
python hoc-may-thong-ke/src/25_forward_2026_eval.py     # 2026 slice of the test set
python hoc-may-thong-ke/src/20_pipeline_report.py       # → dataset/docs/PIPELINE_REPORT_v2.md
```

Binary test results (test = last 20% after the embargo, without `eval_exclude` rows), from [dataset/docs/PIPELINE_REPORT_v2.md](dataset/docs/PIPELINE_REPORT_v2.md):

| Dataset | Test rows (kept/total) | Test base rate | LightGBM AUC | Best AUC (model) |
|---|---|---|---|---|
| Coffee daily | 474/1130 | 37.8% | 0.564 | 0.564 (LightGBM) |
| Coffee weekly | 109/234 | 34.9% | 0.475 | 0.583 (TCN) |
| Corn daily | 695/1131 | 17.5% | 0.494 | 0.612 (TCN) |
| Corn weekly | 154/234 | 22.1% | 0.630 | 0.656 (TCN) |

These are baselines, not trading results: test sets are small after filtering, the table covers many model × dataset comparisons, and on the 2026 forward slice only 2 of 20 pairs have a 95% CI of AUC above 0.5. The history of changes and their effect on the numbers is in [CHANGELOG.md](CHANGELOG.md).

---

## Repository structure

```
dataset/
  config/          coordinates.json, expiry_policy.json, lag_config_{coffee,corn}.json
  src/
    paths.py       all project directories
    ingestion/     01 market, 02 weather, 03 macro, 03b cross-asset/COT/ENSO, 04 crop calendar
    preprocessing/ 05–10 (weather despiking and features, market roll adjustment, macro, extra, calendar)
    integration/   11 integration, 12 lag analysis, feature_policy.py, expiry_policy.py
    validation/    00_sanity_checks.py, check_labels.py, expiry_filter_scan.py
  docs/            PIPELINE_REPORT_v2.md, leakage audit (leakfix_20261111/), label checks (label_check_20261112/)
  release/         prepare_kaggle_upload.py
  run_pipeline.py  runs 01 → 12
hoc-may-thong-ke/  tensor packing and baseline models (13–18, 21, 25, report 20)
phan-tich-du-lieu/ data-analysis notebooks
CHANGELOG.md  requirements.txt  Dockerfile  docker-compose.yml  LICENSE
```

## Citation

The paper is under submission; citation details will be added here.

## License

Code: MIT — see [LICENSE](LICENSE). Data: see the Kaggle page.
