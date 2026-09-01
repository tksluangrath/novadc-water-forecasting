# NoVA Data Center Water & Cost Forecasting

![Python](https://img.shields.io/badge/python-3.13-blue)
![Status](https://img.shields.io/badge/status-portfolio%20project-success)
![Analysis](https://img.shields.io/badge/analysis-Jupyter%20notebook-orange)
![Validation](https://img.shields.io/badge/walk--forward%20MAPE-~5%25-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

> Annual water demand and cost forecast for the Northern Virginia data-center corridor, 2000–2030.

# Project Overview

Northern Virginia's data-center corridor (Loudoun County and Prince William County) draws
large and growing volumes of water for cooling, from the same regional Potomac-basin supply
that residents use. This project forecasts the corridor's annual water delivered and its cost
through 2030, per county, for a policy and regulatory audience. The question behind it: what
does a proposed data-center expansion actually cost in water?

The pipeline pulls real utility and weather data, builds a 50-row `year × county` panel,
fits three models (linear panel regression, quantile regression, per-county SARIMAX),
validates them with expanding-window walk-forward backtesting, and produces a 2024–2030
baseline forecast plus three scenarios (efficiency, capacity growth, rate shock).

Two headline results are negative:

- **The point forecast works.** All three models land at roughly 5–6 % walk-forward MAPE, and
  SARIMAX per county is best at about 5.2 %.
- **The prediction intervals do not.** Neither quantile regression (about 41 % coverage) nor
  SARIMAX with a residual bootstrap (about 30 %) reaches the 88–92 % target. The cause is
  sample size, 14–20 real annual points per county, not the choice of model. Every band
  ships with the label *"indicative, not 90%-coverage-validated"*.

The point of the project is the whole pipeline, and reporting these failures rather than
hiding them.

# Installation and Setup

## Codes and Resources Used

- **Editor Used:** any Jupyter-compatible environment (VS Code or JupyterLab).
- **Python Version:** 3.13.

```bash
python -m venv .venv && source .venv/bin/activate
pip install pandas numpy matplotlib plotly statsmodels scikit-learn requests jupyter nbformat
# optional, only for the ACFR PDF cross-check:
pip install pymupdf
```

## Python Packages Used

- **General Purpose:** `pathlib`, `warnings`, `pickle`, `io`, `json`, `sys` (standard
  library); `requests` for the NOAA and USGS HTTP calls; `pymupdf` (optional) to check
  transcribed ACFR figures against the source PDFs.
- **Data Manipulation:** `pandas`, `numpy`.
- **Data Visualization:** `matplotlib` for static figures, `plotly.express` for the
  interactive EDA embedded in the notebook.
- **Machine Learning & Statistics:** `scikit-learn` (`LinearRegression`,
  `QuantileRegressor`), `statsmodels` (`SARIMAX`, `seasonal_decompose`, ACF).
- **Notebook tooling:** `jupyter` / `nbconvert` to execute the notebook, `nbformat` for the
  notebook build script.

## Running It

```bash
python fetch_data.py
jupyter nbconvert --to notebook --execute --inplace novdc_forecast.ipynb
```

The first line rebuilds `data/manifest_v0.csv`; the second runs the analysis end to end.

# Data

## Source Data

The single modelling input is **`data/manifest_v0.csv`**, 50 rows (2000–2024 for each of
Loudoun and Prince William).

| column | meaning | source | tier |
|---|---|---|---|
| `water_gal` | annual water delivered (produced + purchased), gallons | Loudoun Water and Prince William Water Annual Comprehensive Financial Reports (ACFR statistical sections) | Tier 1 for 34 rows (`utility_measured`); Tier 3 back-extrapolation for 16 (`utility_backcast`, Loudoun 2004 and earlier, PW 2010 and earlier) |
| `temp_avg` | mean annual temperature, °F | NOAA GHCN-Daily, Dulles IAD station `USW00093738` | Tier 1 |
| `cdd_annual` | cooling degree days, base 65 °F | same Dulles daily file, summed | Tier 1 |
| `estimated_mw` | data-center capacity, MW | JLARC 2024 study plus CBRE market anchors, exponential fit | Tier 3 proxy (no published annual county MW series) |
| `rate_per_gal` | water rate, $/gal | Loudoun Water 2024 tariff, 3 %/yr back-cast | Tier 1 anchor, Tier 3 history |
| `water_source` | `utility_measured` or `utility_backcast` | | |

Sourcing tiers: Tier 1 is a government or utility primary document (including manual PDF
transcription); Tier 2 is a peer-reviewed or industry report; Tier 3 is a reasoned estimate,
labelled as such in the `water_source` column and treated accordingly in the modelling.

**Output:** `data/forecast_scenarios.csv`, 56 rows (4 scenarios × 2 counties × 7 years,
2024–2030) with `water_gal`, `water_gal_q05/q95`, `cost_usd`, and the verbatim PI caveat.

## Data Acquisition

`fetch_data.py` assembles the manifest:

- **NOAA GHCN-Daily** is pulled over HTTP for the Dulles station and reduced to annual mean
  temperature and base-65 °F cooling degree days.
- **USGS public-supply withdrawal** is fetched as a cross-check only and written to
  `data/raw/`. It is not the target; see Preprocessing.
- **ACFR water-delivered figures** have no API. They are transcribed by hand from the
  statistical section of each county utility's Annual Comprehensive Financial Report. Running
  `python fetch_data.py --verify-acfr` downloads the source PDFs to `data/raw/acfr/`
  (gitignored) and asserts that each transcribed cell appears verbatim in the PDF text.
- **`estimated_mw`** and **`rate_per_gal`** are computed from documented anchor points (JLARC
  and CBRE for MW, the 2024 tariff for rate). No external call.

## Data Preprocessing

- **Target correction.** The project originally used the USGS 5-year withdrawal series,
  which had only 4 real years per county and, for Prince William, folded in Fairfax Water's
  regional Occoquan withdrawal (about 2.5× actual county deliveries). It was replaced with
  utility water delivered from the ACFRs (Tier 1), which took real-data coverage from 4/25 to
  34/50 rows.
- **Fiscal-year mapping.** Prince William ACFR years end June 30 and are mapped to the
  same-numbered calendar year, roughly a 6-month lead over Loudoun's Dec-31 year.
- **Back-cast.** Loudoun 2000–2004 and PW 2000–2010 are back-extrapolated at each county's
  computed early-period CAGR and tagged `utility_backcast`. Every back-cast row sits in the
  training range, and none are in the 2020–2024 test window or any walk-forward fold.
- **Feature engineering** (in the notebook): `log(estimated_mw)`, a one-year per-county lag
  `water_lag1` (first year dropped, not imputed), rate rescaled to `$ / 1,000 gal`, a
  `county_pw` dummy, and a 40/10 time-ordered train/test split on the 50-row panel.

# Code Structure

```bash
├── data
│   ├── manifest_v0.csv            # modelling input (50 rows), built by fetch_data.py
│   ├── forecast_scenarios.csv     # output: 2024–2030 baseline + 3 scenarios
│   └── raw/                       # NOAA / USGS pulls, ACFR PDFs (gitignored)
├── fetch_data.py                  # build the manifest (NOAA, USGS cross-check, ACFR verify)
├── train.py                       # panel + quantile models + per-county SARIMAX + bootstrap PIs
├── forecast.py                    # Phase-4 forecast: refit locked orders, scenarios, bands
├── novdc_forecast.ipynb           # the analysis, start to finish
├── models
│   ├── model_q05.pkl              # fitted QuantileRegressor, 5th percentile
│   ├── model_q50.pkl              # 50th
│   └── model_q95.pkl              # 95th
├── README.md
└── .gitignore
```

`train.py` and `forecast.py` are imported by the notebook and also run standalone
(`python forecast.py` writes `data/forecast_scenarios.csv`). See **Running It** above to
reproduce the analysis end to end.

# Results and Evaluation

The primary validation is expanding-window walk-forward backtesting, per county: train on
real years up to P−1, predict year P, slide forward. A static 2020–2024 holdout is a
secondary check.

**Point forecast: passes.**

| model | walk-forward MAPE | notes |
|---|---|---|
| Linear panel baseline | ≈ 6.3 % | `water_lag1` carries most of the accuracy |
| Quantile regression (Q50) | ≈ 6.4 % | essentially matches the baseline |
| SARIMAX per county | **≈ 5.2 %** | best point forecaster; carried into the 2024–2030 projection |

The gate is 20 % (15 % stretch), and all three clear it.

**Prediction intervals: fail.**

| method | walk-forward coverage | target |
|---|---|---|
| Quantile regression `[Q05, Q95]` | ≈ 41 % | 88–92 % |
| SARIMAX + residual bootstrap (500 iters) | ≈ 30 % | 88–92 % |

Quantile ordering `Q05 ≤ Q50 ≤ Q95` holds on only 11 of 22 folds, and SARIMAX's exogenous
coefficients do not identify (standard errors ≈ 0 / nan on 14–20 points). Both interval
methods the project planned for were built, and both failed. There is no third fallback. The
bands in the forecast are labelled *"indicative, not 90%-coverage-validated (walk-forward
coverage ≈30%; n too small to calibrate)"*.

**Risk / threshold flagging.** A county-year is "high-risk" if delivered water is at or above
the 75th percentile of that county's real history (Loudoun 9.22 bn gal/yr, Prince William
10.84 bn). Against 22 historical backtest folds: **precision 0.78, recall 0.78** (TP 7, FP 2,
TN 11, FN 2). With 22 folds one flipped call moves either metric about 11 points, so read the
counts, not the percentages. Forward-looking scenario flags are kept separate from this
historical confusion matrix.

**Final forecast.** `data/forecast_scenarios.csv` holds the 2024–2030 baseline plus the
efficiency (−10 % WUE), capacity (+50 % MW additions), and rate-shock (+20 % industrial rate)
scenarios. Because the exogenous coefficients are unidentified, the forecasting model is an
exog-free ARIMA with no drift, so the baseline comes out near-flat, and probably low:
historical growth ran roughly 2–4 %/yr. The scenario deltas are still usable as point
comparisons: a 10 % efficiency gain roughly offsets the first few years of capacity-driven
growth and is the only lever that pulls Prince William back under its historical stress line.

The full analysis is in `novdc_forecast.ipynb` (section 3 EDA, section 5 model development,
section 6 validation, section 7 forecast, section 8 risk flagging).

# Future Work

- **Calibrated intervals.** The binding constraint is more real annual data: a longer utility
  ACFR history, or a finer-than-annual series. Nothing calibrates a 90 % interval from 14–20
  points.
- **A growing baseline.** Needs an identifiable MW-to-water channel, or an outside estimate
  of water-use-efficiency elasticity, so the forecast can follow the build-out trend instead
  of flattening.
- **Cost model.** Resolve the WUE basis (withdrawal ≈ 0.74 gal/kWh vs. consumptive ≈ 0.033
  gal/kWh, about 20× apart) before water volumes become trustworthy dollar figures.
- **Coverage.** Utility service areas exclude towns and cities on their own systems
  (Leesburg, City of Manassas) and small private systems. A fuller corridor total would add
  those, and the model could extend past Loudoun and Prince William.

# Acknowledgments / References

- **Loudoun Water** and **Prince William Water**: Annual Comprehensive Financial Reports,
  statistical sections (water produced and purchased).
- **NOAA National Centers for Environmental Information**: GHCN-Daily, Washington Dulles
  International Airport station.
- **USGS**: National Water Use / public-supply withdrawal data (cross-check only).
- **JLARC**, **ICPRB**, **CBRE**: anchors for data-center capacity (JLARC 2024 Virginia
  study, CBRE market data) and water intensity (ICPRB).
- Companion paper: T. Luangrath, *Responsible AI's Missing Layer: The Data Center Fight in
  Northern Virginia* (UVA School of Data Science, 2026), at
  [`paper/Responsible_AI_Data_Center_Fight_NoVA.pdf`](paper/Responsible_AI_Data_Center_Fight_NoVA.pdf).
  It motivates the water question this project quantifies.
- README structure adapted from
  [pragyy/datascience-readme-template](https://github.com/pragyy/datascience-readme-template).

# License

- **Code:** released under the [MIT License](LICENSE).
- **Data:** `data/manifest_v0.csv` is derived from public U.S. government and utility filings
  (public records) and NOAA data (public domain). The Tier-3 fields (`estimated_mw`, the
  back-cast rate and water rows) are computed estimates rather than measured values, and are
  labelled as such in the `water_source` column of the manifest.
