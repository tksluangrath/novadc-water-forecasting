# NoVA Data Center Water Forecast

This project forecasts yearly water use and water cost for Loudoun County and Prince William County in Northern Virginia, from 2024 to 2030. Data centers there use a lot of water for cooling, from the same supply residents use.

It also tests three "what if" scenarios: better cooling efficiency, more data center capacity, and a water rate increase.

## Key results

- **The point forecast works.** All three models have about 5 to 6% error in walk-forward backtests. SARIMAX per county does best, at about 5.2%.
- **The prediction intervals do not.** The goal was 90% coverage. Quantile regression reached about 41%, and the SARIMAX bootstrap reached about 30%. The main cause is too little data: only 14 to 20 measured yearly points per county.
- **The baseline forecast is close to flat.** The model could not reliably link data center growth to water use, so the forecast does not follow the growth trend. Past growth was about 2 to 4% per year, so the baseline is probably low.
- **Efficiency is the strongest lever.** A 10% efficiency gain roughly cancels the first few years of growth from new capacity. It is the only scenario that brings Prince William back under its historical high-use line.

## Data

The model input is `data/manifest_v0.csv`. It has 50 rows: one per county per year, 2000 to 2024.

| Column | Meaning | Source |
|--------|---------|--------|
| `water_gal` | Water delivered per year, in gallons | Loudoun Water and Prince William Water annual financial reports (ACFR) |
| `temp_avg` | Average yearly temperature, °F | NOAA, Dulles Airport weather station |
| `cdd_annual` | Cooling degree days (base 65 °F) | Same NOAA data |
| `estimated_mw` | Data center capacity, MW | Estimate based on JLARC 2024 and CBRE numbers |
| `rate_per_gal` | Water price per gallon | Loudoun Water 2024 rate, 3% per year back-cast |
| `water_source` | `utility_measured` or `utility_backcast` | |

Notes:

- 34 of the 50 water values are measured values from the utility reports. The other 16 (Loudoun before 2005, Prince William before 2011) are estimated by growing backward from the first measured year. These rows are marked `utility_backcast`.
- The utility reports have no API. The values were typed in by hand from the PDFs. `fetch_data.py --verify-acfr` downloads the PDFs (about 75 MB) and checks that the typed numbers appear in them.
- USGS withdrawal data is downloaded only as a cross-check. It is not used in the model.
- Prince William's fiscal year ends June 30. It is treated as the same calendar year.

## Models

- Linear panel regression (baseline)
- Quantile regression for the 5th, 50th, and 95th percentiles
- SARIMAX, one model per county, with a bootstrap for prediction intervals

All models are tested with walk-forward backtesting: train on years up to year P-1, predict year P, then move forward one year.

| Model | Walk-forward error (MAPE) |
|-------|---------------------------|
| Linear panel | about 6.3% |
| Quantile regression (median) | about 6.4% |
| SARIMAX per county | about 5.2% |

The forecast output is `data/forecast_scenarios.csv`: 4 scenarios x 2 counties x 7 years = 56 rows. Each row has water use, cost, and (for the baseline) a 5th to 95th percentile band. The bands are labeled as not coverage-validated.

## Scenarios

- **Efficiency:** 10% less water from 2025 on.
- **Capacity:** 50% more new data center capacity than the baseline, at 800 gallons per day per MW, phased in by 2030.
- **Rate shock:** 20% higher water rate from 2025 on. Water use stays the same.

## Project layout

```
fetch_data.py          Builds data/manifest_v0.csv from NOAA, USGS, and the utility report values
train.py               Quantile and SARIMAX models; saves models/model_q*.pkl
forecast.py            Baseline forecast and scenarios; writes data/forecast_scenarios.csv
novdc_forecast.ipynb   Full analysis: EDA, models, validation, forecast, risk flags
data/                  Input manifest and forecast output (data/raw/ is git-ignored)
models/                Saved quantile models
paper/                 Companion paper (PDF)
```

## Setup

Python 3.13 was used.

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas numpy matplotlib plotly statsmodels scikit-learn requests jupyter nbformat
pip install pymupdf   # only needed for --verify-acfr
```

## How to run

Run everything from the repo root.

```bash
python fetch_data.py        # rebuild data/manifest_v0.csv
python train.py             # fit and save the quantile models, print SARIMAX results
python forecast.py          # write data/forecast_scenarios.csv
jupyter nbconvert --to notebook --execute --inplace novdc_forecast.ipynb
```

`fetch_data.py` caches downloads in `data/raw/`. Delete a file there to download it again.

## Limits

- Too few measured data points to get reliable 90% intervals.
- The forecast does not grow with data center capacity.
- Water figures cover the two county utilities only. Towns with their own water systems (like Leesburg and Manassas) are not included.

## Paper

T. Luangrath, *Responsible AI's Missing Layer: The Data Center Fight in Northern Virginia* (UVA School of Data Science, 2026). See [`paper/Responsible_AI_Data_Center_Fight_NoVA.pdf`](paper/Responsible_AI_Data_Center_Fight_NoVA.pdf).

## License

Code is under the MIT License. See `LICENSE`. The data comes from public utility filings and NOAA. The `estimated_mw` values and back-cast rows are estimates, not measurements.
