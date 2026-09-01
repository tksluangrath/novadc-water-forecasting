"""
forecast.py: baseline 2024-2030 forecast plus three scenarios, per county.

Standalone and re-runnable. Writes data/forecast_scenarios.csv.

Model choice:
  The locked SARIMAX orders are Loudoun (0,1,1) and Prince William (1,1,1). A
  full-sample refit confirms the three exogenous coefficients (log_mw, temp_avg,
  rate_per_1000gal) are still not identified (SE ~ 0 / nan; PW log_mw is
  wrong-signed), so the forecast uses the exog-free ARIMA of the same order.
  Consequences: there is no exogenous trajectory to build; scenarios are applied
  as direct adjustments to the baseline point forecast rather than through a
  fitted model sensitivity; and with no exogenous channel and no identifiable
  drift, the ARIMA baseline is near-flat.

Prediction intervals: residual-resampling bootstrap, 500 iterations, fixed seed,
accumulated over the horizon. They stay
  "indicative, not 90%-coverage-validated (walk-forward coverage ≈30%; n too small to calibrate)".
Bands are produced for the baseline only.

Scenario magnitudes (fixed inputs, not tuned):
  efficiency  : 10% WUE improvement, applied as water x 0.90 for 2025-2030
                (treats all delivered water as WUE-sensitive, which overstates
                the effect, since data-centre cooling is only part of it).
  capacity    : +50% vs. baseline MW additions, applied as an absolute add of
                0.5 x (baseline MW additions 2024 to 2030) x 800 gal/day/MW,
                ramped linearly. Baseline MW 4100 to 8100 corridor; 800
                gal/day/MW regional intensity (ICPRB cross-check); Loudoun/PW
                MW split 80/20.
  rate shock  : +20% industrial rate, applied as cost x 1.20 (no water response,
                no elasticity modelled).
No phase-in year is specified, so all three apply to forecast years 2025-2030:
efficiency and rate as level shifts, capacity ramped from 0 in 2024 to full by 2030.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import train

warnings.filterwarnings("ignore")

LOCKED_ORDERS = {"Loudoun": (0, 1, 1), "Prince William": (1, 1, 1)}
FORECAST_YEARS = list(range(2024, 2031))          # 2024 anchor + 2025-2030 forecast
OUT_CSV = "data/forecast_scenarios.csv"

# capacity-scenario inputs (fixed; none tuned here)
MW_BASE_2024, MW_BASE_2030 = 4100.0, 8100.0      # corridor total
MW_SPLIT = {"Loudoun": 0.80, "Prince William": 0.20}   # Loudoun / PW split
GAL_PER_DAY_PER_MW = 800.0                        # ICPRB regional average
PI_CAVEAT = ("indicative, not 90%-coverage-validated "
             "(walk-forward coverage ≈30%; n too small to calibrate)")


def _sarimax(y, order, exog=None, trend="n"):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    return SARIMAX(y, exog=exog, order=order, trend=trend,
                   enforce_stationarity=False, enforce_invertibility=False
                   ).fit(disp=False, maxiter=500)


def identify_exog(panel: pd.DataFrame) -> pd.DataFrame:
    """Refit each county's locked order with and without exog on the full real sample;
    report AIC and whether the exog coefficients are identified."""
    rows = []
    for county, order in LOCKED_ORDERS.items():
        y, X, _ = train.county_series(panel, county)
        wa = _sarimax(y, order, exog=X)
        wo = _sarimax(y, order, exog=None)
        se = wa.bse.reindex(train.SARIMAX_EXOG)
        coef = wa.params.reindex(train.SARIMAX_EXOG)
        identified = bool(np.isfinite(se).all() and (se.abs() > 1e-3).all()
                          and coef["log_mw"] > 0)          # log_mw must be +
        rows.append(dict(county=county, order=str(order), n=len(y),
                         aic_with_exog=round(wa.aic, 2), aic_no_exog=round(wo.aic, 2),
                         exog_identified=identified,
                         log_mw_coef=coef["log_mw"], log_mw_se=se["log_mw"]))
    return pd.DataFrame(rows)


def bootstrap_band(res, fc_path, n_boot=train.N_BOOT, seed=0):
    """h-step residual bootstrap: accumulate resampled 1-step residuals over the horizon.
    Returns (q05, q50, q95) arrays aligned to fc_path. Bands are PI_CAVEAT-labelled."""
    rng = np.random.default_rng(seed)
    resid = np.asarray(res.resid, float)
    resid = resid[np.isfinite(resid)]
    burn = res.model.k_diff + max(res.model.k_ar, res.model.k_ma, 1)
    pool = resid[burn:] if len(resid) > burn + 3 else resid
    H = len(fc_path)
    draws = np.array([fc_path + np.cumsum(rng.choice(pool, size=H, replace=True))
                      for _ in range(n_boot)])
    return tuple(np.percentile(draws, q, axis=0) for q in (5, 50, 95))


def forward_rate(rate_2024: float, years) -> np.ndarray:
    """$/gal path: +7%/yr 2025-2027 (Loudoun Water adopted), +3%/yr after."""
    path = [rate_2024]
    for yr in years[1:]:
        path.append(path[-1] * (1 + (0.07 if yr <= 2027 else 0.03)))
    return np.array(path)


def build_table(panel: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for county, order in LOCKED_ORDERS.items():
        d = (panel[(panel.county == county) & (panel.water_source == "utility_measured")]
             .sort_values("year"))
        y = d["water_gal"].reset_index(drop=True)
        anchor = float(y.iloc[-1])                       # 2024 actual
        res = _sarimax(y, order, exog=None)              # exog-free ARIMA (see module docstring)
        fc = np.asarray(res.get_forecast(steps=6).predicted_mean).ravel()   # 2025-2030
        base = np.concatenate([[anchor], fc])           # 2024-2030
        q05, q50, q95 = bootstrap_band(res, fc)
        q05 = np.concatenate([[anchor], q05]); q50 = np.concatenate([[anchor], q50])
        q95 = np.concatenate([[anchor], q95])

        # scenarios: direct adjustment to the baseline point forecast (no model channel)
        eff = base.copy(); eff[1:] = base[1:] * 0.90               # -10% WUE, so -10% water

        # capacity: +50% of baseline MW additions, converted to water at 800 gal/day/MW,
        # ramped linearly 2024(0) -> 2030(full)
        extra_mw_2030 = 0.50 * (MW_BASE_2030 - MW_BASE_2024) * MW_SPLIT[county]
        extra_water_2030 = extra_mw_2030 * GAL_PER_DAY_PER_MW * 365.25
        ramp = np.array([(yr - 2024) / 6.0 for yr in FORECAST_YEARS])   # 0 .. 1
        cap = base + ramp * extra_water_2030

        rsk = base.copy()                                          # water unchanged; +20% is a cost effect

        rate = forward_rate(float(d["rate_per_gal"].iloc[-1]), FORECAST_YEARS)
        for i, yr in enumerate(FORECAST_YEARS):
            for scen, series in (("baseline", base), ("efficiency", eff),
                                 ("capacity", cap), ("rate_shock", rsk)):
                rmult = 1.20 if (scen == "rate_shock" and yr >= 2025) else 1.0
                recs.append(dict(
                    county=county, year=yr, scenario=scen,
                    water_gal=round(float(series[i]), 0),
                    water_gal_q05=round(float(q05[i]), 0) if scen == "baseline" else "",
                    water_gal_q95=round(float(q95[i]), 0) if scen == "baseline" else "",
                    cost_usd=round(float(series[i]) * rate[i] * rmult, 0),
                    pi_caveat=PI_CAVEAT if scen == "baseline" else ""))
    out = pd.DataFrame(recs)
    Path("data").mkdir(exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    return out


def main() -> None:
    panel = train.build_panel()
    ident = identify_exog(panel)
    print("exogenous identification refit:")
    print(ident.to_string(index=False))
    print(f"\nexog identified for any county: {ident.exog_identified.any()} "
          f"; using {'exogenous SARIMAX' if ident.exog_identified.all() else 'exog-free ARIMA (same order)'}")

    tbl = build_table(panel)
    print(f"\nwrote {OUT_CSV}  ({len(tbl)} rows: 4 scenarios x 2 counties x 7 years)")
    piv = tbl.pivot_table(index=["county", "year"], columns="scenario",
                          values="water_gal", aggfunc="first")
    print((piv / 1e9).round(3).to_string())
    assert len(tbl) == 56, "expected 56 rows"


if __name__ == "__main__":
    main()
