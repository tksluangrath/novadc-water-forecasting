"""
train.py: forecasting models for annual water delivered (produced + purchased).

Two standalone, re-runnable models:

  QuantileRegressor Q05/Q50/Q95 on the 50-row county-year panel (fit_quantiles).
  SARIMAX per county plus a residual-resampling bootstrap for prediction
  intervals (fit_sarimax, bootstrap_pi).

Feature set and training rows match the notebook's linear baseline: FEATURES on
the 38 rows with year <= 2019 and a non-null water_lag1.

quantile vs alpha in QuantileRegressor:
  quantile = which quantile to fit (0.05 / 0.5 / 0.95).
  alpha    = L1 regularisation strength, unrelated to the quantile.
The five features are a deliberately small curated set, so alpha should be near
zero. alpha=0 leaves the pinball-loss LP unbounded on the smaller walk-forward
folds (HiGHS returns no solution and sklearn raises TypeError). DEFAULT_ALPHA =
1e-4 is a numerical floor: against coefficients of size 1e8-1e9 an L1 penalty of
1e-4 is negligible, so the five features are not regularised away.

Interval results, for the record: at n=38 the quantile Q05/Q95 fits are unstable
(wrong-signed coefficients, quantile crossing, walk-forward PI coverage ~41% vs a
88-92% target). The SARIMAX bootstrap does not fix coverage either (Loudoun ~46%,
Prince William ~14%, on 20 and 14 real annual points). The interval problem is a
sample-size problem, not a model-choice one. SARIMAX gives the best point forecast
(walk-forward MAPE ~5%); neither model's intervals are 90%-calibrated.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

QUANTILES = (0.05, 0.5, 0.95)
FEATURES = ["county_pw", "log_mw", "temp_avg", "water_lag1", "rate_per_1000gal"]
DEFAULT_ALPHA = 1e-4
MANIFEST = "data/manifest_v0.csv"
MODEL_DIR = "models"

# SARIMAX. Exog excludes water_lag1: the AR term already models series momentum,
# so a lag regressor would be collinear with it.
SARIMAX_EXOG = ["log_mw", "temp_avg", "rate_per_1000gal"]
SARIMAX_GRID = [(1, 1, 0), (0, 1, 1), (1, 1, 1)]
N_BOOT = 500


def build_panel(manifest_csv: str = MANIFEST) -> pd.DataFrame:
    """50-row county-year panel with the engineered features."""
    df = pd.read_csv(manifest_csv).sort_values(["county", "year"]).reset_index(drop=True)
    df["log_mw"] = np.log(df["estimated_mw"])
    df["water_lag1"] = df.groupby("county")["water_gal"].shift(1)          # per-county t-1
    df["county_pw"] = (df["county"] == "Prince William").astype(int)      # Loudoun = base
    df["rate_per_1000gal"] = df["rate_per_gal"] * 1000.0
    return df


def training_rows(panel: pd.DataFrame) -> pd.DataFrame:
    """year <= 2019 and a non-null lag: the 38 fittable rows."""
    return panel[(panel.year <= 2019) & panel.water_lag1.notna()]


def fit_quantiles(X, y, alpha: float = DEFAULT_ALPHA) -> dict:
    """Fit one QuantileRegressor per quantile in QUANTILES. Raises on solver failure
    (alpha=0 can make the LP unbounded on small folds); the caller decides what to do."""
    return {q: QuantileRegressor(quantile=q, alpha=alpha, solver="highs").fit(X, y)
            for q in QUANTILES}


def save_models(models: dict, out_dir: str = MODEL_DIR) -> dict:
    Path(out_dir).mkdir(exist_ok=True)
    paths = {}
    for q, m in models.items():
        p = Path(out_dir) / f"model_q{int(round(q * 100)):02d}.pkl"
        p.write_bytes(pickle.dumps(m))
        paths[q] = str(p)
    return paths


def crossing_count(models: dict, X) -> int:
    """Rows where predicted Q05 <= Q50 <= Q95 is violated."""
    p = {q: models[q].predict(X) for q in QUANTILES}
    ok = (p[0.05] <= p[0.5]) & (p[0.5] <= p[0.95])
    return int((~ok).sum())


# --------------------------------------------------------------------- SARIMAX
def county_series(panel: pd.DataFrame, county: str):
    """Real (utility_measured) rows for one county, RangeIndex, chronological.
    Returns (y Series, X DataFrame[SARIMAX_EXOG])."""
    d = (panel[(panel.county == county) & (panel.water_source == "utility_measured")]
         .sort_values("year").reset_index(drop=True))
    return d["water_gal"], d[SARIMAX_EXOG], d["year"].tolist()


def fit_sarimax(y, X, grid=SARIMAX_GRID):
    """Fit each order in `grid`, keep the lowest-AIC one that converged (fall back to
    lowest AIC overall, then to (0,1,0)+drift). Returns (order, result, note)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    cand = []
    for order in grid:
        try:
            r = SARIMAX(y, exog=X, order=order, trend="n",
                        enforce_stationarity=False, enforce_invertibility=False
                        ).fit(disp=False, maxiter=300)
            if np.isfinite(r.aic):
                cand.append((order, r.aic, bool(getattr(r, "mle_retvals", {}).get("converged", False)), r))
        except Exception:
            continue
    if not cand:
        r = SARIMAX(y, exog=X, order=(0, 1, 0), trend="t",
                    enforce_stationarity=False, enforce_invertibility=False
                    ).fit(disp=False, maxiter=300)
        return (0, 1, 0), r, "grid all failed; (0,1,0)+drift last resort"
    converged = [c for c in cand if c[2]]
    pool = converged or cand
    order, aic, conv, r = min(pool, key=lambda t: t[1])
    return order, r, ("" if converged else "no grid order converged cleanly; kept lowest-AIC")


def bootstrap_pi(res, x_next, n_boot=N_BOOT, rng=None):
    """1-step point forecast + residual-resampling bootstrap interval.

    Method: take the model's in-sample one-step residuals (dropping the first
    k_diff + max(k_ar, k_ma, 1) diffuse-initialisation points), draw `n_boot`
    residuals with replacement, add each to the point forecast, and read the
    5th / 50th / 95th percentiles. Not the analytic Gaussian CI.
    Returns (q05, q50, q95, point_forecast)."""
    rng = rng or np.random.default_rng(0)
    fc = float(np.asarray(res.get_forecast(
        steps=1, exog=np.asarray(x_next, float).reshape(1, -1)).predicted_mean).ravel()[0])
    resid = np.asarray(res.resid, float)
    resid = resid[np.isfinite(resid)]
    burn = res.model.k_diff + max(res.model.k_ar, res.model.k_ma, 1)
    pool = resid[burn:] if len(resid) > burn + 3 else resid
    draws = fc + rng.choice(pool, size=n_boot, replace=True)
    q05, q50, q95 = np.percentile(draws, [5, 50, 95])
    return float(q05), float(q50), float(q95), fc


def main() -> None:
    panel = build_panel()
    tr = training_rows(panel)
    X, y = tr[FEATURES].to_numpy(), tr["water_gal"].to_numpy()
    print(f"training rows: {len(tr)}   features: {FEATURES}   alpha: {DEFAULT_ALPHA}")

    models = fit_quantiles(X, y)
    paths = save_models(models)
    for q in QUANTILES:
        c = dict(zip(FEATURES, np.round(models[q].coef_, 3)))
        print(f"q{q}: intercept={models[q].intercept_:+.3e}  {c}  -> {paths[q]}")

    bad = crossing_count(models, X)
    print(f"quantile-crossing rows in the {len(tr)}-row training set: {bad}")
    assert bad <= 5, f"excessive quantile crossing ({bad}); intervals unusable"

    print("\n--- SARIMAX per county ---")
    rng = np.random.default_rng(0)
    for county in ("Loudoun", "Prince William"):
        y, X_, yrs = county_series(panel, county)
        order, res, note = fit_sarimax(y, X_)
        se = res.bse.reindex(SARIMAX_EXOG)
        degen = bool((~np.isfinite(se)).any() or (se.abs() < 1e-3).any())
        q05, q50, q95, fc = bootstrap_pi(res, X_.iloc[-1].to_numpy(), rng=rng)
        print(f"{county:16} n={len(y)} order={order} AIC={res.aic:.1f} "
              f"exog-SE-degenerate={degen} {note}")
        print(f"    next-step bootstrap forecast {fc/1e9:.2f} bn  [Q05 {q05/1e9:.2f}, Q95 {q95/1e9:.2f}]")


if __name__ == "__main__":
    main()
