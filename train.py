"""Quantile regression and per-county SARIMAX models for annual water delivered.

Interval coverage is poor (about 41% quantile, 30% SARIMAX bootstrap vs. a 90% target)
because each county has only 14-20 real annual points.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

QUANTILES = (0.05, 0.5, 0.95)
FEATURES = ["county_pw", "log_mw", "temp_avg", "water_lag1", "rate_per_1000gal"]
DEFAULT_ALPHA = 1e-4  # tiny L1 floor; alpha=0 makes the solver fail on small folds
MANIFEST = "data/manifest_v0.csv"
MODEL_DIR = "models"

# No water_lag1 here: the AR term already covers it.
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


def county_series(panel: pd.DataFrame, county: str):
    """Real (utility_measured) rows for one county. Returns (y, X, years)."""
    d = (panel[(panel.county == county) & (panel.water_source == "utility_measured")]
         .sort_values("year").reset_index(drop=True))
    return d["water_gal"], d[SARIMAX_EXOG], d["year"].tolist()


def sarimax(y, order, exog=None, trend="n", maxiter=300):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    return SARIMAX(y, exog=exog, order=order, trend=trend,
                   enforce_stationarity=False, enforce_invertibility=False
                   ).fit(disp=False, maxiter=maxiter)


def resid_pool(res) -> np.ndarray:
    """In-sample residuals minus the diffuse-initialisation burn-in."""
    resid = np.asarray(res.resid, float)
    resid = resid[np.isfinite(resid)]
    burn = res.model.k_diff + max(res.model.k_ar, res.model.k_ma, 1)
    return resid[burn:] if len(resid) > burn + 3 else resid


def fit_sarimax(y, X, grid=SARIMAX_GRID):
    """Lowest-AIC converged order in `grid` (else lowest AIC, else (0,1,0)+drift).
    Returns (order, result, note)."""
    cand = []
    for order in grid:
        try:
            r = sarimax(y, order, exog=X)
            if np.isfinite(r.aic):
                cand.append((order, r.aic, bool(getattr(r, "mle_retvals", {}).get("converged", False)), r))
        except Exception:
            continue
    if not cand:
        r = sarimax(y, (0, 1, 0), exog=X, trend="t")
        return (0, 1, 0), r, "grid all failed; (0,1,0)+drift last resort"
    converged = [c for c in cand if c[2]]
    pool = converged or cand
    order, aic, conv, r = min(pool, key=lambda t: t[1])
    return order, r, ("" if converged else "no grid order converged cleanly; kept lowest-AIC")


def bootstrap_pi(res, x_next, n_boot=N_BOOT, rng=None):
    """1-step forecast plus residual bootstrap. Returns (q05, q50, q95, point_forecast)."""
    rng = rng or np.random.default_rng(0)
    fc = float(np.asarray(res.get_forecast(
        steps=1, exog=np.asarray(x_next, float).reshape(1, -1)).predicted_mean).ravel()[0])
    draws = fc + rng.choice(resid_pool(res), size=n_boot, replace=True)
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
