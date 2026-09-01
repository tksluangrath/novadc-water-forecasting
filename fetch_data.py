"""
fetch_data.py: pull raw sources, build data/manifest_v0.csv

Sources (tiers and caveats noted inline):
  - PRIMARY water target: utility "water delivered" (produced + purchased), annual,
    transcribed from Loudoun Water and Prince William Water Annual Comprehensive
    Financial Reports (ACFR statistical sections). Tier 1.
      * Loudoun Water ACFR Table 6 "Water Produced and Consumed", column
        "Gallons of Water Produced/Purchased", in THOUSANDS of gallons/year,
        fiscal year = calendar year (Dec 31).
      * Prince William Water ACFR Table 15 "Service Demand", columns
        "Water Produced" + "Water Purchased", in MILLIONS of gallons/year,
        fiscal year ending June 30 (treated as the same-numbered calendar year,
        a ~6-month lead over Loudoun).
  - USGS public-supply withdrawal, county, 5-yr compilation 1985-2015
    (ScienceBase 607607ffd34e018b3201cb92, DOI 10.5066/P9TA1DI9). Cross-check
    only, saved to data/raw/. It does not feed the manifest: it is withdrawal
    only (misses purchased water) and, for Prince William, appears to fold in
    Fairfax Water's regional Occoquan withdrawal (~2.5x the utility's actual
    county deliveries).
  - NOAA GHCN-Daily, Dulles IAD (USW00093738), 2000-2024 daily to yearly mean
    degF and annual cooling degree days (CDD, base 65F) from the same daily file
  - Loudoun Water usage rate: Tier-1 2024 anchor, Tier-3 3%/yr back-cast
  - Data-center MW: Tier-3 exponential fit through Tier-2 anchors (JLARC 2024, CBRE)

Raw pulls land in data/raw/. HTTP pulls are cached to disk and skipped if the file
already exists (delete the file to force a refresh). The ACFR PDFs (~75 MB) are
downloaded to data/raw/acfr/ (git-ignored) only when `--verify-acfr` is passed;
the transcribed values below are the source of truth and are asserted against the
PDFs when they are present.

manifest_v0.csv columns:
  year, county, water_gal, temp_avg, cdd_annual, rate_per_gal, estimated_mw, water_source

`water_source` provenance flags:
  utility_measured  - Loudoun Water / PW Water ACFR value for that exact year (Tier 1)
  utility_backcast  - Tier-3 back-extrapolation of the utility series for years
                      before ACFR coverage (Loudoun pre-2005, PW pre-2011)
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)
ACFR = RAW / "acfr"
OUT = Path("data/manifest_v0.csv")

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"}

YEARS = list(range(2000, 2025))          # 2000-2024 inclusive
COUNTIES = ["Loudoun", "Prince William"]
USGS_AREA = {"Loudoun": 107, "Prince William": 153}

USGS_PS_URL = ("https://www.sciencebase.gov/catalog/file/get/607607ffd34e018b3201cb92"
               "?f=__disk__bd%2Ff6%2F58%2Fbdf658010e1cfa419ec357b7c5446a1d38f84f3d")
NOAA_URL = ("https://www.ncei.noaa.gov/access/services/data/v1?dataset=daily-summaries"
            "&stations=USW00093738&startDate=2000-01-01&endDate=2024-12-31"
            "&dataTypes=TMAX,TMIN,TAVG&format=csv&units=standard")

# ACFR PDFs used for transcription (public, permanent utility filings)
ACFR_URLS = {
    "lw_2014.pdf": "https://www.loudounwater.org/sites/default/files/LCSA_2014_CAFR_Web.pdf",
    "lw_2016.pdf": "https://www.loudounwater.org/sites/default/files/LCSA_2016_CAFR_Final_Web.pdf",
    "lw_2023.pdf": "https://www.loudounwater.org/sites/default/files/ACFR%202023_AnnualReport-web_0.pdf",
    "lw_2025.pdf": "https://www.loudounwater.org/sites/default/files/2026-06/LCSA-2025-ACFR-3.pdf",
    "pw_FY20.pdf": "https://princewilliamwater.org/sites/default/files/2025-04/2020_PWCSA_CAFR_r21-(FINAL).pdf",
    "pw_FY24.pdf": "https://princewilliamwater.org/sites/default/files/2025-02/FY24%20ACFR%20Final.pdf",
}

# --- Loudoun Water: "Gallons of Water Produced/Purchased", THOUSAND gal/yr (Tier 1)
#     ACFR Table 6. Overlapping years agree exactly across the 2014/2016/2023/2025
#     reports (e.g. 2016 = 8,702,906 in all three that carry it).
LOUDOUN_KGAL_YR = {
    2005: 6_598_534, 2006: 6_882_769, 2007: 7_969_017, 2008: 7_785_175,   # lw_2014.pdf p58
    2009: 7_553_270, 2010: 7_948_144, 2011: 7_979_903, 2012: 8_071_946,   # lw_2014/2016
    2013: 8_098_031, 2014: 7_198_969, 2015: 8_501_733, 2016: 8_702_906,   # lw_2016.pdf p64
    2017: 8_678_789, 2018: 8_690_283, 2019: 9_380_390, 2020: 9_169_654,   # lw_2023/2025
    2021: 9_602_260, 2022: 9_772_197, 2023: 10_040_137, 2024: 10_584_910,  # lw_2025.pdf p94
}
# --- Prince William Water: "Water Produced" + "Water Purchased", MILLION gal/yr
#     (Tier 1). ACFR Table 15 "Service Demand". FY ends June 30. Overlapping years
#     agree across the FY20 and FY24 reports.
PW_MG_YR = {  # fiscal year : (produced_MG, purchased_MG)
    2011: (50, 9_552), 2012: (58, 9_423), 2013: (60, 9_418), 2014: (58, 9_388),   # pw_FY20.pdf p109
    2015: (62, 9_468), 2016: (68, 9_907), 2017: (43, 10_316), 2018: (26, 10_106),
    2019: (22, 9_869), 2020: (36, 10_465), 2021: (38, 10_912), 2022: (40, 11_830),  # pw_FY24.pdf p119
    2023: (33, 11_354), 2024: (39, 11_914),
}


def cached_get(url: str, path: Path) -> bytes:
    if path.exists():
        return path.read_bytes()
    print(f"  GET {url[:70]}...")
    r = requests.get(url, headers=UA, timeout=180)
    r.raise_for_status()
    path.write_bytes(r.content)
    return r.content


# --------------------------------------------------------- utility water (PRIMARY)
def utility_water_delivered() -> pd.DataFrame:
    """Annual water delivered (produced + purchased) per county, gal/yr, Tier 1
    where measured / Tier 3 back-cast before ACFR coverage."""
    rows = []

    # Loudoun: real 2005-2024; back-cast 2000-2004 at the 2005-2010 CAGR
    lo = LOUDOUN_KGAL_YR
    cagr_lo = (lo[2010] / lo[2005]) ** (1 / 5) - 1          # ~3.8%/yr, from data
    for y in YEARS:
        if y in lo:
            rows.append(("Loudoun", y, lo[y] * 1_000, "utility_measured"))
        else:  # 2000-2004
            val = lo[2005] / (1 + cagr_lo) ** (2005 - y)
            rows.append(("Loudoun", y, val * 1_000, "utility_backcast"))

    # Prince William: real FY2011-FY2024; back-cast 2000-2010 at 1.5%/yr (Tier 3;
    # population grew ~3%/yr but per-capita use fell over the 2000s)
    pw = {y: (p + q) for y, (p, q) in PW_MG_YR.items()}
    BACKCAST_PW = 0.015
    for y in YEARS:
        if y in pw:
            rows.append(("Prince William", y, pw[y] * 1_000_000, "utility_measured"))
        else:  # 2000-2010
            val = pw[2011] / (1 + BACKCAST_PW) ** (2011 - y)
            rows.append(("Prince William", y, val * 1_000_000, "utility_backcast"))

    df = pd.DataFrame(rows, columns=["county", "year", "water_gal", "water_source"])
    df["water_gal"] = df["water_gal"].round(0)
    df.to_csv(RAW / "utility_water_delivered.csv", index=False)

    (RAW / "utility_water_sources.json").write_text(json.dumps({
        "loudoun": {
            "metric": "Gallons of Water Produced/Purchased (FCWA/Goose Creek/Trap Rock/Community Wells)",
            "table": "Loudoun Water ACFR, Statistical Section, Table 6 'Water Produced and Consumed'",
            "units": "thousand gallons per year", "fiscal_year": "calendar year (Dec 31)",
            "pdfs": {"2005-2014": "lw_2014.pdf p58", "2007-2016": "lw_2016.pdf p64",
                     "2014-2023": "lw_2023.pdf p94", "2016-2025": "lw_2025.pdf p94"},
            "coverage_measured": "2005-2024", "backcast": f"2000-2004 at 2005-2010 CAGR {cagr_lo:.3%}",
            "tier": 1,
        },
        "prince_william": {
            "metric": "Water Produced + Water Purchased",
            "table": "PW Water ACFR, Statistical Section, Table 15 'Service Demand'",
            "units": "million gallons per year", "fiscal_year": "ends June 30 (mapped to same-numbered CY)",
            "pdfs": {"FY2011-FY2020": "pw_FY20.pdf p109", "FY2015-FY2024": "pw_FY24.pdf p119"},
            "coverage_measured": "FY2011-FY2024", "backcast": f"2000-2010 at {BACKCAST_PW:.1%}/yr (Tier 3)",
            "tier": 1,
        },
        "acfr_urls": ACFR_URLS,
    }, indent=2))
    return df


def verify_acfr_pdfs() -> None:
    """Download the ACFR PDFs and assert the transcribed cells match. Opt-in
    (`--verify-acfr`) because the PDFs are ~75 MB and git-ignored."""
    try:
        import pymupdf
    except ImportError:
        sys.exit("verify-acfr needs pymupdf: pip install pymupdf")
    ACFR.mkdir(parents=True, exist_ok=True)
    for name, url in ACFR_URLS.items():
        cached_get(url, ACFR / name)

    def page_text(fn, pg):
        return pymupdf.open(ACFR / fn)[pg - 1].get_text()

    # spot-check a few cells that must appear verbatim in the PDFs
    checks = [
        ("lw_2014.pdf", 58, ["6,598,534", "6,882,769"]),          # Loudoun 2005, 2006
        ("lw_2016.pdf", 64, ["8,702,906", "7,198,969"]),          # Loudoun 2016, 2014
        ("lw_2025.pdf", 94, ["10,040,137", "10,584,910"]),        # Loudoun 2023, 2024
        ("pw_FY20.pdf", 109, ["9,552", "10,465"]),                # PW FY2011, FY2020 purchased
        ("pw_FY24.pdf", 119, ["11,914", "11,354"]),               # PW FY2024, FY2023 purchased
    ]
    bad = []
    for fn, pg, needles in checks:
        txt = page_text(fn, pg)
        for n in needles:
            if n not in txt:
                bad.append(f"{fn} p{pg}: '{n}' not found")
    if bad:
        sys.exit("ACFR verification FAILED:\n  " + "\n  ".join(bad))
    print(f"ACFR verification OK: {len(checks)} pages, "
          f"{sum(len(c[2]) for c in checks)} cells matched")


# --------------------------------------------------------------- USGS (cross-check)
def usgs_water_mgd() -> pd.DataFrame:
    """USGS public-supply total fresh withdrawal (GW+SW), Mgal/d. Cross-check only,
    not used for the manifest (see module docstring)."""
    raw = cached_get(USGS_PS_URL, RAW / "usgs_publicsupply_1985_2015.txt")
    df = pd.read_csv(io.BytesIO(raw), sep="\t", dtype=str)
    df = df[df["State"] == "VA"]
    df["Area.Number"] = pd.to_numeric(df["Area.Number"], errors="coerce")
    rows = []
    for county, area in USGS_AREA.items():
        sub = df[df["Area.Number"] == area]
        for _, rec in sub.iterrows():
            yr = int(rec["Year"])
            if yr < 2000:
                continue
            gw = pd.to_numeric(rec.get("PS.WGWFr"), errors="coerce")
            sw = pd.to_numeric(rec.get("PS.WSWFr"), errors="coerce")
            rows.append({"year": yr, "county": county, "mgd": float(np.nansum([gw, sw]))})
    out = pd.DataFrame(rows)
    out.to_csv(RAW / "usgs_publicsupply_loudoun_pw.csv", index=False)
    return out


# --------------------------------------------------------------------------- NOAA
def _noaa_daily() -> pd.DataFrame:
    """Dulles daily frame with a `tmean` column (TAVG, else (TMAX+TMIN)/2) and `year`."""
    raw = cached_get(NOAA_URL, RAW / "noaa_dulles_daily_2000_2024.csv")
    d = pd.read_csv(io.BytesIO(raw))
    for c in ("TAVG", "TMAX", "TMIN"):
        d[c] = pd.to_numeric(d.get(c), errors="coerce")
    d["tmean"] = d["TAVG"].where(d["TAVG"].notna(), (d["TMAX"] + d["TMIN"]) / 2.0)
    d["year"] = pd.to_datetime(d["DATE"]).dt.year
    return d


def noaa_yearly_degf() -> pd.DataFrame:
    d = _noaa_daily()
    g = d.groupby("year").agg(temp_avg=("tmean", "mean"),
                              n_days=("tmean", "count")).reset_index()
    g.to_csv(RAW / "noaa_dulles_yearly.csv", index=False)
    return g


def cooling_degree_days(base: float = 65.0) -> pd.DataFrame:
    """Annual cooling degree days: sum over the year of max(0, daily_mean_temp - base).
    Regional proxy from the same Dulles daily file: one value per year, applied to
    both counties (same reasoning as temp_avg)."""
    d = _noaa_daily()
    d["cdd"] = (d["tmean"] - base).clip(lower=0)
    g = d.groupby("year").agg(cdd_annual=("cdd", "sum")).reset_index()
    g["cdd_annual"] = g["cdd_annual"].round(1)
    g.to_csv(RAW / "noaa_dulles_cdd.csv", index=False)
    return g


# --------------------------------------------------------------------------- rate
def rate_per_gal() -> pd.DataFrame:
    """Tier-1 2024 anchor $3.86/1000gal; Tier-3 3%/yr back-cast to 2000."""
    anchor_year, anchor_rate = 2024, 3.86 / 1000.0
    esc = 0.03
    rows = [{"year": y, "rate_per_gal": round(anchor_rate * (1 + esc) ** (y - anchor_year), 8)}
            for y in YEARS]
    (RAW / "loudoun_water_rate.json").write_text(json.dumps({
        "tier1_anchor": {"year": anchor_year, "usd_per_1000gal": 3.86,
                         "source": "Loudoun Water, effective 2024-01-01, commercial/tier-1 usage rate"},
        "backcast": {"rate_pct_per_yr": esc, "tier": 3,
                     "note": "matches documented 2021-2023 = 3%/yr; applied 2000-2023"},
        "known_future": {"2025_2027_pct_per_yr": 0.07},
    }, indent=2))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- MW proxy
def estimated_mw() -> pd.DataFrame:
    """Tier-3 log-linear interpolation of corridor DC capacity through Tier-2 anchors."""
    anchors = {2000: 5, 2010: 120, 2015: 450, 2019: 1300, 2024: 4100}
    (RAW / "datacenter_mw_anchors.json").write_text(json.dumps({
        "anchors_corridor_mw": anchors, "tier": 3,
        "anchor_sources": {
            "2019": "Loudoun ~1027 MW commissioned (CBRE, via Loudoun County EDA); with PW share ~1300 corridor",
            "2024": "NoVA data-center electric demand ~4100 MW (JLARC, Dec 2024)",
        },
        "method": "log-linear interp between anchors; split Loudoun 0.85 / PW 0.15 pre-2020, ramping PW to 0.20 by 2024",
    }, indent=2))
    ax = np.array(sorted(anchors))
    ay = np.log(np.array([anchors[y] for y in ax], dtype=float))
    corridor = np.exp(np.interp(YEARS, ax, ay))
    rows = []
    for i, y in enumerate(YEARS):
        pw_share = 0.15 + 0.05 * max(0.0, (y - 2020) / 4.0) if y >= 2020 else 0.15
        rows.append({"year": y, "Loudoun": corridor[i] * (1 - pw_share),
                     "Prince William": corridor[i] * pw_share})
    return pd.DataFrame(rows).set_index("year").round(1)


# ------------------------------------------------------------------------ manifest
def build_manifest() -> pd.DataFrame:
    print("Utility water delivered (ACFR) ..."); water = utility_water_delivered()
    print("USGS withdrawal (cross-check) ...");  usgs_water_mgd()
    print("NOAA Dulles temps ...");              temp = noaa_yearly_degf()
    print("NOAA Dulles CDD (base 65F) ...");     cdd = cooling_degree_days()
    print("Loudoun Water rates ...");            rate = rate_per_gal()
    print("Data-center MW proxy ...");           mw = estimated_mw()

    w = water.set_index(["county", "year"])
    recs = []
    for county in COUNTIES:
        for y in YEARS:
            recs.append({
                "year": y, "county": county,
                "water_gal": float(w.loc[(county, y), "water_gal"]),
                "temp_avg": round(float(temp.loc[temp.year == y, "temp_avg"].iloc[0]), 2),
                "cdd_annual": float(cdd.loc[cdd.year == y, "cdd_annual"].iloc[0]),
                "rate_per_gal": float(rate.loc[rate.year == y, "rate_per_gal"].iloc[0]),
                "estimated_mw": float(mw.loc[y, county]),
                "water_source": w.loc[(county, y), "water_source"],
            })
    man = pd.DataFrame(recs).sort_values(["county", "year"]).reset_index(drop=True)
    man.to_csv(OUT, index=False)
    return man


def validate(man: pd.DataFrame) -> None:
    print("\n=== VALIDATION ===")
    print(f"rows: {len(man)}  (expect {len(YEARS) * len(COUNTIES)} = {len(YEARS)}yr x {len(COUNTIES)}county)")
    print("\ndtypes:\n" + man.dtypes.to_string())
    print("\nNaN per column:\n" + man.isna().sum().to_string())
    print("\nwater_source counts:\n" + man.water_source.value_counts().to_string())
    for county in COUNTIES:
        sub = man[man.county == county]
        missing = sorted(set(YEARS) - set(sub.year))
        meas = sorted(sub.loc[sub.water_source == "utility_measured", "year"])
        back = sorted(sub.loc[sub.water_source == "utility_backcast", "year"])
        test = sorted(sub.loc[(sub.year >= 2020) & (sub.water_source == "utility_measured"), "year"])
        print(f"\n[{county}] rows={len(sub)} missing_years={missing or 'none'}")
        print(f"  utility_measured : {meas}")
        print(f"  utility_backcast : {back}")
        print(f"  real in 2020-2024 test window: {test}  ({len(test)}/5)")
    print("\nhead:\n" + man.head(3).to_string(index=False))
    print("...\ntail:\n" + man.tail(3).to_string(index=False))


if __name__ == "__main__":
    if "--verify-acfr" in sys.argv:
        verify_acfr_pdfs()
    man = build_manifest()
    validate(man)
    print(f"\nwrote {OUT}  ({len(man)} rows)")
