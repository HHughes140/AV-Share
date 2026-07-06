#!/usr/bin/env python3
"""AV Insurance Impact Tracker — single-file edition.

Tracks the impact of autonomous vehicles on the insurance market:
  - Live NHTSA Standing General Order ADS incident data (current + archive)
  - Live equity baskets via yfinance (personal-auto insurers vs AV names)
  - Curated, cited research dataset (embedded below; data/seed_data.json
    overrides it if present)
  - Premium-at-risk scenario model for US personal auto, 2025-2040
  - Self-contained HTML dashboard

Usage:
    python av_insurance_tracker.py           # refresh data + build report
    python av_insurance_tracker.py update    # refresh live data only
    python av_insurance_tracker.py report    # build report from cache

Deps: pandas, plotly, yfinance, requests
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

# =========================================================================
# Curated research dataset (built July 2026; every fact carries a source).
# data/seed_data.json overrides this block if the file exists.
# =========================================================================

SEED: dict = {
  "as_of": "2026-07-06",
  "headline_kpis": [
    {"value": "$359B", "label": "US personal auto premium at stake (2024 DWP)", "source": "NAIC 2024 market share data"},
    {"value": "−92%", "label": "Waymo bodily-injury claims vs human drivers (25.3M mi)", "source": "Swiss Re × Waymo, Dec 2024"},
    {"value": "220.6M", "label": "Waymo rider-only miles driven", "source": "Waymo Safety Hub, through Mar 2026"},
    {"value": "$1.37B", "label": "Tesla Insurance written premium, 2025 (+40.7% YoY)", "source": "S&P Global Market Intelligence, May 2026"},
    {"value": "−60%", "label": "Projected US personal auto sector shrinkage by 2040", "source": "KPMG 'Marketplace of Change'"},
    {"value": "$0.23/mi", "label": "Insurance cost per mile by 2040 (from ~$0.50 in 2025)", "source": "Goldman Sachs Research, Jun 2025"}
  ],
  "model_params": {
    "us_personal_auto_premium_b": 359.0,
    "baseline_premium_growth": 0.03,
    "av_claims_frequency_reduction": 0.85,
    "av_severity_multiplier": 1.40,
    "premium_base_source": "NAIC 2024 private passenger auto direct written premium"
  },
  "market_forecasts": [
    {"metric": "Global self-driving car insurance market", "value": "$22.0B (2022) → $88.1B (2032), 15.3% CAGR", "date": "2023", "source": "Allied Market Research", "url": "https://www.alliedmarketresearch.com/self-driving-car-insurance-market-A320163"},
    {"metric": "Global AV insurance market", "value": "$17.5B (2026) → $57.4B (2034), 16.0% CAGR", "date": "2026", "source": "Intel Market Research", "url": "https://www.intelmarketresearch.com/autonomous-vehicle-insurance-market-44606"},
    {"metric": "US self-driving vehicle insurance premiums", "value": "$34B by 2050", "date": "2019 forecast", "source": "Statista", "url": "https://www.statista.com/statistics/979498/forecast-autonomous-vehicle-insurance-premiums-usa/"},
    {"metric": "US auto insurance cost per mile", "value": "~$0.50 (2025) → ~$0.23 (2040) as AVs cut accident frequency", "date": "Jun 2025", "source": "Goldman Sachs Research", "url": "https://www.insurancejournal.com/news/national/2025/06/11/827020.htm"},
    {"metric": "US personal auto sector shrinkage", "value": "−60% by 2040; loss costs ~$125B → <$50B", "date": "Oct 2015", "source": "KPMG 'Marketplace of Change'", "url": "https://www.prnewswire.com/news-releases/autonomous-vehicles-could-shrink-us-personal-auto-insurance-sector-by-60-percent-kpmg-research-300164425.html"},
    {"metric": "Auto insurance loss mix by 2050", "value": "Product liability 57% of auto losses; personal auto falls to 22%", "date": "Jun 2017", "source": "KPMG 'The Chaotic Middle'", "url": "https://www.carriermanagement.com/news/2017/06/28/168560.htm"},
    {"metric": "ADAS drag on US auto loss-cost trend", "value": "−1%/yr today, accelerating to −2% to −3%/yr by 2030 (~50% fleet penetration)", "date": "2025", "source": "Evercore ISI", "url": "https://www.reinsurancene.ws/adas-technology-to-have-significant-impact-on-auto-insurance-industry-evercore-isi/"},
    {"metric": "Global robotaxi market", "value": "~$400B+ by 2035; fleet ~7K (2024) → ~1M (2030) → ~6M (2035)", "date": "Jun 2025", "source": "Goldman Sachs Research", "url": "https://www.goldmansachs.com/insights/articles/robotaxis-to-become-a-400-billion-dollar-market-in-2035"},
    {"metric": "L3+ penetration of new passenger cars", "value": "12% by 2030, 37% advanced AD by 2035 (base case)", "date": "2023 (2026 survey update)", "source": "McKinsey", "url": "https://www.mckinsey.com/industries/automotive-and-assembly/our-insights/autonomous-drivings-future-convenient-and-connected"},
    {"metric": "Motor insurance share of global P&C", "value": "~40% of the ~$2.2T global P&C market", "date": "2025", "source": "Swiss Re Institute", "url": "https://www.swissre.com/reinsurance/insights/global-motor-reinsurance-perspectives.html"},
    {"metric": "Waymo ride volume", "value": "500K paid rides/week across 10 US cities; fleet ~3,067; targeting 1M rides/wk by end-2026", "date": "Mar 2026", "source": "TechCrunch / Waymo", "url": "https://techcrunch.com/2026/03/27/waymo-skyrocketing-ridership-in-one-chart/"},
    {"metric": "Tesla robotaxi (unsupervised)", "value": "~20 unsupervised vehicles, Austin (~245 sq mi); scaling deferred to FSD v15", "date": "Jun 2026", "source": "Electrek / TechTimes", "url": "https://electrek.co/2026/05/26/tesla-robotaxi-fleet-shrinking-not-growing/"}
  ],
  "safety_evidence": [
    {"metric": "Waymo liability claims vs overall human baseline (25.3M rider-only mi)", "value": "−88% property damage, −92% bodily injury", "date": "Dec 2024", "source": "Swiss Re × Waymo", "url": "https://waymo.com/blog/2024/12/new-swiss-re-study-waymo/"},
    {"metric": "Waymo vs latest-gen human-driven vehicles WITH ADAS", "value": "−86% property damage, −90% bodily injury", "date": "Dec 2024", "source": "Swiss Re × Waymo (Reinsurance News)", "url": "https://www.reinsurancene.ws/waymo-shows-90-fewer-claims-than-advanced-human-driven-vehicles-swiss-re/"},
    {"metric": "Raw claim counts in Swiss Re study", "value": "9 PD / 2 BI actual vs 78 PD / 26 BI expected for humans over same miles", "date": "Dec 2024", "source": "Repairer Driven News", "url": "https://www.repairerdrivennews.com/2025/01/16/waymo-swiss-re-study-finds-waymos-autonomous-driving-safer-than-human-driving/"},
    {"metric": "Swiss Re human baseline basis", "value": ">500K claims, >200B miles of exposure data", "date": "Dec 2024", "source": "Waymo blog", "url": "https://waymo.com/blog/2024/12/new-swiss-re-study-waymo/"},
    {"metric": "Waymo rider-only miles", "value": "220.6M (Phoenix 80.6M, SF 67.1M, LA 51.8M, Austin 15.8M, Atlanta 5.4M)", "date": "through Mar 2026", "source": "Waymo Safety Impact hub", "url": "https://waymo.com/safety/impact/"},
    {"metric": "Waymo serious-injury-or-worse crashes vs human benchmark", "value": "−94% (47 fewer than expected)", "date": "through Mar 2026", "source": "Waymo Safety Impact hub", "url": "https://waymo.com/safety/impact/"},
    {"metric": "Waymo airbag-deployment / any-injury crashes", "value": "−82% both (305 / 707 fewer)", "date": "through Mar 2026", "source": "Waymo Safety Impact hub", "url": "https://waymo.com/safety/impact/"},
    {"metric": "Waymo vulnerable road user injury crashes", "value": "−93% pedestrians, −84% cyclists, −84% motorcyclists", "date": "through Mar 2026", "source": "Waymo Safety Impact hub", "url": "https://waymo.com/safety/impact/"},
    {"metric": "Tesla Autopilot crash rate (NOT comparable to Waymo: restraint-deployment crashes, highway-heavy, supervised)", "value": "1 crash per 6.36M mi engaged vs ~1 per 702K mi US average; 3rd consecutive YoY decline", "date": "Q3 2025", "source": "Tesla Vehicle Safety Report (Electrek)", "url": "https://electrek.co/2025/10/22/teslas-autopilot-safety-data-is-getting-worse/"},
    {"metric": "Tesla FSD (Supervised) collision rates", "value": "~5M mi per major collision vs 699K baseline; 1.3B FSD miles in Q3 2025", "date": "Nov 2025", "source": "Tesla / TechCrunch", "url": "https://techcrunch.com/2025/11/14/tesla-releases-detailed-safety-report-after-waymo-co-ceo-called-for-more-data/"},
    {"metric": "HLDI ADAS bundle study (Mazda): frequency down, severity UP", "value": "−39% property-damage-liability claim frequency (best bundle) but claim severity rose for most bundles", "date": "Mar 2026", "source": "HLDI / Repairer Driven News", "url": "https://www.repairerdrivennews.com/2026/03/31/highway-data-loss-institute-adas-increase-safety-benefits-collision-severity-and-repair-costs/"},
    {"metric": "ADAS share of average repair cost", "value": "37.6% of total repair cost; minor front collision adds $1,541 of ADAS cost", "date": "Dec 2023", "source": "AAA", "url": "https://newsroom.aaa.com/wp-content/uploads/2023/11/Report_Cost-of-ADAS-Repairs-FINAL-23.pdf"},
    {"metric": "Repair appraisals requiring ADAS calibration", "value": "0.9% (2017) → >23% (2025); avg calibration fee ~doubled to ~$500", "date": "Nov 2025", "source": "CCC Intelligent Solutions", "url": "https://www.cccis.com/news-and-insights/posts/the-current-state-of-calibrations-a-turning-point-for-collision-repair"}
  ],
  "us_personal_auto_market_share": [
    {"insurer": "State Farm", "share_pct": 18.9, "dwp_b": 65.9, "year": 2024},
    {"insurer": "Progressive", "share_pct": 16.7, "dwp_b": 60.1, "year": 2024},
    {"insurer": "Berkshire (GEICO)", "share_pct": 11.6, "dwp_b": 41.3, "year": 2024},
    {"insurer": "Allstate", "share_pct": 10.2, "dwp_b": 35.6, "year": 2024},
    {"insurer": "USAA", "share_pct": 6.2, "dwp_b": 21.8, "year": 2024},
    {"insurer": "Farmers", "share_pct": 3.8, "dwp_b": 13.7, "year": 2024},
    {"insurer": "Liberty Mutual", "share_pct": 3.3, "dwp_b": 11.7, "year": 2024},
    {"insurer": "Travelers", "share_pct": 2.0, "dwp_b": 7.0, "year": 2024},
    {"insurer": "Auto Club (AAA)", "share_pct": 1.8, "dwp_b": 6.5, "year": 2024},
    {"insurer": "American Family", "share_pct": 1.7, "dwp_b": None, "year": 2024},
    {"insurer": "Tesla Insurance", "share_pct": 0.38, "dwp_b": 1.37, "year": 2025}
  ],
  "av_insurance_players": [
    {"company": "Tesla Insurance", "category": "OEM captive", "position": "$1.37B 2025 DPW (+40.7% YoY), 13 states; real-time pricing where every FSD (Supervised) mile scores a perfect Safety Score of 100; direct loss ratio 100.4% — ~40pts worse than industry", "date": "May 2026", "source": "S&P Global / Carrier Management", "url": "https://www.spglobal.com/market-intelligence/en/news-insights/articles/2026/5/tesla-s-insurance-premiums-jump-over-40-to-1-37b-in-2025-101327359"},
    {"company": "Waymo (Alphabet)", "category": "AV operator", "position": "Self-carried commercial liability (CPUC requires $5M per-vehicle policy); Swiss Re relationship supplies actuarial claims baselines — the de facto industry benchmark", "date": "2026", "source": "Fielding Law / Swiss Re studies", "url": "https://fieldinglawfirm.com/waymo-insurance/"},
    {"company": "Marsh + Apollo ibott (for Uber)", "category": "Broker / Lloyd's facility", "position": "AVIP: first dedicated AV insurance facility — primary + excess liability under one master policy covering Uber's AV partners globally", "date": "Mar 2026", "source": "Marsh press release", "url": "https://www.marsh.com/en/about/media/marsh-and-apollo.html"},
    {"company": "Zoox (Amazon)", "category": "AV operator", "position": "Self-insured commercial auto; Las Vegas robotaxi service live, expanding to Austin & Miami; new plant targets 10K robotaxis/yr", "date": "2026", "source": "Insurance Journal / CNBC", "url": "https://www.insurancejournal.com/news/west/2025/11/19/848171.htm"},
    {"company": "Koop Technologies", "category": "Specialty MGA", "position": "Lloyd's coverholder for AV/robotics ('Singularity Package'); backed by Hyundai & Kia strategic investment", "date": "Oct 2023", "source": "Lloyd's Lab / FinSMEs", "url": "https://www.finsmes.com/2023/10/koop-technologies-receives-investment-from-hyundai-and-kia.html"},
    {"company": "Avinew", "category": "Specialty MGA", "position": "Prices personal auto on actual ADAS/autonomous feature usage; $5M seed (Crosscut, American Family Ventures)", "date": "2019", "source": "Insurance Journal", "url": "https://www.insurancejournal.com/news/national/2019/01/30/516145.htm"},
    {"company": "Swiss Re", "category": "Reinsurer", "position": "Waymo claims-baseline studies; Luminar deal to quantify ADAS/AV risk reduction for pricing — positioning as the AV actuarial data hub", "date": "2023-2026", "source": "Luminar 8-K / Waymo blog", "url": "https://waymo.com/blog/2024/12/new-swiss-re-study-waymo/"},
    {"company": "Munich Re", "category": "Reinsurer", "position": "Co-founded Mobility Technology Center for AV risk models; underwrites North American AV trucking via Munich Re Specialty; estimates ~80% of accidents avoidable", "date": "2023-2025", "source": "Munich Re / in-tech", "url": "https://www.munichre.com/en/insights/mobility-and-transport/liability-autonomous-vehicles.html"},
    {"company": "AXA XL", "category": "Commercial specialty", "position": "Single modular AV policy (liability + cyber + trial interruption); insured Oxbotica since 2016, UK DRIVEN consortium", "date": "Jul 2020", "source": "AXA XL", "url": "https://axaxl.com/press-releases/axa-xl-launches-single-customisable-policy-for-autonomous-vehicles"},
    {"company": "Travelers", "category": "Incumbent", "position": "'Insuring Autonomy' position paper: argues auto insurance (not product liability) should stay the primary AV compensation mechanism; sells cover to AV tech companies", "date": "Jan 2021", "source": "Business Wire", "url": "https://www.businesswire.com/news/home/20210125005403/en/Travelers-Releases-Position-Paper-on-Insuring-Autonomous-Vehicles"},
    {"company": "Progressive", "category": "Incumbent", "position": "Sees slow fleet turnover (avg vehicle age 13 yrs) delaying AV impact; notes Tesla Model 3 shows HIGHER loss costs than comparable EVs in its book", "date": "Mar 2026", "source": "Repairer Driven News (investor day)", "url": "https://www.repairerdrivennews.com/2026/03/10/progressive-investors-hear-about-ai-strategies-successes/"},
    {"company": "Allstate", "category": "Incumbent", "position": "CEO: autonomy is 'a curveball we've been watching for fifteen years' — counts 2B+ miles of telematics data as its adaptation asset", "date": "Feb 2026", "source": "Q4 2025 earnings call", "url": "https://www.fool.com/earnings/call-transcripts/2026/02/05/allstate-all-q4-2025-earnings-call-transcript/"},
    {"company": "Bot Auto (via Marsh)", "category": "AV trucking", "position": "Comprehensive program (auto liability, property, GL, cargo, cyber) with A-rated carrier enabling driverless Houston-San Antonio freight", "date": "Nov 2025", "source": "FreightWaves", "url": "https://www.freightwaves.com/news/bot-auto-partners-with-marsh-for-custom-autonomous-truck-fleet-insurance"},
    {"company": "Kodiak AI", "category": "AV trucking", "position": "Tech provider assumes liability when driverless system fully engaged; insurers exploring shared-risk pooled policies across OEM/developer/fleet", "date": "2025", "source": "Equipment Finance News", "url": "https://equipmentfinancenews.com/news/transportation/kodiak-ai-paccar-weigh-in-on-liability-insurance-questions-looming-over-autonomous-trucking/"}
  ]
}


def load_seed() -> dict:
    """Embedded seed, overridden by data/seed_data.json when present."""
    override = DATA_DIR / "seed_data.json"
    if override.exists():
        with open(override) as f:
            return json.load(f)
    return SEED


# =========================================================================
# Live data sources
# =========================================================================

# NHTSA publishes SGO crash reports as CSVs (sometimes zipped). The ADS file
# covers SAE L4/L5 (true autonomous) incidents; ADAS covers L2 (e.g. Tesla
# Autopilot/FSD supervised). The current-period file only holds the latest
# reporting window; the Archive file holds Jul 2021 - Jun 2025. We fetch and
# merge both, deduping on Report ID (keep latest report version).
NHTSA_BASE = "https://static.nhtsa.gov/odi/ffdd/sgo-2021-01"
NHTSA_URLS = {
    ("ADS", "current"): [f"{NHTSA_BASE}/SGO-2021-01_Incident_Reports_ADS.csv",
                         f"{NHTSA_BASE}/SGO-2021-01_Incident_Reports_ADS.zip"],
    ("ADS", "archive"): [f"{NHTSA_BASE}/Archive-2021-2025/SGO-2021-01_Incident_Reports_ADS.csv",
                         f"{NHTSA_BASE}/Archive-2021-2025/SGO-2021-01_Incident_Reports_ADS.zip"],
    ("ADAS", "current"): [f"{NHTSA_BASE}/SGO-2021-01_Incident_Reports_ADAS.csv",
                          f"{NHTSA_BASE}/SGO-2021-01_Incident_Reports_ADAS.zip"],
    ("ADAS", "archive"): [f"{NHTSA_BASE}/Archive-2021-2025/SGO-2021-01_Incident_Reports_ADAS.csv",
                          f"{NHTSA_BASE}/Archive-2021-2025/SGO-2021-01_Incident_Reports_ADAS.zip"],
}

# Market proxies. No pure-play public AV insurer exists, so we track two
# baskets: personal-auto incumbents (premium at risk) and AV-exposed names.
INSURER_TICKERS = {"PGR": "Progressive", "ALL": "Allstate", "TRV": "Travelers",
                   "KMPR": "Kemper", "ROOT": "Root", "LMND": "Lemonade"}
AV_TICKERS = {"GOOGL": "Alphabet (Waymo)", "TSLA": "Tesla", "UBER": "Uber",
              "MBLY": "Mobileye", "AUR": "Aurora"}

CACHE_MAX_AGE_DAYS = 7


def _cache_fresh(path: Path, max_age_days: int = CACHE_MAX_AGE_DAYS) -> bool:
    if not path.exists():
        return False
    age = datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)
    return age < timedelta(days=max_age_days)


def _download_csv(urls: list[str]) -> pd.DataFrame | None:
    headers = {"User-Agent": "Mozilla/5.0 (av-insurance-tracker)"}
    for url in urls:
        try:
            resp = requests.get(url, headers=headers, timeout=120)
            if resp.status_code != 200:
                continue
            if url.endswith(".zip") or resp.content[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                    if not csv_names:
                        continue
                    with zf.open(csv_names[0]) as f:
                        return pd.read_csv(f, low_memory=False)
            return pd.read_csv(io.BytesIO(resp.content), low_memory=False)
        except Exception as exc:  # noqa: BLE001 - any URL failure -> try next
            print(f"  ! {url}: {exc}")
    return None


def _dedupe_reports(df: pd.DataFrame) -> pd.DataFrame:
    """One row per unique incident: keep the latest version of each Report ID."""
    id_col = next((c for c in df.columns if c.lower().strip() == "report id"), None)
    ver_col = next((c for c in df.columns if "report version" in c.lower()), None)
    if id_col is None:
        return df
    if ver_col is not None:
        df = df.sort_values(ver_col)
    return df.drop_duplicates(subset=[id_col], keep="last")


def fetch_nhtsa_incidents(kind: str = "ADS", force: bool = False) -> pd.DataFrame | None:
    """Fetch + merge NHTSA SGO incident reports ('ADS' or 'ADAS'), with caching."""
    cache = DATA_DIR / f"nhtsa_{kind.lower()}_incidents.csv"
    if not force and _cache_fresh(cache):
        return pd.read_csv(cache, low_memory=False)
    frames = []
    for label in ("archive", "current"):
        df = _download_csv(NHTSA_URLS[(kind, label)])
        if df is not None:
            frames.append(df)
        else:
            print(f"  ! NHTSA {kind} {label} file unavailable")
    if frames:
        merged = _dedupe_reports(pd.concat(frames, ignore_index=True))
        DATA_DIR.mkdir(exist_ok=True)
        merged.to_csv(cache, index=False)
        print(f"  fetched {len(merged):,} unique NHTSA {kind} incident reports")
        return merged
    if cache.exists():
        print(f"  ! download failed, using stale cache for {kind}")
        return pd.read_csv(cache, low_memory=False)
    print(f"  ! no NHTSA {kind} data available")
    return None


def fetch_market_proxies(period: str = "3y", force: bool = False) -> pd.DataFrame | None:
    """Daily adjusted closes for insurer + AV baskets via yfinance."""
    cache = DATA_DIR / "market_proxies.csv"
    if not force and _cache_fresh(cache, max_age_days=2):
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    try:
        import yfinance as yf

        tickers = list(INSURER_TICKERS) + list(AV_TICKERS)
        raw = yf.download(tickers, period=period, auto_adjust=True, progress=False)
        closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
        closes = closes.dropna(how="all")
        if closes.empty:
            raise RuntimeError("yfinance returned no data")
        DATA_DIR.mkdir(exist_ok=True)
        closes.to_csv(cache)
        print(f"  fetched {len(closes):,} days of prices for {len(tickers)} tickers")
        return closes
    except Exception as exc:  # noqa: BLE001
        print(f"  ! market proxy fetch failed: {exc}")
        if cache.exists():
            return pd.read_csv(cache, index_col=0, parse_dates=True)
        return None


# =========================================================================
# Metrics & scenario models
# =========================================================================

def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        for key, orig in lower.items():
            if cand in key:
                return orig
    return None


def ads_incident_trends(df: pd.DataFrame) -> dict:
    """Monthly ADS incident counts overall and for top reporting operators."""
    date_col = _find_col(df, ["incident date", "report submission date"])
    maker_col = _find_col(df, ["reporting entity", "make"])
    out: dict = {}
    if date_col is None:
        return out
    d = df.copy()
    # NHTSA redacts day-of-month: dates look like "MAY-2026"
    d["_date"] = pd.to_datetime(d[date_col], format="%b-%Y", errors="coerce")
    if d["_date"].isna().all():
        d["_date"] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.dropna(subset=["_date"])
    d["_month"] = d["_date"].dt.to_period("M").dt.to_timestamp()
    out["monthly_total"] = d.groupby("_month").size()
    out["total_reports"] = len(df)
    out["date_range"] = (d["_date"].min(), d["_date"].max())
    if maker_col:
        top = d[maker_col].value_counts().head(8)
        out["by_operator"] = top
        pivot = (
            d[d[maker_col].isin(top.index)]
            .groupby(["_month", maker_col])
            .size()
            .unstack(fill_value=0)
        )
        out["monthly_by_operator"] = pivot
    sev_col = _find_col(df, ["highest injury severity"])
    if sev_col:
        out["severity_mix"] = df[sev_col].fillna("Unknown").value_counts()
    return out


def logistic_adoption(years: np.ndarray, midpoint: float, steepness: float,
                      ceiling: float) -> np.ndarray:
    """Share of vehicle-miles driven autonomously (L4+), logistic curve."""
    return ceiling / (1.0 + np.exp(-steepness * (years - midpoint)))


def premium_at_risk(seed: dict) -> pd.DataFrame:
    """Scenario model of US personal auto premium erosion from AV adoption.

    Mechanics per autonomous mile:
      - that mile's expected loss leaves the personal-auto pool
      - a fraction returns as commercial/product-liability premium, shrunk by
        the AV claims-frequency reduction and inflated by severity (repair cost)
    """
    p = seed["model_params"]
    base = p["us_personal_auto_premium_b"]          # $B direct written premium
    growth = p["baseline_premium_growth"]           # nominal growth absent AVs
    freq_red = p["av_claims_frequency_reduction"]   # e.g. 0.85 from Swiss Re/Waymo
    sev_mult = p["av_severity_multiplier"]          # sensor repair cost inflation

    years = np.arange(2025, 2041)
    scenarios = {
        "Conservative": dict(midpoint=2040, steepness=0.30, ceiling=0.45),
        "Base": dict(midpoint=2036, steepness=0.38, ceiling=0.60),
        "Aggressive": dict(midpoint=2033, steepness=0.45, ceiling=0.75),
    }
    rows = []
    for name, kw in scenarios.items():
        adoption = logistic_adoption(years.astype(float), **kw)
        baseline = base * (1 + growth) ** (years - 2025)
        personal = baseline * (1 - adoption)
        # loss cost of autonomous miles relative to human miles
        av_loss_factor = (1 - freq_red) * sev_mult
        commercial_av = baseline * adoption * av_loss_factor
        rows.append(pd.DataFrame({
            "year": years,
            "scenario": name,
            "av_miles_share": adoption,
            "baseline_premium_b": baseline,
            "personal_auto_premium_b": personal,
            "av_commercial_product_premium_b": commercial_av,
            "total_auto_premium_b": personal + commercial_av,
            "premium_at_risk_b": baseline - (personal + commercial_av),
        }))
    return pd.concat(rows, ignore_index=True)


def liability_shift(par: pd.DataFrame, scenario: str = "Base") -> pd.DataFrame:
    """Share of total auto-related premium by line, for one scenario."""
    d = par[par["scenario"] == scenario].copy()
    total = d["personal_auto_premium_b"] + d["av_commercial_product_premium_b"]
    d["personal_share"] = d["personal_auto_premium_b"] / total
    d["commercial_product_share"] = d["av_commercial_product_premium_b"] / total
    return d


def market_share_tables(seed: dict) -> dict:
    """Incumbent personal-auto shares + AV-insurance player landscape."""
    return {"incumbents": pd.DataFrame(seed["us_personal_auto_market_share"]),
            "av_players": pd.DataFrame(seed["av_insurance_players"])}


def basket_performance(closes: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight indexed (100 = start) performance of the two baskets."""
    closes = closes.sort_index().ffill()
    out = {}
    for label, members in [("Personal-auto insurers", INSURER_TICKERS),
                           ("AV-exposed names", AV_TICKERS)]:
        cols = [t for t in members if t in closes.columns]
        if not cols:
            continue
        sub = closes[cols].dropna(how="all")
        rets = sub.pct_change(fill_method=None).fillna(0.0)
        out[label] = (1 + rets.mean(axis=1)).cumprod() * 100
    return pd.DataFrame(out)


# =========================================================================
# HTML dashboard
# =========================================================================

PALETTE = ["#2563eb", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6",
           "#14b8a6", "#f97316", "#64748b"]

CSS = """
body { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif;
       margin: 0; background: #f8fafc; color: #0f172a; }
.wrap { max-width: 1180px; margin: 0 auto; padding: 24px; }
h1 { font-size: 26px; margin-bottom: 4px; }
h2 { font-size: 19px; margin: 36px 0 8px; border-bottom: 2px solid #e2e8f0;
     padding-bottom: 6px; }
.sub { color: #64748b; font-size: 13px; margin-bottom: 20px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
         gap: 12px; margin: 18px 0; }
.card { background: white; border-radius: 10px; padding: 14px 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,.08); }
.card .v { font-size: 22px; font-weight: 700; }
.card .l { font-size: 12px; color: #64748b; margin-top: 2px; }
.card .s { font-size: 10px; color: #94a3b8; margin-top: 6px; }
table.facts { border-collapse: collapse; width: 100%; background: white;
              font-size: 13px; box-shadow: 0 1px 3px rgba(0,0,0,.08);
              border-radius: 10px; overflow: hidden; }
table.facts th { background: #1e293b; color: white; text-align: left;
                 padding: 8px 10px; font-size: 12px; }
table.facts td { padding: 7px 10px; border-top: 1px solid #e2e8f0; }
table.facts tr:hover td { background: #f1f5f9; }
a { color: #2563eb; text-decoration: none; }
.chart { background: white; border-radius: 10px; padding: 8px;
         box-shadow: 0 1px 3px rgba(0,0,0,.08); margin: 14px 0; }
.note { font-size: 12px; color: #64748b; margin: 6px 0 0 2px; }
"""


def _fig_html(fig: go.Figure, include_js: bool) -> str:
    fig.update_layout(
        template="plotly_white", font=dict(size=12),
        margin=dict(l=50, r=20, t=50, b=40), colorway=PALETTE,
        legend=dict(orientation="h", y=-0.18),
    )
    js = "cdn" if include_js else False
    return ("<div class='chart'>"
            + fig.to_html(full_html=False, include_plotlyjs=js,
                          config={"displayModeBar": False})
            + "</div>")


def _kpi_cards(cards: list[dict]) -> str:
    html = "<div class='cards'>"
    for c in cards:
        html += (f"<div class='card'><div class='v'>{c['value']}</div>"
                 f"<div class='l'>{c['label']}</div>"
                 f"<div class='s'>{c.get('source', '')}</div></div>")
    return html + "</div>"


def _facts_table(facts: list[dict], columns: list[tuple[str, str]]) -> str:
    head = "".join(f"<th>{title}</th>" for _, title in columns)
    rows = ""
    for f in facts:
        cells = ""
        for key, _ in columns:
            val = f.get(key, "")
            if key == "source" and f.get("url"):
                val = f"<a href='{f['url']}' target='_blank'>{val}</a>"
            cells += f"<td>{val}</td>"
        rows += f"<tr>{cells}</tr>"
    return f"<table class='facts'><tr>{head}</tr>{rows}</table>"


def build_report(seed: dict, trends: dict, par: pd.DataFrame,
                 shift: pd.DataFrame, shares: dict,
                 baskets: pd.DataFrame | None) -> Path:
    sections: list[str] = []
    first_chart = [True]

    def chart(fig: go.Figure) -> str:
        html = _fig_html(fig, include_js=first_chart[0])
        first_chart[0] = False
        return html

    # ---- KPI header --------------------------------------------------
    sections.append(_kpi_cards(seed["headline_kpis"]))

    # ---- Premium at risk ---------------------------------------------
    sections.append("<h2>1 · Premium at Risk — US Personal Auto (scenario model)</h2>")
    fig = go.Figure()
    for i, sc in enumerate(["Conservative", "Base", "Aggressive"]):
        d = par[par["scenario"] == sc]
        fig.add_trace(go.Scatter(x=d["year"], y=d["personal_auto_premium_b"],
                                 name=f"{sc} — personal auto premium",
                                 line=dict(color=PALETTE[i], width=3)))
        fig.add_trace(go.Scatter(x=d["year"], y=d["baseline_premium_b"],
                                 name="No-AV baseline" if i == 0 else None,
                                 showlegend=(i == 0),
                                 line=dict(color="#94a3b8", dash="dot")))
    fig.update_layout(title="US personal auto direct written premium ($B), 2025–2040",
                      yaxis_title="$B")
    sections.append(chart(fig))
    p = seed["model_params"]
    sections.append(
        f"<p class='note'>Model: logistic AV miles-share adoption; each autonomous "
        f"mile removes its expected loss from personal lines and returns "
        f"(1 − {p['av_claims_frequency_reduction']:.0%} frequency reduction) × "
        f"{p['av_severity_multiplier']:.2f} severity multiplier as commercial/product "
        f"premium. Baseline growth {p['baseline_premium_growth']:.1%}/yr from "
        f"${p['us_personal_auto_premium_b']:.0f}B ({p['premium_base_source']}).</p>")

    # ---- Liability shift ----------------------------------------------
    sections.append("<h2>2 · Liability Shift — Personal Lines → Commercial / Product (Base case)</h2>")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=shift["year"], y=shift["personal_share"] * 100,
                             stackgroup="one", name="Personal auto share (%)"))
    fig.add_trace(go.Scatter(x=shift["year"],
                             y=shift["commercial_product_share"] * 100,
                             stackgroup="one",
                             name="Commercial / product liability share (%)"))
    fig.update_layout(title="Share of total auto-related premium by line",
                      yaxis_title="%", yaxis=dict(range=[0, 100]))
    sections.append(chart(fig))

    # ---- NHTSA incidents ----------------------------------------------
    sections.append("<h2>3 · Live Feed — NHTSA ADS Incident Reports (Standing General Order)</h2>")
    if trends and "monthly_total" in trends:
        lo, hi = trends["date_range"]
        sections.append(_kpi_cards([
            {"value": f"{trends['total_reports']:,}",
             "label": "ADS incident reports filed to date",
             "source": "NHTSA SGO 2021-01, live download"},
            {"value": hi.strftime("%b %Y"),
             "label": "Most recent incident in feed",
             "source": f"Data span {lo:%b %Y} – {hi:%b %Y}"},
        ]))
        if "monthly_by_operator" in trends:
            pv = trends["monthly_by_operator"]
            fig = go.Figure()
            for colname in pv.columns:
                fig.add_trace(go.Bar(x=pv.index, y=pv[colname], name=str(colname)[:28]))
            fig.update_layout(barmode="stack",
                              title="Monthly ADS incident reports by operator")
            sections.append(chart(fig))
        if "severity_mix" in trends:
            sev = trends["severity_mix"]
            fig = go.Figure(go.Pie(labels=sev.index.astype(str), values=sev.values,
                                   hole=0.45))
            fig.update_layout(title="Highest injury severity mix (all ADS reports)")
            sections.append(chart(fig))
        sections.append(
            "<p class='note'>Reporting caveat: SGO counts are report filings, not "
            "a crash rate — they scale with fleet miles and each operator's "
            "reporting practices. Rising counts largely track robotaxi fleet "
            "expansion, not deteriorating safety. Use per-mile rates "
            "(section 4) for safety comparisons.</p>")
    else:
        sections.append("<p class='note'>NHTSA feed unavailable at build time — "
                        "run <code>update</code> to retry.</p>")

    # ---- Safety evidence ----------------------------------------------
    sections.append("<h2>4 · Safety Evidence — the actuarial case</h2>")
    sections.append(_facts_table(seed["safety_evidence"],
                                 [("metric", "Metric"), ("value", "Value"),
                                  ("date", "As of"), ("source", "Source")]))

    # ---- Market share --------------------------------------------------
    sections.append("<h2>5 · Market Share — who holds the premium today</h2>")
    inc = shares["incumbents"]
    fig = go.Figure(go.Bar(x=inc["share_pct"], y=inc["insurer"],
                           orientation="h", marker_color=PALETTE[0],
                           text=[f"{v}%" for v in inc["share_pct"]],
                           textposition="outside"))
    fig.update_layout(title=f"US personal auto market share ({inc['year'].iloc[0]}, NAIC)",
                      xaxis_title="% of direct written premium",
                      yaxis=dict(autorange="reversed"), height=420)
    sections.append(chart(fig))

    sections.append("<h2>6 · The AV Insurance Race — players & positioning</h2>")
    sections.append(_facts_table(seed["av_insurance_players"],
                                 [("company", "Company"), ("category", "Category"),
                                  ("position", "AV positioning"),
                                  ("date", "As of"), ("source", "Source")]))

    # ---- Market forecasts ----------------------------------------------
    sections.append("<h2>7 · Analyst Forecasts — AV insurance market sizing</h2>")
    sections.append(_facts_table(seed["market_forecasts"],
                                 [("metric", "Metric"), ("value", "Value"),
                                  ("date", "As of"), ("source", "Source")]))

    # ---- Equity baskets -------------------------------------------------
    sections.append("<h2>8 · Market Proxy — insurer vs AV-exposed equity baskets</h2>")
    if baskets is not None and not baskets.empty:
        fig = go.Figure()
        for col in baskets.columns:
            fig.add_trace(go.Scatter(x=baskets.index, y=baskets[col], name=col,
                                     line=dict(width=2.5)))
        fig.update_layout(title="Equal-weight total-return index (start = 100)",
                          yaxis_title="Index")
        sections.append(chart(fig))
        sections.append("<p class='note'>Insurer basket: PGR, ALL, TRV, KMPR, ROOT, "
                        "LMND. AV basket: GOOGL, TSLA, UBER, MBLY, AUR. A crude "
                        "sentiment proxy for 'disruptor vs disrupted'.</p>")
    else:
        sections.append("<p class='note'>Price data unavailable — run "
                        "<code>update</code> to retry.</p>")

    # ---- assemble -------------------------------------------------------
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    html = f"""<!doctype html><html><head><meta charset='utf-8'>
<title>AV Insurance Impact Tracker</title><style>{CSS}</style></head>
<body><div class='wrap'>
<h1>🚗 Autonomous Vehicle × Insurance — Impact Tracker</h1>
<div class='sub'>Generated {stamp} · curated research as of {seed['as_of']} ·
NHTSA + market data fetched live · all sources linked inline</div>
{''.join(sections)}
<p class='note' style='margin-top:30px'>Not investment or actuarial advice.
Scenario model parameters are editable in the SEED block of this script.</p>
</div></body></html>"""

    REPORTS_DIR.mkdir(exist_ok=True)
    out = REPORTS_DIR / "av_insurance_tracker.html"
    out.write_text(html)
    return out


# =========================================================================
# CLI
# =========================================================================

def cmd_report(force: bool = False) -> None:
    seed = load_seed()
    ads = fetch_nhtsa_incidents("ADS", force=force)
    prices = fetch_market_proxies(force=force)

    trends = ads_incident_trends(ads) if ads is not None else {}
    par = premium_at_risk(seed)
    shift = liability_shift(par)
    shares = market_share_tables(seed)
    baskets = basket_performance(prices) if prices is not None else None

    out = build_report(seed, trends, par, shift, shares, baskets)
    print(f"Report written to {out}")

    base_2035 = par.query("scenario == 'Base' and year == 2035").iloc[0]
    print("\n--- Base-case snapshot (2035) ---")
    print(f"  AV share of miles:        {base_2035['av_miles_share']:.0%}")
    print(f"  Personal auto premium:    ${base_2035['personal_auto_premium_b']:.0f}B "
          f"(vs ${base_2035['baseline_premium_b']:.0f}B no-AV baseline)")
    print(f"  AV commercial/product:    ${base_2035['av_commercial_product_premium_b']:.0f}B")
    print(f"  Net premium at risk:      ${base_2035['premium_at_risk_b']:.0f}B")
    if trends:
        print(f"  NHTSA ADS reports total:  {trends.get('total_reports', 'n/a'):,}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="av_insurance_tracker",
        description="Autonomous vehicle impact tracker for the insurance market")
    parser.add_argument("command", nargs="?", default="all",
                        choices=["update", "report", "all"],
                        help="update: refresh live data; report: build dashboard "
                             "from cache; all: both (default)")
    args = parser.parse_args()

    if args.command == "update":
        print("Updating live data sources...")
        fetch_nhtsa_incidents("ADS", force=True)
        fetch_market_proxies(force=True)
    elif args.command == "report":
        cmd_report(force=False)
    else:
        cmd_report(force=True)


if __name__ == "__main__":
    sys.exit(main())
