#!/usr/bin/env python3
"""
County Heatwave Mortality – MTF Challenge pipeline.
Builds competition-ready county-year panel with features + heat mortality targets.

Usage:
  python run.py                      # full run (uses CDC WONDER if file exists)
  python run.py --force              # rebuild all outputs
  python run.py --skip-acs           # skip ACS download (use cached)
  python run.py --use-wonder         # use CDC WONDER (default if file exists)
  python run.py --no-wonder          # skip CDC WONDER
  python run.py --use-nchs           # add NCHS mortality FTP
  python run.py --use-pop-ftp        # add population from Census FTP
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
LOGS = ROOT / "logs"

for d in [RAW, INTERIM, PROCESSED, LOGS]:
    d.mkdir(parents=True, exist_ok=True)

from src.config import CDC_WONDER_RAW, FIPS_REF, NCHS_TARGETS
from src.build_targets import build_targets
from src.make_dataset import make_dataset


def log(msg, level="info"):
    getattr(logging, level)(msg)


def _geoid(s, c):
    return str(s).zfill(2) + str(c).zfill(3)


# ---------- ACS ----------
ACS_CHUNK1 = [
    "NAME", "B01003_001E", "B19013_001E",
    "B17001_002E", "B17001_001E",
    "B25003_003E", "B25003_001E",
    "B25034_001E", "B27001_001E",
    "B01001_020E", "B01001_021E", "B01001_022E", "B01001_023E",
    "B01001_024E", "B01001_025E",
    "B01001_044E", "B01001_045E", "B01001_046E", "B01001_047E",
    "B01001_048E", "B01001_049E",
]
ACS_CHUNK2 = [
    "B27001_005E", "B27001_008E", "B27001_011E", "B27001_014E",
    "B27001_017E", "B27001_020E", "B27001_023E", "B27001_026E", "B27001_029E",
    "B27001_032E", "B27001_035E", "B27001_038E", "B27001_041E",
    "B27001_044E", "B27001_047E", "B27001_050E", "B27001_053E", "B27001_056E",
    "B25034_010E", "B25034_011E",
]


def _fetch_acs(year):
    url = f"https://api.census.gov/data/{year}/acs/acs5"
    key = os.environ.get("CENSUS_API_KEY", "")
    params = lambda v: {"get": ",".join(v), "for": "county:*", "in": "state:*", **({"key": key} if key else {})}

    r1 = requests.get(url, params=params(ACS_CHUNK1), timeout=90).json()
    df = pd.DataFrame(r1[1:], columns=r1[0])
    try:
        r2 = requests.get(url, params=params(ACS_CHUNK2), timeout=90).json()
        df2 = pd.DataFrame(r2[1:], columns=r2[0]).drop(columns=[c for c in r2[0] if c in df.columns and c not in ("state", "county")], errors="ignore")
        df = df.merge(df2, on=["state", "county"], how="left")
    except Exception as e:
        log(f"chunk2 failed {year}: {e}")

    df["GEOID"] = df.apply(lambda r: _geoid(r["state"], r["county"]), axis=1)
    for c in df.columns:
        if c not in ("NAME", "state", "county", "GEOID"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    pop = df["B01003_001E"]
    age65 = [c for c in df.columns if "B01001_0" in str(c) and any(f"{i:02d}E" in str(c) for i in [20,21,22,23,24,25,44,45,46,47,48,49])]
    df["population"] = pop
    df["pct_age_65_plus"] = (df[age65].sum(axis=1) / pop.replace(0, float("nan"))) * 100 if age65 else float("nan")
    df["poverty_rate"] = (df["B17001_002E"] / df["B17001_001E"].replace(0, float("nan"))) * 100
    no_hi = [c for c in df.columns if c.startswith("B27001_") and c in ACS_CHUNK2]
    df["pct_no_hi"] = (df[no_hi].sum(axis=1) / df["B27001_001E"].replace(0, float("nan"))) * 100 if no_hi and "B27001_001E" in df.columns else float("nan")
    df["pct_renters"] = (df["B25003_003E"] / df["B25003_001E"].replace(0, float("nan"))) * 100
    old_h = [c for c in ["B25034_010E", "B25034_011E"] if c in df.columns]
    df["pct_housing_pre1980"] = (df[old_h].sum(axis=1) / df["B25034_001E"].replace(0, float("nan"))) * 100 if old_h else float("nan")
    df["median_household_income"] = df["B19013_001E"]
    mhi = pd.to_numeric(df["median_household_income"], errors="coerce")
    df["median_household_income"] = mhi.where(mhi > 0)
    return df


def download_acs(force=False):
    for year in range(2014, 2023):
        out = RAW / f"acs_{year}_county.parquet"
        if out.exists() and not force:
            log(f"ACS {year} exists")
            continue
        log(f"fetching ACS {year}...")
        df = _fetch_acs(year)
        df.to_parquet(out, index=False)


def download_fips(force=False):
    if FIPS_REF.exists() and not force:
        log("FIPS ref exists")
        return
    for url in [
        "https://www2.census.gov/geo/docs/reference/codes2020/national_county2020.txt",
        "https://www2.census.gov/geo/docs/reference/codes2023/national_county2023.txt",
    ]:
        try:
            df = pd.read_csv(url, sep="|", dtype=str, encoding="latin-1")
            break
        except Exception:
            continue
    else:
        raise RuntimeError("Census county urls failed")
    df["GEOID"] = df["STATEFP"].str.zfill(2) + df["COUNTYFP"].str.zfill(3)
    df["state_fips"] = df["STATEFP"].str.zfill(2)
    df["county_fips"] = df["COUNTYFP"].str.zfill(3)
    df = df.rename(columns={"STATE": "state_abbrev", "COUNTYNAME": "county_name"})
    df[["GEOID", "state_fips", "county_fips", "county_name", "state_abbrev"]].drop_duplicates("GEOID").to_csv(FIPS_REF, index=False)


POP_URL = "https://www2.census.gov/programs-surveys/popest/datasets/2020-2022/counties/totals/co-est2022-alldata.csv"


def download_pop_ftp(force=False):
    out = INTERIM / "population_county_year.parquet"
    raw = RAW / "census_population_county.csv"
    if raw.exists() and not force:
        log("pop file exists")
    else:
        log("downloading pop...")
        r = requests.get(POP_URL, timeout=120)
        r.raise_for_status()
        raw.write_bytes(r.content)
    df = pd.read_csv(raw, encoding="latin-1")
    df = df[df["SUMLEV"] == 50]
    df["GEOID"] = df.apply(lambda r: _geoid(int(r["STATE"]), int(r["COUNTY"])), axis=1)
    rows = []
    for _, row in df.iterrows():
        for col in [c for c in df.columns if c.startswith("POPESTIMATE") and c[-4:].isdigit()]:
            y = int(col.replace("POPESTIMATE", ""))
            if y >= 2010:
                rows.append({"GEOID": row["GEOID"], "year": y, "population": row[col]})
    pd.DataFrame(rows).to_parquet(out, index=False)


def download_nchs(force=False):
    import subprocess
    base = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/DVS/mortality"
    for year in range(2018, 2024):
        path = RAW / f"mort_{year}.zip"
        if path.exists() and not force:
            continue
        log(f"downloading mort{year}us.zip...")
        r = requests.get(f"{base}/mort{year}us.zip", timeout=600, stream=True)
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(2**20):
                f.write(chunk)
    heat = {"X30", "T67"}
    rows = []
    for year in range(2018, 2024):
        z = RAW / f"mort_{year}.zip"
        if not z.exists():
            continue
        # System unzip handles Deflate64 (type 9); Python zipfile does not
        try:
            list_out = subprocess.run(["unzip", "-l", str(z)], capture_output=True, text=True, timeout=30)
            name = None
            for ln in list_out.stdout.split("\n"):
                if ".txt" in ln:
                    parts = ln.split()
                    if parts:
                        name = parts[-1]
                        break
            if not name:
                log(f"NCHS {year}: no txt in zip", "warning")
                continue
            out = subprocess.run(["unzip", "-p", str(z), name], capture_output=True, text=True, encoding="latin-1", errors="replace", timeout=300)
            raw = out.stdout if out.returncode == 0 else ""
        except Exception as e:
            log(f"NCHS {year} unzip failed: {e}", "warning")
            continue
        for line in raw.split("\n"):
            if len(line) < 165:
                continue
            uc = line[145:149].strip()
            if uc not in heat:
                continue
            sf, cf = line[160:162].strip().zfill(2), line[162:165].strip().zfill(3)
            g = sf + cf
            if g != "00000":
                rows.append({"GEOID": g, "year": year, "heat_deaths": 1})
    if rows:
        out = pd.DataFrame(rows).groupby(["GEOID", "year"]).size().reset_index(name="heat_deaths")
        out.to_parquet(NCHS_TARGETS, index=False)
        log(f"wrote {NCHS_TARGETS}")
    else:
        log("no heat deaths parsed", "warning")


FEATURE_COLS = ["population", "pct_age_65_plus", "poverty_rate", "median_household_income", "pct_no_hi", "pct_renters", "pct_housing_pre1980"]


def build_features():
    rows = []
    for year in range(2014, 2023):
        p = RAW / f"acs_{year}_county.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        df["year"] = year
        cols = [c for c in ["GEOID", "year"] + FEATURE_COLS if c in df.columns]
        rows.append(df[cols].loc[:, ~df[cols].columns.duplicated()])
    if not rows:
        if FIPS_REF.exists():
            ref = pd.read_csv(FIPS_REF, dtype=str)
            geoids = ref["GEOID"].unique()
        else:
            geoids = []
        df = pd.DataFrame([(g, y) for g in geoids for y in range(2010, 2023)], columns=["GEOID", "year"])
        for c in FEATURE_COLS:
            df[c] = float("nan")
        rows = [df]
    feat = pd.concat(rows, ignore_index=True) if len(rows) > 1 else rows[0]
    geoids = feat["GEOID"].unique()
    panel = pd.DataFrame([(g, y) for g in geoids for y in range(2010, 2023)], columns=["GEOID", "year"])
    fc = [c for c in FEATURE_COLS if c in feat.columns]
    panel = panel.merge(feat[["GEOID", "year"] + fc], on=["GEOID", "year"], how="left")
    panel = panel.sort_values(["GEOID", "year"])
    panel[fc] = panel.groupby("GEOID")[fc].ffill().bfill()
    panel.to_parquet(INTERIM / "acs_features_panel.parquet", index=False)
    log(f"features: {len(panel)} rows")


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.FileHandler(LOGS / "pipeline.log", mode="a"), logging.StreamHandler(sys.stdout)],
    )

    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip-acs", action="store_true")
    p.add_argument("--skip-fips", action="store_true")
    p.add_argument("--use-wonder", action="store_true", help="Use CDC WONDER (default if file exists)")
    p.add_argument("--no-wonder", action="store_true", help="Skip CDC WONDER")
    p.add_argument("--use-nchs", action="store_true")
    p.add_argument("--use-pop-ftp", action="store_true")
    p.add_argument("--check", action="store_true", help="Run modeling readiness check at end")
    args = p.parse_args()

    use_wonder = CDC_WONDER_RAW.exists() and not args.no_wonder
    if args.use_wonder:
        use_wonder = True

    if not args.skip_acs:
        log("1. ACS")
        download_acs(force=args.force)
    if args.use_pop_ftp:
        log("1b. Pop FTP")
        download_pop_ftp(force=args.force)
    if not args.skip_fips:
        log("2. FIPS ref")
        download_fips(force=args.force)
    log("3. Features")
    build_features()
    if args.use_nchs:
        log("4a. NCHS")
        download_nchs(force=args.force)
    log("4. Targets")
    build_targets(use_wonder=use_wonder, use_nchs=args.use_nchs)
    log("5. Merge & output")
    make_dataset()
    if args.check:
        log("6. QA check")
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts" / "check_modeling_readiness.py")], check=False)
    log("Pipeline complete.")


if __name__ == "__main__":
    main()
