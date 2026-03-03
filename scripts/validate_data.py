#!/usr/bin/env python3
"""
Quick data validation for the county heatwave panel.
Run after: python run.py
"""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"


def main():
    print("=" * 60)
    print("DATA VALIDATION REPORT")
    print("=" * 60)

    # Raw
    acs_files = list(RAW.glob("acs_*_county.parquet"))
    print(f"\nACS parquets: {len(acs_files)} (expect 9 for 2014-2022) {'OK' if len(acs_files) == 9 else 'CHECK'}")
    has_pop = (RAW / "census_population_county.csv").exists()
    print(f"Population FTP file: {'yes' if has_pop else 'no'} (optional, use --use-pop-ftp)")

    # Interim
    feat_path = INTERIM / "acs_features_panel.parquet"
    tgt_path = INTERIM / "county_year_targets.parquet"
    ref_path = INTERIM / "county_fips_reference.csv"
    if feat_path.exists():
        feat = pd.read_parquet(feat_path)
        print(f"\nFeatures panel: {len(feat)} rows, {feat['GEOID'].nunique()} counties")
    if tgt_path.exists():
        tgt = pd.read_parquet(tgt_path)
        print(f"Targets: {len(tgt)} rows {'(no mortality data yet)' if len(tgt) == 0 else ''}")
    if ref_path.exists():
        ref = pd.read_csv(ref_path, dtype=str)
        print(f"FIPS ref: {len(ref)} counties")

    # Final panel
    panel = pd.read_csv(PROCESSED / "county_heatwave_panel.csv", dtype={"GEOID": str})
    n, counties, yrs = len(panel), panel["GEOID"].nunique(), (panel["year"].min(), panel["year"].max())
    print(f"\nFinal panel: {n} rows ({counties} counties x {yrs[1]-yrs[0]+1} years)")
    expected = counties * (yrs[1] - yrs[0] + 1)
    print(f"Row count: {'OK' if n == expected else f'expected {expected}'}")

    # Value checks
    print("\nValue ranges:")
    for col in ["population", "pct_age_65_plus", "poverty_rate", "median_household_income"]:
        if col not in panel.columns:
            continue
        v = pd.to_numeric(panel[col], errors="coerce")
        bad = (v < 0).sum() if col != "poverty_rate" else 0
        print(f"  {col}: min={v.min():.1f}, max={v.max():.1f}, %null={v.isna().mean()*100:.1f}%"
              + (f", {bad} negatives" if bad else ""))

    # Targets
    for col in ["heat_deaths", "heat_death_rate_per_100k"]:
        status = "present" if col in panel.columns and panel[col].notna().any() else "missing (add CDC or --use-nchs)"
        print(f"  {col}: {status}")

    print("\nDone.")


if __name__ == "__main__":
    main()
