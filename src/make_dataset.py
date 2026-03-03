"""
Merge targets into features panel and output final competition-ready dataset.
"""
import pandas as pd
from pathlib import Path

from .config import (
    ACS_FEATURES,
    FIPS_REF,
    POP_PANEL,
    TARGETS_RAW,
    PANEL_PARQUET,
    PANEL_CSV,
    DATA_DICT,
    PROCESSED,
    YEAR_MIN,
    YEAR_MAX,
)
from .quality_features import load_and_fix_features


def _ensure_geoid_str(df):
    """GEOID as 5-char string with leading zeros."""
    if "GEOID" in df.columns:
        df = df.copy()
        df["GEOID"] = df["GEOID"].astype(str).str.zfill(5)
    return df


def _build_data_dictionary(panel):
    """Generate data_dictionary.md with variable definitions and sources."""
    rows = [
        "# County Heatwave Panel – Data Dictionary",
        "",
        "One row per county per year (2010–2022). GEOID = 5-digit FIPS (string).",
        "",
        "## Identifiers",
        "| Variable | Definition | Source |",
        "|----------|------------|--------|",
        "| GEOID | 5-digit county FIPS code | Census |",
        "| year | Calendar year | – |",
        "| state_fips | 2-digit state FIPS | county_fips_reference |",
        "| county_fips | 3-digit county FIPS | county_fips_reference |",
        "| county_name | County name | county_fips_reference |",
        "| state_abbrev | State abbreviation | county_fips_reference |",
        "",
        "## Vulnerability Predictors (Features)",
        "| Variable | Definition | Source | Notes |",
        "|----------|------------|--------|-------|",
        "| population | Population count | Census ACS / FTP | |",
        "| pct_age_65_plus | % age 65+ | ACS B01001 | |",
        "| poverty_rate | % below poverty | ACS B17001 | |",
        "| median_household_income | Median HH income ($) | ACS B19013 | |",
        "| pct_no_hi | % without health insurance | ACS B27001 | NaN for years < 2015 |",
        "| pct_renters | % renter-occupied | ACS B25003 | |",
        "| pct_housing_pre1980 | % housing built pre-1980 | ACS B25034 | |",
        "| log_population | log(population + 1) | Derived | |",
        "| pct_*_z | Year-standardized z-score | Derived | NaN excluded from mean/std |",
        "",
        "## Imputation Indicators",
        "| Variable | Definition |",
        "|----------|------------|",
        "| acs_imputed_pre2014 | 1 if year 2010–2013 (forward-filled from 2014), 0 otherwise |",
        "| pct_no_hi_missing | 1 if year < 2015 (pct_no_hi set to NaN), 0 otherwise |",
        "",
        "## Mortality Targets",
        "| Variable | Definition | Source |",
        "|----------|------------|--------|",
        "| heat_deaths | Heat-related deaths (ICD-10 X30, T67) | CDC WONDER / NCHS |",
        "| heat_death_rate_per_100k | heat_deaths / population * 100000 | Derived |",
        "| rolling_3yr_deaths | Sum of heat_deaths over years t-2..t | Derived |",
        "| rolling_3yr_pop | Sum of population over t-2..t | Derived |",
        "| rolling_3yr_rate_per_100k | rolling_3yr_deaths / rolling_3yr_pop * 100000 | Derived | Preferred for sparsity |",
        "| high_risk_within_year | 1 if rate > median within year | Derived |",
        "| high_risk_overall | 1 if rate > overall median | Derived |",
        "| high_risk_3yr | 1 if rolling_3yr_rate > median (preferred) | Derived |",
        "| deaths_suppressed | 1 if CDC suppressed/unreliable | CDC WONDER |",
    ]
    return "\n".join(rows)


def make_dataset():
    """
    Merge quality-fixed features with targets, output parquet + csv + data_dictionary.
    """
    panel = load_and_fix_features()
    panel = _ensure_geoid_str(panel)

    # Population from FTP if missing
    if POP_PANEL.exists():
        pop = pd.read_parquet(POP_PANEL)
        if panel["population"].isna().any():
            panel = panel.drop(columns=["population"], errors="ignore").merge(
                pop, on=["GEOID", "year"], how="left"
            )
        else:
            pop = pop.rename(columns={"population": "_pop"})
            panel = panel.merge(pop, on=["GEOID", "year"], how="left")
            panel["population"] = panel["population"].fillna(panel["_pop"])
            panel = panel.drop(columns=["_pop"], errors="ignore")

    # Targets
    if TARGETS_RAW.exists():
        tgt = pd.read_parquet(TARGETS_RAW)
        tgt = _ensure_geoid_str(tgt)
        tgt_cols = ["GEOID", "year"] + [
            c for c in tgt.columns
            if c not in ("GEOID", "year", "population")
        ]
        panel = panel.merge(tgt[tgt_cols], on=["GEOID", "year"], how="left")
        # Recompute heat_death_rate if we have deaths but no rate (use panel population)
        if "heat_deaths" in panel.columns and "heat_death_rate_per_100k" in panel.columns:
            pop = pd.to_numeric(panel["population"], errors="coerce")
            mask = (
                panel["heat_death_rate_per_100k"].isna()
                & panel["heat_deaths"].notna()
                & (pop > 0)
            )
            panel.loc[mask, "heat_death_rate_per_100k"] = (
                panel.loc[mask, "heat_deaths"] / pop[mask] * 100_000
            )

    # County ref
    if FIPS_REF.exists():
        ref = pd.read_csv(FIPS_REF, dtype=str)
        ref = _ensure_geoid_str(ref)
        nc = [c for c in ref.columns if c != "GEOID"]
        panel = panel.merge(
            ref[["GEOID"] + nc].drop_duplicates("GEOID"),
            on="GEOID",
            how="left",
        )

    # Sanitize Census sentinels
    if "median_household_income" in panel.columns:
        mhi = pd.to_numeric(panel["median_household_income"], errors="coerce")
        panel["median_household_income"] = mhi.where(mhi > 0)

    panel["log_population"] = (pd.to_numeric(panel["population"], errors="coerce") + 1).transform("log")

    # Filter years
    panel = panel[(panel["year"] >= YEAR_MIN) & (panel["year"] <= YEAR_MAX)]
    panel = _ensure_geoid_str(panel)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(PANEL_PARQUET, index=False)
    panel.to_csv(PANEL_CSV, index=False)
    DATA_DICT.write_text(_build_data_dictionary(panel), encoding="utf-8")
    return panel
