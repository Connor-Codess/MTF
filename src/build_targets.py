"""
Build county-year target table from CDC WONDER and/or NCHS.
- heat_deaths, heat_death_rate_per_100k
- rolling 3-year rates (preferred for sparsity)
- high_risk_within_year, high_risk_overall, high_risk_3yr
"""
import warnings
import pandas as pd
from pathlib import Path

from .config import (
    CDC_WONDER_RAW,
    FIPS_REF,
    INTERIM,
    ACS_FEATURES,
    POP_PANEL,
    NCHS_TARGETS,
    TARGETS_RAW,
    YEAR_MIN,
    YEAR_MAX,
)
from .load_cdc_wonder import load_cdc_wonder


def _load_wonder_targets():
    """Load CDC WONDER if file exists."""
    if not CDC_WONDER_RAW.exists():
        return None
    return load_cdc_wonder()


def _load_nchs_targets():
    """Load NCHS parquet if exists."""
    if not NCHS_TARGETS.exists():
        return None
    df = pd.read_parquet(NCHS_TARGETS)
    df["population"] = None
    df["deaths_suppressed"] = False
    return df


def _merge_sources(wonder_df, nchs_df):
    """
    Combine WONDER and NCHS. Prefer WONDER for overlapping county-years;
    fill gaps with NCHS where WONDER is missing.
    """
    if wonder_df is not None and not wonder_df.empty and nchs_df is not None and not nchs_df.empty:
        wonder_keys = set(zip(wonder_df["GEOID"].astype(str), wonder_df["year"]))
        nchs_only = nchs_df[
            ~nchs_df.apply(
                lambda r: (str(r["GEOID"]), r["year"]) in wonder_keys, axis=1
            )
        ]
        combined = pd.concat([wonder_df, nchs_only], ignore_index=True)
    elif wonder_df is not None and not wonder_df.empty:
        combined = wonder_df.copy()
    elif nchs_df is not None and not nchs_df.empty:
        combined = nchs_df.copy()
    else:
        return None

    combined = combined.groupby(["GEOID", "year"], as_index=False).agg(
        heat_deaths=("heat_deaths", "sum"),
        population=("population", "first"),
        deaths_suppressed=("deaths_suppressed", "max"),
    )
    return combined


def _get_population_panel():
    """Get population from features or FTP panel."""
    if ACS_FEATURES.exists():
        feat = pd.read_parquet(ACS_FEATURES)
        if "population" in feat.columns:
            return feat[["GEOID", "year", "population"]].copy()
    if POP_PANEL.exists():
        return pd.read_parquet(POP_PANEL).rename(columns={"population": "population"})
    return None


def _build_rates_and_rolling(tgt, pop_panel):
    """
    Add heat_death_rate_per_100k, rolling 3yr vars, risk labels.
    Prefer population from features/FTP panel for consistency; fill from WONDER if needed.
    """
    # Full county-year grid
    geoids = tgt["GEOID"].unique()
    grid = pd.DataFrame(
        [(g, y) for g in geoids for y in range(YEAR_MIN, YEAR_MAX + 1)],
        columns=["GEOID", "year"],
    )
    tgt = grid.merge(tgt, on=["GEOID", "year"], how="left")

    # Population: prefer features/FTP; fill from WONDER
    tgt["_pop"] = pd.to_numeric(tgt["population"], errors="coerce") if "population" in tgt.columns else float("nan")
    if pop_panel is not None:
        pp = pop_panel.rename(columns={"population": "_pop_feat"})
        tgt = tgt.merge(pp, on=["GEOID", "year"], how="left")
        tgt["_pop"] = tgt["_pop_feat"].fillna(tgt["_pop"])
        tgt = tgt.drop(columns=["_pop_feat"], errors="ignore")
    tgt["_pop"] = pd.to_numeric(tgt["_pop"], errors="coerce")

    # Annual rate
    tgt["heat_death_rate_per_100k"] = (
        tgt["heat_deaths"] / tgt["_pop"].replace(0, float("nan")) * 100_000
    )
    tgt["heat_death_rate_per_100k"] = tgt["heat_death_rate_per_100k"].where(
        tgt["_pop"] > 0
    )

    # Rolling 3-year
    tgt = tgt.sort_values(["GEOID", "year"])
    tgt["rolling_3yr_deaths"] = tgt.groupby("GEOID")["heat_deaths"].transform(
        lambda s: s.rolling(3, min_periods=1).sum()
    )
    tgt["rolling_3yr_pop"] = tgt.groupby("GEOID")["_pop"].transform(
        lambda s: s.rolling(3, min_periods=1).sum()
    )
    tgt["rolling_3yr_rate_per_100k"] = (
        tgt["rolling_3yr_deaths"]
        / tgt["rolling_3yr_pop"].replace(0, float("nan"))
        * 100_000
    )
    tgt["rolling_3yr_rate_per_100k"] = tgt["rolling_3yr_rate_per_100k"].where(
        tgt["rolling_3yr_pop"] > 0
    )

    # Risk labels (NaN excluded from median)
    r = tgt["heat_death_rate_per_100k"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yr_med = tgt.groupby("year")["heat_death_rate_per_100k"].transform(lambda x: x.median(skipna=True))
        tgt["high_risk_within_year"] = (r > yr_med).astype("Int64").where(r.notna())
        tgt["high_risk_overall"] = (r > r.median(skipna=True)).astype("Int64").where(r.notna())
        r3 = tgt["rolling_3yr_rate_per_100k"]
        tgt["high_risk_3yr"] = (r3 > r3.median(skipna=True)).astype("Int64").where(r3.notna())

    tgt = tgt.drop(columns=["_pop"], errors="ignore")
    return tgt


def build_targets(use_wonder=True, use_nchs=False):
    """
    Build county_year_targets.parquet from CDC WONDER and/or NCHS.
    """
    wonder = _load_wonder_targets() if use_wonder else None
    nchs = _load_nchs_targets() if use_nchs else None

    tgt = _merge_sources(wonder, nchs)
    if tgt is None or tgt.empty:
        # Empty target table with expected schema
        pop_panel = _get_population_panel()
        if pop_panel is not None:
            grid = pop_panel[["GEOID", "year"]].drop_duplicates()
        else:
            if FIPS_REF.exists():
                ref = pd.read_csv(FIPS_REF, dtype=str)
                geoids = ref["GEOID"].unique()
            else:
                geoids = []
            grid = pd.DataFrame(
                [(g, y) for g in geoids for y in range(YEAR_MIN, YEAR_MAX + 1)],
                columns=["GEOID", "year"],
            )
        tgt = grid.copy()
        tgt["heat_deaths"] = float("nan")
        tgt["population"] = float("nan")
        tgt["deaths_suppressed"] = False

    pop_panel = _get_population_panel()
    tgt = _build_rates_and_rolling(tgt, pop_panel)

    out_cols = [
        "GEOID", "year",
        "heat_deaths", "heat_death_rate_per_100k",
        "rolling_3yr_deaths", "rolling_3yr_pop", "rolling_3yr_rate_per_100k",
        "high_risk_within_year", "high_risk_overall", "high_risk_3yr",
        "deaths_suppressed",
    ]
    out_cols = [c for c in out_cols if c in tgt.columns]
    tgt[out_cols].to_parquet(TARGETS_RAW, index=False)
    return tgt
