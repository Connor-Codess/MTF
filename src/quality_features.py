"""
Apply data quality fixes to the features panel for competition readiness.
- acs_imputed_pre2014: 1 for years 2010-2013 (forward-filled), 0 otherwise
- pct_no_hi: set to NaN for years < 2015; add pct_no_hi_missing
- z-scores: recompute with skipna (exclude NaN from mean/std)
"""
import warnings
import pandas as pd
from pathlib import Path

from .config import ACS_FEATURES, INTERIM, YEAR_MIN

Z_COLS = ["pct_age_65_plus", "poverty_rate", "pct_no_hi", "pct_renters", "pct_housing_pre1980"]


def apply_quality_fixes(panel):
    """
    Modify panel in place / return with quality indicators.
    Expects panel with GEOID, year, and feature columns.
    """
    panel = panel.copy()

    # acs_imputed_pre2014: years before first ACS year (2014) are forward-filled
    panel["acs_imputed_pre2014"] = (panel["year"] < 2014).astype(int)

    # pct_no_hi: ACS B27001 table structure changed; pre-2015 values are unreliable
    if "pct_no_hi" in panel.columns:
        panel["pct_no_hi_missing"] = (panel["year"] < 2015).astype(int)
        panel.loc[panel["year"] < 2015, "pct_no_hi"] = float("nan")

    # Recompute z-scores with skipna (exclude NaN from mean/std)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for col in Z_COLS:
            if col not in panel.columns:
                continue
            v = pd.to_numeric(panel[col], errors="coerce")
            grp = panel.groupby("year")[col]
            m = grp.transform(lambda x: x.mean(skipna=True))
            s = grp.transform(lambda x: x.std(skipna=True))
            panel[f"{col}_z"] = (v - m) / s.replace(0, float("nan"))
            panel[f"{col}_z"] = panel[f"{col}_z"].where(v.notna())

    return panel


def load_and_fix_features():
    """Load acs_features_panel, apply fixes, return panel. Does not overwrite interim."""
    if not ACS_FEATURES.exists():
        raise FileNotFoundError(f"Expected {ACS_FEATURES}")
    panel = pd.read_parquet(ACS_FEATURES)
    return apply_quality_fixes(panel)
