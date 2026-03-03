# Modeling Readiness QA Report

## Summary

- **Rows:** 42,029 (3,233 counties × 13 years)

- **Year range:** 2010–2022


## Mortality Target Coverage

**To get heat mortality data:** Export from CDC WONDER (heat-related causes X30, T67) and save as `data/raw/cdc_wonder_heat_deaths.csv`. The pipeline will pick it up automatically. NCHS FTP parsing has layout/compression limits.

- **County-years with rate:** 0 (0.0%)

- **Suppression flag (deaths_suppressed=1):** 0

- **Counties with any deaths:** 0


## Unmatched Counties

None logged (no CDC WONDER import or all matched).


## Feature Completeness

- **population:** 42,029 (100.0%)

- **pct_age_65_plus:** 42,029 (100.0%)

- **poverty_rate:** 42,029 (100.0%)

- **median_household_income:** 42,026 (100.0%)

- **pct_no_hi:** 25,864 (61.5%)

- **pct_renters:** 42,029 (100.0%)

- **pct_housing_pre1980:** 42,029 (100.0%)


## Imputation Flags

- **acs_imputed_pre2014=1:** 12,932 rows (years 2010–2013)

- **pct_no_hi_missing=1:** 16,165 rows (years < 2015)
