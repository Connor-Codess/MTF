# County Heatwave Panel – Data Dictionary

One row per county per year (2010–2022). GEOID = 5-digit FIPS (string).

## Identifiers
| Variable | Definition | Source |
|----------|------------|--------|
| GEOID | 5-digit county FIPS code | Census |
| year | Calendar year | – |
| state_fips | 2-digit state FIPS | county_fips_reference |
| county_fips | 3-digit county FIPS | county_fips_reference |
| county_name | County name | county_fips_reference |
| state_abbrev | State abbreviation | county_fips_reference |

## Vulnerability Predictors (Features)
| Variable | Definition | Source | Notes |
|----------|------------|--------|-------|
| population | Population count | Census ACS / FTP | |
| pct_age_65_plus | % age 65+ | ACS B01001 | |
| poverty_rate | % below poverty | ACS B17001 | |
| median_household_income | Median HH income ($) | ACS B19013 | |
| pct_no_hi | % without health insurance | ACS B27001 | NaN for years < 2015 |
| pct_renters | % renter-occupied | ACS B25003 | |
| pct_housing_pre1980 | % housing built pre-1980 | ACS B25034 | |
| log_population | log(population + 1) | Derived | |
| pct_*_z | Year-standardized z-score | Derived | NaN excluded from mean/std |

## Imputation Indicators
| Variable | Definition |
|----------|------------|
| acs_imputed_pre2014 | 1 if year 2010–2013 (forward-filled from 2014), 0 otherwise |
| pct_no_hi_missing | 1 if year < 2015 (pct_no_hi set to NaN), 0 otherwise |

## Mortality Targets
| Variable | Definition | Source |
|----------|------------|--------|
| heat_deaths | Heat-related deaths (ICD-10 X30, T67) | CDC WONDER / NCHS |
| heat_death_rate_per_100k | heat_deaths / population * 100000 | Derived |
| rolling_3yr_deaths | Sum of heat_deaths over years t-2..t | Derived |
| rolling_3yr_pop | Sum of population over t-2..t | Derived |
| rolling_3yr_rate_per_100k | rolling_3yr_deaths / rolling_3yr_pop * 100000 | Derived | Preferred for sparsity |
| high_risk_within_year | 1 if rate > median within year | Derived |
| high_risk_overall | 1 if rate > overall median | Derived |
| high_risk_3yr | 1 if rolling_3yr_rate > median (preferred) | Derived |
| deaths_suppressed | 1 if CDC suppressed/unreliable | CDC WONDER |