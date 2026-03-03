"""Paths and constants for the county heatwave pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
LOGS = ROOT / "logs"

CDC_WONDER_RAW = RAW / "cdc_wonder_heat_deaths.csv"
FIPS_REF = INTERIM / "county_fips_reference.csv"
ACS_FEATURES = INTERIM / "acs_features_panel.parquet"
POP_PANEL = INTERIM / "population_county_year.parquet"
TARGETS_RAW = INTERIM / "county_year_targets.parquet"
NCHS_TARGETS = INTERIM / "county_year_targets_nchs.parquet"

PANEL_PARQUET = PROCESSED / "county_heatwave_panel.parquet"
PANEL_CSV = PROCESSED / "county_heatwave_panel.csv"
DATA_DICT = PROCESSED / "data_dictionary.md"
QA_REPORT = PROCESSED / "qa_report.md"
UNMATCHED_LOG = LOGS / "unmatched_counties.csv"

YEAR_MIN, YEAR_MAX = 2010, 2022
