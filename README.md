# County-Level Heatwave Mortality Risk

Modeling the Future (MTF) challenge project: actuarial-style model for heatwave mortality risk at the county level.

## Pipeline Overview

Builds a competition-ready county-year panel (2010–2022) with:
- **Vulnerability predictors** (features) – Census ACS 5-year
- **Heat mortality targets** – CDC WONDER (manual export) and/or NCHS FTP
- **Quality indicators** – imputation flags, suppression flags

### Quick Start

```bash
pip install -r requirements.txt
python run.py
```

**CDC WONDER (recommended):** Export heat-related deaths to `data/raw/cdc_wonder_heat_deaths.csv`. Pipeline uses it automatically if the file exists. No scraping.

**Alternative – NCHS FTP:**
```bash
python run.py --use-nchs
```

### Project Structure

```
MTF/
├── data/
│   ├── raw/          # ACS parquets, cdc_wonder_heat_deaths.csv, NCHS zips
│   ├── interim/      # acs_features_panel, county_year_targets, FIPS ref
│   └── processed/    # Final panel, data_dictionary.md, qa_report.md
├── src/
│   ├── load_cdc_wonder.py   # CDC WONDER CSV loader & GEOID mapping
│   ├── build_targets.py     # Targets + rolling 3yr + risk labels
│   ├── quality_features.py  # Imputation flags, pct_no_hi fix
│   └── make_dataset.py      # Merge & output
├── scripts/
│   └── check_modeling_readiness.py  # QA report
├── logs/
├── run.py
└── requirements.txt
```

### Outputs

- `data/processed/county_heatwave_panel.parquet` – analysis-ready dataset
- `data/processed/county_heatwave_panel.csv` – same in CSV
- `data/processed/data_dictionary.md` – variable definitions
- `data/processed/qa_report.md` – coverage & QA (run with `--check`)

### CLI Options

| Flag | Description |
|------|-------------|
| `--force` | Re-download raw data |
| `--skip-acs` | Skip ACS (use cached) |
| `--skip-fips` | Skip FIPS ref |
| `--use-wonder` | Use CDC WONDER (default if file exists) |
| `--no-wonder` | Skip CDC WONDER |
| `--use-nchs` | Add NCHS mortality FTP |
| `--use-pop-ftp` | Add Census population FTP |
| `--check` | Run modeling readiness check |

### Target Variables

- `heat_deaths`, `heat_death_rate_per_100k`
- `rolling_3yr_deaths`, `rolling_3yr_pop`, `rolling_3yr_rate_per_100k` (preferred for sparsity)
- `high_risk_within_year`, `high_risk_overall`, `high_risk_3yr`
- `deaths_suppressed` (CDC suppression flag)

### Forecast & Economics (Parts 2–4)

```bash
python scripts/build_eda_classification.py   # Part 1: EDA, classification
python scripts/build_forecast_economics.py   # Parts 2–4: Forecast, economic loss, interventions
```

**Part 2:** National ARIMA forecast to 2035, Monte Carlo simulation, residual diagnostics.  
**Part 3:** Economic loss (VSL, healthcare, productivity); low/central/high scenarios.  
**Part 4:** Four intervention cost-benefit (AC access, cooling centers, tree canopy, early warning).

Outputs: `figures/fig11–fig18`, `outputs/table_*.csv`, `outputs/forecast_params.json`, `reports/forecast_economics_report.html`

### Section 6: Indoor Heat-Risk Warning System (fig19–fig23)

Figures come from the Indoor Heat Risk report. **Run from Terminal** (not from Cursor) to access Downloads:

```bash
# From project root — run in Terminal.app for full filesystem access:
python scripts/copy_indoor_heat_figures.py ~/Downloads/Indoor\ Heat\ Risk*.html
```

**If that fails:** drag the `Indoor Heat Risk..._files` folder from Downloads into `MTF/indoor_heat_figures_src/`, then run `python scripts/copy_indoor_heat_figures.py`.
