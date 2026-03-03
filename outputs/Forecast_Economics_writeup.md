# Heatwave Mortality: Forecast, Economic Risk, and Intervention Analysis
## Parts 2–4 — Modeling the Future Challenge

*Figures and tables: `python scripts/build_forecast_economics.py`*

---

## Part 2 — Forecasting National Heat Mortality Risk

### Assumptions
- **A1.** No major structural shocks alter the heat-mortality relationship.
- **A2.** Climate trend continuity; we extrapolate observed dynamics.
- **A3.** National aggregation captures aggregate risk; county heterogeneity averaged.
- **A4.** Residual variance homoscedastic and approximately normal for Monte Carlo.

### Methodology
- **Data:** County heat deaths aggregated to national annual series (or synthetic when CDC WONDER not loaded).
- **Model:** ARIMA; order selected by AIC/BIC. Train 2010–2019, validate 2020–2022.
- **Monte Carlo:** 10,000 paths using forecast mean and SE; 5%/95% envelopes.

### Key Outputs
- **Figure 11:** Time series + forecast with 90% MC envelope
- **Figure 12:** Residual diagnostics
- **Figure 13:** Distribution of 2035 deaths
- **Table:** `outputs/table_forecast_national.csv`, `outputs/mc_deaths_2035.csv`

---

## Part 3 — Economic Risk Quantification

### Assumptions
- **VSL (2024 $):** Low $9M, Central $13.6M (EPA), High $18M
- **Healthcare:** $18,500/hospitalization; 4 hospitalizations per death
- **Productivity:** 62% working-age; $55k earnings; 15-yr PV at 3%

### Methodology
Cost per death = VSL + healthcare + discounted lost productivity. Annual loss = deaths × cost per death.

### Key Outputs
- **Figure 14:** Projected economic loss over time (low/central/high)
- **Figure 15:** Distribution of 2035 loss from Monte Carlo
- **Table:** `outputs/table_economic_loss_by_year.csv`, `outputs/mc_loss_2035.csv`

---

## Part 4 — Intervention Simulation (Cost–Benefit)

### Four Interventions
| Intervention      | Effectiveness | Annual Cost | Modeling                          |
|-------------------|---------------|-------------|-----------------------------------|
| AC access +5%     | 5%            | $2,500M     | Flat % reduction                   |
| Cooling centers   | 12%           | $800M       | Reduction only in extreme years    |
| Tree canopy       | 8%            | $1,200M     | Urban heat island mitigation       |
| Early warning     | 15%           | $150M       | Conditional on heatwave            |

### Methodology
For each: reduced deaths = baseline × (1 − eff); benefit = deaths averted × cost per death; net benefit = benefit − cost. Sensitivity at 2%, 5%, 10%.

### Key Outputs
- **Figure 16:** Net benefit by intervention
- **Figure 17:** Baseline vs. AC access scenario
- **Figure 18:** Sensitivity to effectiveness
- **Tables:** `outputs/table_intervention_cost_benefit.csv`, `outputs/table_intervention_sensitivity.csv`

---

## Parameters (adjustable)

All parameters in `outputs/forecast_params.json` and at top of `scripts/build_forecast_economics.py`:
- `FORECAST_PARAMS`: train_end_year, forecast_end_year, monte_carlo_paths
- `VSL_PARAMS`, `HEALTHCARE_PARAMS`, `PRODUCTIVITY_PARAMS`
- `INTERVENTION_PARAMS`, `INTERVENTION_EFFECTIVENESS`
