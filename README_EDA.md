# EDA and Classification — How to Run

## Quick Start

```bash
# Install extra dependencies (if not already)
pip install matplotlib geopandas scikit-learn scipy

# Run the full pipeline (generates all figures and tables)
python scripts/build_eda_classification.py
```

## Outputs

| Location | Contents |
|----------|----------|
| `figures/fig01_missingness_by_year.png` | Missingness heatmap |
| `figures/fig02_target_distribution.png` | Target histograms |
| `figures/fig03_04_rate_and_risk_maps.png` | Choropleths (requires geopandas) |
| `figures/fig05_correlation_heatmap.png` | Predictor correlations |
| `figures/fig06_scatterplots.png` | Rate vs. vulnerability predictors |
| `figures/fig07_feature_importance.png` | Random Forest importance |
| `figures/fig08_roc_curves.png` | ROC comparison |
| `figures/fig09_predicted_risk_map.png` | Predicted probability map |
| `figures/fig10_fp_fn_map.png` | False positive/negative map |
| `outputs/table*.csv` | All tables |
| `outputs/figure_captions.md` | Figure captions |
| `outputs/EDA_and_Classification_writeup.md` | Paper sections 2.4 and 3.1 |

## Requirements

- `data/processed/county_heatwave_panel.parquet` (from `python run.py`)
- `data/raw/tl_us_county.zip` (for maps; TIGER county shapefile)
- Python packages: pandas, numpy, matplotlib, scikit-learn, scipy; geopandas for maps

## Demo Mode

When CDC WONDER mortality data is not yet available, the script creates a vulnerability-index proxy target so the full pipeline runs. Add `data/raw/cdc_wonder_heat_deaths.csv` and re-run the main pipeline (`python run.py`), then re-run this script for real mortality analysis.

## Jupyter Notebook

```bash
jupyter notebook notebooks/eda_classification.ipynb
```

The notebook executes the script via `%run ../scripts/build_eda_classification.py`.
