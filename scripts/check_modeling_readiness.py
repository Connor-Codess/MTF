#!/usr/bin/env python3
"""
Modeling readiness check: coverage, suppression, unmatched counties, rate distributions.
Writes QA report to data/processed/qa_report.md.
"""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
LOGS = ROOT / "logs"
UNMATCHED = LOGS / "unmatched_counties.csv"
PANEL_CSV = PROCESSED / "county_heatwave_panel.csv"
QA_REPORT = PROCESSED / "qa_report.md"


def main():
    lines = ["# Modeling Readiness QA Report\n"]

    if not PANEL_CSV.exists():
        lines.append("Panel not found. Run `python run.py` first.\n")
        QA_REPORT.write_text("\n".join(lines), encoding="utf-8")
        print("\n".join(lines))
        return

    panel = pd.read_csv(PANEL_CSV, dtype={"GEOID": str})
    n = len(panel)
    n_counties = panel["GEOID"].nunique()
    years = panel["year"].nunique()

    lines.append(f"## Summary\n")
    lines.append(f"- **Rows:** {n:,} ({n_counties:,} counties × {years} years)\n")
    lines.append(f"- **Year range:** {panel['year'].min()}–{panel['year'].max()}\n")

    # Mortality target coverage
    has_rate = "heat_death_rate_per_100k" in panel.columns
    has_deaths = "heat_deaths" in panel.columns

    if has_rate and has_deaths:
        rate = pd.to_numeric(panel["heat_death_rate_per_100k"], errors="coerce")
        deaths = pd.to_numeric(panel["heat_deaths"], errors="coerce")
        non_null = rate.notna().sum()
        pct_cov = non_null / n * 100
        supp = (panel["deaths_suppressed"] == 1).sum() if "deaths_suppressed" in panel.columns else 0

        lines.append(f"\n## Mortality Target Coverage\n")
        lines.append(f"- **County-years with rate:** {non_null:,} ({pct_cov:.1f}%)\n")
        lines.append(f"- **Suppression flag (deaths_suppressed=1):** {supp:,}\n")
        lines.append(f"- **Counties with any deaths:** {(deaths > 0).sum():,}\n")

        if non_null > 0:
            lines.append(f"\n### Rate Distribution (heat_death_rate_per_100k)\n")
            lines.append(f"- Min: {rate.min():.4f}\n")
            lines.append(f"- 25%: {rate.quantile(0.25):.4f}\n")
            lines.append(f"- Median: {rate.median():.4f}\n")
            lines.append(f"- 75%: {rate.quantile(0.75):.4f}\n")
            lines.append(f"- Max: {rate.max():.4f}\n")

        if "rolling_3yr_rate_per_100k" in panel.columns:
            r3 = pd.to_numeric(panel["rolling_3yr_rate_per_100k"], errors="coerce")
            r3_n = r3.notna().sum()
            if r3_n > 0:
                lines.append(f"\n### Rolling 3-Year Rate\n")
                lines.append(f"- County-years with rolling_3yr_rate: {r3_n:,}\n")
                lines.append(f"- Median: {r3.median():.4f}\n")
    else:
        lines.append(f"\n## Mortality Target Coverage\n")
        lines.append("No mortality targets present. Add CDC WONDER export to `data/raw/cdc_wonder_heat_deaths.csv` or run with `--use-nchs`.\n")

    # Unmatched counties
    if UNMATCHED.exists():
        un = pd.read_csv(UNMATCHED)
        lines.append(f"\n## Unmatched Counties (CDC WONDER)\n")
        lines.append(f"- **Count:** {len(un):,} rows logged to `logs/unmatched_counties.csv`\n")
        if len(un) > 0:
            top = un.head(10)
            lines.append("Sample (first 10):\n")
            lines.append("```\n" + str(top.to_string()) + "\n```\n")
            lines.append("\n")
    else:
        lines.append(f"\n## Unmatched Counties\n")
        lines.append("None logged (no CDC WONDER import or all matched).\n")

    # Feature completeness
    feat_cols = ["population", "pct_age_65_plus", "poverty_rate", "median_household_income", "pct_no_hi", "pct_renters", "pct_housing_pre1980"]
    lines.append(f"\n## Feature Completeness\n")
    for c in feat_cols:
        if c in panel.columns:
            nn = panel[c].notna().sum()
            lines.append(f"- **{c}:** {nn:,} ({nn/n*100:.1f}%)\n")
        else:
            lines.append(f"- **{c}:** missing\n")

    # Imputation flags
    if "acs_imputed_pre2014" in panel.columns:
        imputed = (panel["acs_imputed_pre2014"] == 1).sum()
        lines.append(f"\n## Imputation Flags\n")
        lines.append(f"- **acs_imputed_pre2014=1:** {imputed:,} rows (years 2010–2013)\n")
    if "pct_no_hi_missing" in panel.columns:
        hi_miss = (panel["pct_no_hi_missing"] == 1).sum()
        lines.append(f"- **pct_no_hi_missing=1:** {hi_miss:,} rows (years < 2015)\n")

    QA_REPORT.parent.mkdir(parents=True, exist_ok=True)
    QA_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nQA report saved to {QA_REPORT}")


if __name__ == "__main__":
    main()
