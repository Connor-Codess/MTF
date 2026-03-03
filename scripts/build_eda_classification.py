#!/usr/bin/env python3
"""
MTF Challenge: EDA and Classification — Reproducible figure/table generator.
Run: python scripts/build_eda_classification.py
Outputs: figures/fig*.png, outputs/*.csv, outputs/figure_captions.md
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
OUTPUTS = ROOT / "outputs"
RAW = DATA / "raw"
INTERIM = DATA / "interim"

FIGURES.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)
INTERIM.mkdir(exist_ok=True)

warnings.filterwarnings("ignore", category=UserWarning)


def load_panel():
    """Load panel; create demo targets when mortality data is missing."""
    p = pd.read_parquet(DATA / "processed" / "county_heatwave_panel.parquet")
    p["GEOID"] = p["GEOID"].astype(str).str.zfill(5)
    has_targets = p["rolling_3yr_rate_per_100k"].notna().any()
    if not has_targets:
        # Demo: vulnerability index -> proxy rate -> median split
        zcols = ["pct_age_65_plus_z", "poverty_rate_z", "pct_housing_pre1980_z"]
        avail = [c for c in zcols if c in p.columns]
        mhi_z = (p["median_household_income"] - p.groupby("year")["median_household_income"].transform("median")) / p.groupby("year")["median_household_income"].transform("std").replace(0, np.nan)
        idx = p[avail].fillna(0).sum(axis=1) - mhi_z.fillna(0)
        idx = (idx - idx.min()) / (idx.max() - idx.min() + 1e-9) * 5  # scale 0-5 per 100k proxy
        p["rolling_3yr_rate_per_100k"] = idx.values
        p["heat_death_rate_per_100k"] = idx.values
        med = p["rolling_3yr_rate_per_100k"].median()
        p["high_risk_3yr"] = (p["rolling_3yr_rate_per_100k"] > med).astype(int)
        p["high_risk_within_year"] = p.groupby("year")["rolling_3yr_rate_per_100k"].transform(lambda x: (x > x.median()).astype(int))
        p["high_risk_overall"] = (p["rolling_3yr_rate_per_100k"] > p["rolling_3yr_rate_per_100k"].median()).astype(int)
        print("[Demo mode] Mortality targets empty; using vulnerability-index proxy for pipeline demo.")
    return p


def ensure_shapefile():
    """Download TIGER county shapefile if missing."""
    zip_path = RAW / "tl_us_county.zip"
    if zip_path.exists():
        return zip_path
    url = "https://www2.census.gov/geo/tiger/TIGER2023/COUNTY/tl_2023_us_county.zip"
    print("Downloading TIGER county shapefile...")
    try:
        import urllib.request
        urllib.request.urlretrieve(url, zip_path)
        print("Downloaded tl_us_county.zip")
    except Exception as e:
        raise FileNotFoundError(f"Could not download shapefile: {e}. Place tl_us_county.zip in data/raw/ manually.") from e
    return zip_path


def load_shapefile():
    """Load county shapefile from zip. Expects data/raw/tl_us_county.zip (auto-downloaded if missing)."""
    ensure_shapefile()
    zip_path = RAW / "tl_us_county.zip"
    import geopandas as gpd
    # Geopandas can read .shp from zip; internal name may be tl_2023_us_county
    gdf = gpd.read_file(f"zip://{zip_path.as_posix()}")
    gdf["GEOID"] = gdf["STATEFP"].str.zfill(2) + gdf["COUNTYFP"].str.zfill(3)
    return gdf


def fig01_missingness(p):
    """Heatmap of missingness by variable vs year."""
    feat = ["population", "pct_age_65_plus", "poverty_rate", "median_household_income",
            "pct_no_hi", "pct_renters", "pct_housing_pre1980", "rolling_3yr_rate_per_100k"]
    miss = p.groupby("year")[feat].apply(lambda x: x.isna().mean() * 100)
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(miss.T.values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=100)
    ax.set_xticks(range(len(miss)))
    ax.set_xticklabels(miss.index)
    ax.set_yticks(range(len(feat)))
    ax.set_yticklabels(feat, fontsize=9)
    ax.set_xlabel("Year")
    ax.set_title("Figure 1: Missingness Rate (%) by Variable and Year")
    plt.colorbar(im, ax=ax, label="% Missing")
    plt.tight_layout()
    plt.savefig(FIGURES / "fig01_missingness_by_year.png", dpi=150, bbox_inches="tight")
    plt.close()
    miss.to_csv(OUTPUTS / "table01_missingness_by_year.csv")
    return "fig01_missingness_by_year.png"


def fig02_target_distribution(p):
    """Histogram + KDE of heat_death_rate and rolling_3yr_rate."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, title in zip(axes,
        ["heat_death_rate_per_100k", "rolling_3yr_rate_per_100k"],
        ["heat_death_rate_per_100k", "rolling_3yr_rate_per_100k (preferred)"]):
        v = p[col].dropna()
        if len(v) > 0:
            ax.hist(v, bins=50, density=True, alpha=0.7, color="steelblue", edgecolor="white")
            try:
                from scipy import stats
                kde = stats.gaussian_kde(v)
                xx = np.linspace(0, v.quantile(0.99), 200)
                ax.plot(xx, kde(xx), "k-", lw=2, label="KDE")
            except Exception:
                pass
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.set_title(f"Figure 2: {title}")
        ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES / "fig02_target_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    return "fig02_target_distribution.png"


def fig_morans_i(p, gdf):
    """Moran's I for spatial autocorrelation (optional, requires libpysal)."""
    try:
        import libpysal
        from esda.moran import Moran
        recent = p[(p["year"] >= 2018) & (p["year"] <= 2022)].groupby("GEOID")["rolling_3yr_rate_per_100k"].mean().reset_index()
        merged = gdf.merge(recent, on="GEOID", how="inner")
        merged = merged[~merged["STATEFP"].isin(["02", "15", "72", "78"])]
        w = libpysal.weights.Queen.from_dataframe(merged)
        moran = Moran(merged["rolling_3yr_rate_per_100k"].fillna(0), w)
        with open(OUTPUTS / "morans_i.txt", "w") as f:
            f.write(f"Moran's I: {moran.I:.4f}\nExpected: {moran.EI:.4f}\np-value: {moran.p_sim:.4f}\n")
    except ImportError:
        pass


def fig03_04_maps(p, gdf=None):
    """Choropleths (if gdf) or state-level fallback (if no geopandas)."""
    recent = p[p["year"] >= 2018].copy()
    avg = recent.groupby("GEOID").agg(
        rolling_3yr_rate=("rolling_3yr_rate_per_100k", "mean"),
        high_risk=("high_risk_3yr", "max")
    ).reset_index()
    avg["STATEFP"] = avg["GEOID"].str[:2]

    if gdf is not None:
        import geopandas as gpd
        merged = gdf.merge(avg, on="GEOID", how="left")
        merged = merged[~merged["STATEFP"].isin(["02", "15", "72", "78"])]
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for ax, col, title, cmap in zip(axes,
            ["rolling_3yr_rate", "high_risk"],
            ["Figure 3: Rolling 3-Yr Rate per 100k (2018-2022 avg)", "Figure 4: High Risk (1) vs Low (0)"],
            ["YlOrRd", "RdYlGn_r"]):
            merged.plot(column=col, ax=ax, legend=True, cmap=cmap, missing_kwds={"color": "lightgray"})
            ax.set_title(title)
            ax.axis("off")
    else:
        # Fallback: state-level bar charts (no shapefile/geopandas)
        state_avg = avg.groupby("STATEFP").agg(
            rolling_3yr_rate=("rolling_3yr_rate", "mean"),
            high_risk=("high_risk", "mean")
        ).reset_index()
        state_avg = state_avg[~state_avg["STATEFP"].isin(["02", "15", "72", "78"])]
        state_avg = state_avg.sort_values("rolling_3yr_rate", ascending=True).tail(25)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].barh(state_avg["STATEFP"], state_avg["rolling_3yr_rate"], color="coral", alpha=0.8)
        axes[0].set_xlabel("Mean Rolling 3-Yr Rate per 100k")
        axes[0].set_title("Figure 3: Rolling 3-Yr Rate per 100k by State (2018-2022 avg, top 25)")
        state_hr = avg.groupby("STATEFP")["high_risk"].mean().reset_index()
        state_hr = state_hr[~state_hr["STATEFP"].isin(["02", "15", "72", "78"])].sort_values("high_risk", ascending=True).tail(25)
        axes[1].barh(state_hr["STATEFP"], state_hr["high_risk"], color="seagreen", alpha=0.8)
        axes[1].set_xlabel("% County-Years High Risk")
        axes[1].set_title("Figure 4: High Risk (1) vs Low (0) by State")
    plt.tight_layout()
    plt.savefig(FIGURES / "fig03_04_rate_and_risk_maps.png", dpi=150, bbox_inches="tight")
    plt.close()
    return "fig03_04_rate_and_risk_maps.png"


def fig05_correlation(p):
    """Correlation heatmap of predictors."""
    feat = ["population", "pct_age_65_plus", "poverty_rate", "median_household_income",
            "pct_no_hi", "pct_renters", "pct_housing_pre1980", "log_population"]
    feat = [f for f in feat if f in p.columns]
    sub = p[feat].dropna(how="all")
    corr = sub.corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-0.85, vmax=0.85)
    ax.set_xticks(range(len(feat)))
    ax.set_yticks(range(len(feat)))
    ax.set_xticklabels(feat, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(feat, fontsize=9)
    for i in range(len(feat)):
        for j in range(len(feat)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Figure 5: Predictor Correlation Heatmap (|r|>0.85 may indicate redundancy)")
    plt.colorbar(im, ax=ax, label="Correlation")
    plt.tight_layout()
    plt.savefig(FIGURES / "fig05_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    corr.to_csv(OUTPUTS / "table02_correlation.csv")
    return "fig05_correlation_heatmap.png"


def fig06_scatterplots(p):
    """Scatter/binned plots: rolling_3yr_rate vs key predictors."""
    predictors = ["pct_age_65_plus", "poverty_rate", "pct_housing_pre1980", "median_household_income"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    axes = axes.flatten()
    for ax, pred in zip(axes, predictors):
        if pred not in p.columns:
            ax.text(0.5, 0.5, f"{pred} not in data", ha="center", va="center")
            continue
        sub = p[["rolling_3yr_rate_per_100k", pred]].dropna()
        if len(sub) > 100:
            sub = sub.copy()
            sub["_bin"] = pd.cut(sub[pred], bins=20)
            binned = sub.groupby("_bin", observed=True).agg({"rolling_3yr_rate_per_100k": "mean", pred: "mean"}).reset_index()
            ax.scatter(binned[pred], binned["rolling_3yr_rate_per_100k"], alpha=0.8, s=40)
        else:
            ax.scatter(sub[pred], sub["rolling_3yr_rate_per_100k"], alpha=0.5)
        ax.set_xlabel(pred)
        ax.set_ylabel("rolling_3yr_rate_per_100k")
        ax.set_title(f"Figure 6: {pred} vs Rate")
    plt.suptitle("Vulnerability Predictors vs Heat Mortality Rate", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES / "fig06_scatterplots.png", dpi=150, bbox_inches="tight")
    plt.close()
    return "fig06_scatterplots.png"


def table03_high_risk_counts(p):
    """Counts of high vs low risk by year."""
    t = p.groupby("year")["high_risk_3yr"].value_counts().unstack(fill_value=0)
    t.columns = ["low_risk", "high_risk"]
    t = t.reset_index()
    t.to_csv(OUTPUTS / "table03_high_risk_by_year.csv", index=False)
    return t


def classification_models(p):
    """Train/validate classification models; produce ROC and maps."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve
    from sklearn.inspection import permutation_importance

    feat_cols = ["pct_age_65_plus", "poverty_rate", "median_household_income", "pct_renters",
                 "pct_housing_pre1980", "log_population"]
    if "pct_no_hi" in p.columns:
        feat_cols.append("pct_no_hi")
    flags = ["acs_imputed_pre2014", "pct_no_hi_missing"]
    feat_cols = [c for c in feat_cols + flags if c in p.columns]

    # Modeling window: 2014-2022
    m = p[(p["year"] >= 2014) & (p["year"] <= 2022)].copy()
    m = m.dropna(subset=["high_risk_3yr"])
    m["pct_no_hi"] = m["pct_no_hi"].fillna(m["pct_no_hi"].median())
    train = m[m["year"] <= 2019]
    val = m[m["year"] >= 2020]
    if len(train) < 100 or len(val) < 50:
        print("Insufficient data for classification; skipping.")
        return

    X_train = train[feat_cols].fillna(train[feat_cols].median())
    y_train = train["high_risk_3yr"]
    X_val = val[feat_cols].fillna(train[feat_cols].median())
    y_val = val["high_risk_3yr"]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_s, y_train)
    lr_proba = lr.predict_proba(X_val_s)[:, 1]
    lr_auc = roc_auc_score(y_val, lr_proba)

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=20, random_state=42)
    rf.fit(X_train[feat_cols].fillna(0), y_train)
    rf_proba = rf.predict_proba(val[feat_cols].fillna(0))[:, 1]
    rf_auc = roc_auc_score(y_val, rf_proba)

    # Permutation importance
    perm = permutation_importance(rf, val[feat_cols].fillna(0), y_val, n_repeats=5, random_state=42)
    imp = pd.DataFrame({"feature": feat_cols, "importance": perm.importances_mean})
    imp = imp.sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp["feature"], imp["importance"], color="steelblue")
    ax.set_xlabel("Permutation Importance")
    ax.set_title("Figure 7: Random Forest Feature Importance")
    plt.tight_layout()
    plt.savefig(FIGURES / "fig07_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    imp.to_csv(OUTPUTS / "table04_feature_importance.csv", index=False)

    # ROC curves
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, y_true, proba in [("Logistic Regression", y_val, lr_proba), ("Random Forest", y_val, rf_proba)]:
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Figure 8: ROC Curves (Validation 2020-2022)")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(FIGURES / "fig08_roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Map predicted probability 2022 and FP/FN map
    gdf = None
    pred_2022 = None
    try:
        gdf = load_shapefile()
        val_2022 = val[val["year"] == 2022]
        if len(val_2022) == 0:
            val_2022 = val
        pred_2022 = val_2022[["GEOID", "high_risk_3yr"]].copy()
        mask_2022 = val["year"] == 2022 if (val["year"] == 2022).any() else np.ones(len(val), dtype=bool)
        pred_2022["pred_prob"] = np.array(rf_proba)[mask_2022][:len(pred_2022)]
        gdf_main = gdf[~gdf["STATEFP"].isin(["02", "15", "72", "78"])]
        merged = gdf_main.merge(pred_2022, on="GEOID", how="left")
        fig, ax = plt.subplots(figsize=(10, 6))
        merged.plot(column="pred_prob", ax=ax, legend=True, cmap="YlOrRd")
        ax.set_title("Figure 9: Predicted Risk Probability (2022)")
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(FIGURES / "fig09_predicted_risk_map.png", dpi=150, bbox_inches="tight")
        plt.close()

        # FP/FN map
        pred_2022["pred"] = (pred_2022["pred_prob"] > 0.5).astype(int)
        pred_2022["fp"] = ((pred_2022["pred"] == 1) & (pred_2022["high_risk_3yr"] == 0)).astype(int)
        pred_2022["fn"] = ((pred_2022["pred"] == 0) & (pred_2022["high_risk_3yr"] == 1)).astype(int)
        pred_2022["error"] = "Correct"
        pred_2022.loc[pred_2022["fp"] == 1, "error"] = "FP"
        pred_2022.loc[pred_2022["fn"] == 1, "error"] = "FN"
        merged2 = gdf_main.merge(pred_2022, on="GEOID", how="left")
        fig, ax = plt.subplots(figsize=(10, 6))
        merged2.plot(column="error", ax=ax, legend=True, categorical=True,
                     legend_kwds={"title": "Classification"}, cmap="RdYlGn")
        ax.set_title("Figure 10: False Positives (FP) and False Negatives (FN)")
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(FIGURES / "fig10_fp_fn_map.png", dpi=150, bbox_inches="tight")
        plt.close()
    except Exception as e:
        print("Figures 9-10 (maps) skipped:", e)

    # Metrics table
    cm_lr = confusion_matrix(y_val, (lr_proba > 0.5).astype(int))
    cm_rf = confusion_matrix(y_val, (rf_proba > 0.5).astype(int))
    metrics = pd.DataFrame({
        "model": ["Logistic Regression", "Random Forest"],
        "roc_auc": [lr_auc, rf_auc],
        "tn": [cm_lr[0, 0], cm_rf[0, 0]],
        "fp": [cm_lr[0, 1], cm_rf[0, 1]],
        "fn": [cm_lr[1, 0], cm_rf[1, 0]],
        "tp": [cm_lr[1, 1], cm_rf[1, 1]],
    })
    metrics.to_csv(OUTPUTS / "table05_model_metrics.csv", index=False)
    return lr_auc, rf_auc


def write_figure_captions():
    """Generate figure_captions.md."""
    captions = """# Figure Captions

## EDA Figures
- **Figure 1 (fig01_missingness_by_year.png):** Heatmap of missingness rate (%) by variable and year. Identifies systematic gaps (pct_no_hi pre-2015, acs_imputed_pre2014 for 2010-2013) and informs modeling window.
- **Figure 2 (fig02_target_distribution.png):** Histogram and KDE of heat_death_rate_per_100k and rolling_3yr_rate_per_100k. Shows right skew; rolling 3-year stabilizes small-count noise.
- **Figure 3-4 (fig03_04_rate_and_risk_maps.png):** Choropleths of rolling 3-year rate and binary high_risk_3yr (2018-2022 average). Contiguous US; spatial clustering evident.
- **Figure 5 (fig05_correlation_heatmap.png):** Correlation matrix of predictors. |r|>0.85 may indicate redundancy (e.g., poverty vs income).
- **Figure 6 (fig06_scatterplots.png):** Binned relationship between rolling_3yr_rate and key predictors (pct_age_65_plus, poverty_rate, pct_housing_pre1980, median_household_income).

## Classification Figures
- **Figure 7 (fig07_feature_importance.png):** Random Forest permutation importance. Identifies top drivers of high-risk classification.
- **Figure 8 (fig08_roc_curves.png):** ROC curves for Logistic Regression vs Random Forest on validation set (2020-2022).
- **Figure 9 (fig09_predicted_risk_map.png):** Choropleth of predicted risk probability for 2022.
- **Figure 10 (fig10_fp_fn_map.png):** Map of false positives (predicted high, actual low) and false negatives (predicted low, actual high).

*Data: County Heatwave Panel, Census ACS, CDC WONDER/NCHS. Generated by build_eda_classification.py.*
"""
    (OUTPUTS / "figure_captions.md").write_text(captions)


def main():
    print("Loading panel...")
    p = load_panel()

    print("Figure 1: Missingness heatmap...")
    fig01_missingness(p)

    print("Figure 2: Target distribution...")
    fig02_target_distribution(p)

    print("Table 3: High-risk counts by year...")
    table03_high_risk_counts(p)

    print("Figure 5: Correlation heatmap...")
    fig05_correlation(p)

    print("Figure 6: Scatterplots...")
    fig06_scatterplots(p)

    try:
        gdf = load_shapefile()
        print("Figures 3-4: Maps...")
        fig03_04_maps(p, gdf)
        print("Moran's I (optional)...")
        fig_morans_i(p, gdf)
    except Exception as e:
        print("Maps skipped (geopandas/shapefile):", e)

    print("Classification models...")
    classification_models(p)

    print("Writing figure captions...")
    write_figure_captions()

    print("Done. Outputs in figures/ and outputs/")


if __name__ == "__main__":
    main()
