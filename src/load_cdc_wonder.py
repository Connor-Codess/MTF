"""
Load and standardize CDC WONDER heat mortality export.
Manual export goes to data/raw/cdc_wonder_heat_deaths.csv (tab or comma ok).
Handles suppression, GEOID mapping via FIPS or county+state name matching.
"""
import re
import pandas as pd
from pathlib import Path

from .config import CDC_WONDER_RAW, FIPS_REF, LOGS, UNMATCHED_LOG


# CDC uses these for small counts
SUPPRESSION_VALUES = {
    "suppressed", "unreliable", ".", "nan", "n/a", "", "***", "--"
}


def _parse_numeric(val):
    """Coerce to float; return None for suppression/missing."""
    if pd.isna(val) or val is None:
        return None
    s = str(val).strip().lower()
    if s in SUPPRESSION_VALUES:
        return None
    try:
        return float(str(val).replace(",", ""))
    except (ValueError, TypeError):
        return None


def _normalize_county_name(name):
    """Standardize county name for matching: strip suffixes, collapse St."""
    if pd.isna(name) or name is None:
        return ""
    s = str(name).strip()
    # Remove common suffixes (order matters for "Census Area" etc)
    for suffix in [
        " Census Area", " Borough", " Municipality", " Municipality and Borough",
        " Parish", " County", " city", " City"
    ]:
        if s.endswith(suffix):
            s = s[: -len(suffix)].strip()
    # St. Louis -> Saint Louis, St -> Saint for matching
    s = re.sub(r"\bSt\.?\s+", "Saint ", s, flags=re.I)
    s = re.sub(r"\bSt\b", "Saint", s, flags=re.I)
    return s.lower()


def _infer_delimiter(path):
    """CDC exports are often tab; CSV is common too."""
    with open(path, "rb") as f:
        first = f.read(4096).decode("utf-8", errors="ignore")
    if "\t" in first.split("\n")[0]:
        return "\t"
    return ","


def _normalize_columns(df):
    """Map variable CDC column names to standard names."""
    col_map = {}
    # death count
    for c in df.columns:
        c_lower = str(c).strip().lower()
        if c_lower in ("deaths", "death", "count"):
            col_map[c] = "deaths"
            break
        if "death" in c_lower and "rate" not in c_lower:
            col_map[c] = "deaths"
            break
    # year
    for c in df.columns:
        c_lower = str(c).strip().lower()
        if c_lower in ("year", "year of death"):
            col_map[c] = "year"
            break
    # state
    for c in df.columns:
        c_lower = str(c).strip().lower()
        if "state" in c_lower and "code" in c_lower:
            col_map[c] = "state_code"
            break
        if c_lower in ("state", "state code"):
            col_map[c] = "state_code"
            break
    # county
    for c in df.columns:
        c_lower = str(c).strip().lower()
        if "county" in c_lower and "code" in c_lower:
            col_map[c] = "county_code"
            break
        if c_lower in ("county", "county code", "county code", "fips"):
            col_map[c] = "county_code"
            break
    # population (optional)
    for c in df.columns:
        c_lower = str(c).strip().lower()
        if c_lower in ("population", "pop"):
            col_map[c] = "population"
            break
    df = df.rename(columns=col_map)
    return df


def _build_geoid_lookup(ref):
    """Build (state_abbrev, normalized_county) -> GEOID lookup."""
    ref = ref.copy()
    ref["_key"] = (
        ref["state_abbrev"].astype(str).str.strip().str.upper()
        + "|"
        + ref["county_name"].apply(_normalize_county_name)
    )
    return ref.set_index("_key")["GEOID"].to_dict()


def load_cdc_wonder(path=None, fips_ref_path=None, log_unmatched=True):
    """
    Load CDC WONDER export, normalize columns, handle suppression, map to GEOID.
    Returns DataFrame with GEOID, year, heat_deaths, population (if present),
    deaths_suppressed flag. Unmatched rows logged to logs/unmatched_counties.csv.
    """
    path = path or CDC_WONDER_RAW
    fips_ref_path = fips_ref_path or FIPS_REF

    if not path.exists():
        return pd.DataFrame(columns=["GEOID", "year", "heat_deaths", "population", "deaths_suppressed"])

    delim = _infer_delimiter(path)
    df = pd.read_csv(path, sep=delim, encoding="latin-1", dtype=str, low_memory=False)

    # Skip footnote/query rows (CDC appends metadata)
    data_end = df.iloc[:, 0].astype(str).str.contains("Query Parameters|Footnote", case=False, na=False)
    if data_end.any():
        idx = data_end.idxmax() if data_end.idxmax() > 0 else len(df)
        df = df.iloc[:idx]

    df = _normalize_columns(df)

    required = ["deaths", "year"]
    if "deaths" not in df.columns:
        for c in df.columns:
            if "death" in str(c).lower():
                df = df.rename(columns={c: "deaths"})
                break
    if "year" not in df.columns:
        for c in df.columns:
            if "year" in str(c).lower():
                df = df.rename(columns={c: "year"})
                break

    if "deaths" not in df.columns or "year" not in df.columns:
        raise ValueError(
            f"CDC WONDER file missing required columns. Found: {list(df.columns)}. "
            "Expected something like Deaths, Year, State Code, County Code."
        )

    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df[df["year"].notna()]
    df["year"] = df["year"].astype(int)

    # Parse deaths and suppression
    raw_deaths = df["deaths"].astype(str).str.strip()
    df["deaths_suppressed"] = raw_deaths.str.lower().isin(SUPPRESSION_VALUES) | raw_deaths.isin(["", "***", "--"])
    df["heat_deaths"] = df["deaths"].apply(_parse_numeric)

    # Population if present
    if "population" in df.columns:
        df["population"] = df["population"].apply(_parse_numeric)
    else:
        df["population"] = None

    # GEOID: try FIPS columns first
    has_state_code = "state_code" in df.columns
    has_county_code = "county_code" in df.columns

    if has_state_code and has_county_code:
        s = df["state_code"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(2)
        c = df["county_code"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(3)
        df["GEOID"] = s + c
        df = df[df["GEOID"].str.len() == 5]
    else:
        # Must join on county + state names
        if not fips_ref_path.exists():
            raise FileNotFoundError(
                f"Need {fips_ref_path} to map county names to GEOID. "
                "CDC export has no State/County Code columns."
            )
        ref = pd.read_csv(fips_ref_path, dtype=str)
        lookup = _build_geoid_lookup(ref)

        # Try to find county and state name columns
        county_col = None
        state_col = None
        for c in df.columns:
            cl = str(c).lower()
            if "county" in cl and "code" not in cl:
                county_col = c
            if "state" in cl and "code" not in cl and "county" not in cl:
                state_col = c
        if county_col is None:
            for c in df.columns:
                if "county" in str(c).lower() or " geographic" in str(c).lower():
                    county_col = c
                    break
        if state_col is None:
            for c in df.columns:
                if "state" in str(c).lower():
                    state_col = c
                    break

        if county_col is None or state_col is None:
            raise ValueError(
                f"Cannot find county/state name columns. Found: {list(df.columns)}"
            )

        def _geoid_from_names(row):
            state = str(row[state_col]).strip().upper()[:2] if pd.notna(row[state_col]) else ""
            county_norm = _normalize_county_name(row[county_col])
            key = state + "|" + county_norm
            return lookup.get(key)

        df["GEOID"] = df.apply(_geoid_from_names, axis=1)

    # Log unmatched
    unmatched = df[df["GEOID"].isna()]
    if log_unmatched and len(unmatched) > 0:
        LOGS.mkdir(parents=True, exist_ok=True)
        cols = [c for c in df.columns if c in unmatched.columns and c not in ["heat_deaths"]]
        unmatched[cols].drop_duplicates().to_csv(UNMATCHED_LOG, index=False)
        # Don't keep unmatched in main df
        df = df[df["GEOID"].notna()].copy()

    out_cols = ["GEOID", "year", "heat_deaths", "population", "deaths_suppressed"]
    df["GEOID"] = df["GEOID"].astype(str).str.zfill(5)
    return df[out_cols]
