"""
STEP 1 - DATA PREPARATION (Sri Lanka monthly rent)
Run:  python src/prepare_data.py
In:   data/raw/properties.csv   (Sri Lanka Property Ads dataset, Kaggle - ikman.lk ads)
Out:  data/processed/rentals_clean.csv

Every step prints how many rows it removed. Copy those numbers into your report.
"""
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/properties.csv")
CCPI = Path("data/external/ccpi_monthly.csv")   # official Colombo Consumer Price Index (DCS, via CBSL)
OUT = Path("data/processed/rentals_clean.csv")
BASE_MONTH = "2023-02"     # all rents are converted to February 2023 prices
LATEST_MONTH = "2026-11"   # latest published CCPI, used to estimate today's rent

# Amenity keywords pulled from the free-text description (your own feature engineering).
AMENITIES = {
    "has_ac":      r"\ba/?c\b|air[\s-]?condition",
    "has_parking": r"parking|car\s*park|garage",
    "has_pool":    r"swimming|\bpool\b",
    "has_gym":     r"\bgym\b|fitness",
    "has_hot_water": r"hot\s*water|geyser",
    "has_garden":  r"garden",
}


def log(msg, before, after):
    print(f"{msg:<55} -{before - after:>6,}  -> {after:>7,} rows")


def parse_dict(text):
    """The 'properties' column is a Python-dict-like string: "{'Beds': '3', ...}"."""
    try:
        return ast.literal_eval(text) if isinstance(text, str) and text.startswith("{") else {}
    except (ValueError, SyntaxError):
        return {}


def first_number(value):
    """'2,200.0 sqft' -> 2200.0 ; None -> NaN"""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    m = re.search(r"[\d,]+(?:\.\d+)?", str(value))
    return float(m.group().replace(",", "")) if m else np.nan


def furnishing(text):
    t = str(text).lower()
    if re.search(r"un-?furnish|non[\s-]?furnish|without furniture", t):
        return "Unfurnished"
    if re.search(r"semi[\s-]?furnish|partly furnish|partially furnish", t):
        return "Semi-furnished"
    if re.search(r"fully[\s-]?furnish|furnished", t):
        return "Furnished"
    return "Not stated"


def build(df):
    n = len(df)
    print(f"{'All property ads':<55} {'':>7}     {n:>7,} rows")

    # 1. Keep only house and apartment RENTALS
    df = df[df["category"].isin(["House Rentals", "Apartment Rentals"])].copy()
    log("Keep House Rentals + Apartment Rentals", n, len(df)); n = len(df)

    # 2. Target: monthly rent. Keep only prices stated per month.
    df = df[df["price"].astype(str).str.contains("/month", na=False)]
    df["rent_lkr"] = df["price"].str.extract(r"Rs\s*([\d,]+)")[0].str.replace(",", "").astype(float)
    df = df.dropna(subset=["rent_lkr"])
    log("Keep ads with a monthly rent in Rs", n, len(df)); n = len(df)

    # 3. Unpack the structured fields
    props = df["properties"].apply(parse_dict)
    df["property_type"] = np.where(df["category"] == "House Rentals", "House", "Apartment")
    df["bedrooms"] = props.apply(lambda d: d.get("Beds")).apply(first_number)
    df["bathrooms"] = props.apply(lambda d: d.get("Baths")).apply(first_number)
    # houses use 'House size', apartments use 'Size' - both in sqft
    df["size_sqft"] = props.apply(lambda d: d.get("House size", d.get("Size"))).apply(first_number)
    df["land_perches"] = props.apply(lambda d: d.get("Land size")).apply(first_number)
    df["district"] = df["area"].apply(parse_dict).apply(lambda d: d.get("name", "Unknown"))
    df["posted"] = pd.to_datetime(df["posted_date"], utc=True).dt.tz_convert("Asia/Colombo")
    df["posted_month"] = df["posted"].dt.strftime("%Y-%m")

    # 4. Remove reposts: (a) identical text, (b) the same unit posted again
    #    (same type, location, rooms, size, land and rent). Keep the earliest post.
    df = df.sort_values("posted")
    df = df.drop_duplicates(subset=["title", "ad_description", "price"])
    log("Remove exact duplicate ads (same text)", n, len(df)); n = len(df)
    spec = ["property_type", "location", "bedrooms", "bathrooms", "size_sqft", "land_perches", "rent_lkr"]
    df = df.drop_duplicates(subset=spec)
    log("Remove reposted units (same specs + same rent)", n, len(df)); n = len(df)

    # 5. Remove impossible values (typing errors), not genuine expensive homes
    ok = (
        df["rent_lkr"].between(5_000, 3_000_000)
        & df["bedrooms"].between(1, 10)
        & df["bathrooms"].between(1, 10)
        & (df["size_sqft"].isna() | df["size_sqft"].between(150, 20_000))
        & (df["land_perches"].isna() | df["land_perches"].between(1, 400))
    )
    df = df[ok]
    log("Remove impossible values", n, len(df)); n = len(df)

    # 6. Rent per sqft sanity check: catches e.g. a rent typed per year or with extra zeros
    rps = df["rent_lkr"] / df["size_sqft"]
    bad = rps.notna() & ~rps.between(rps.quantile(0.005), rps.quantile(0.995))
    df = df[~bad]
    log("Remove extreme rent-per-sqft (top/bottom 0.5%)", n, len(df)); n = len(df)

    # 7. Features from the description text (your own feature engineering)
    desc = (df["ad_title"].fillna("") + " " + df["ad_description"].fillna("")).str.lower()
    df["furnishing"] = desc.apply(furnishing)
    for col, pattern in AMENITIES.items():
        df[col] = desc.str.contains(pattern, regex=True).astype(int)

    # 8. Missing values
    #    size: median for the same type + bedroom count (a 3-bed house is like other 3-bed houses)
    df["size_sqft"] = df["size_sqft"].fillna(
        df.groupby(["property_type", "bedrooms"])["size_sqft"].transform("median"))
    df["size_sqft"] = df["size_sqft"].fillna(df["size_sqft"].median())
    #    land size does not apply to apartments -> 0 is the true value, not "missing"
    df.loc[df["property_type"] == "Apartment", "land_perches"] = 0
    df["land_perches"] = df["land_perches"].fillna(
        df.groupby("bedrooms")["land_perches"].transform("median"))

    # 9. Rare locations -> "<district> - other" (too few ads to learn a price level)
    counts = df["location"].value_counts()
    rare = df["location"].map(counts) < 15
    df.loc[rare, "location"] = df.loc[rare, "district"] + " - other"
    print(f"Grouped {int(rare.sum()):,} ads in rare locations into '<district> - other'")

    # 10. Inflation adjustment with the official CCPI (2021=100)
    #     constant-price rent = rent x CCPI(base month) / CCPI(month the ad was posted)
    ccpi = pd.read_csv(CCPI).set_index("month")["ccpi_2021_base"]
    df["ccpi_at_post"] = df["posted_month"].map(ccpi)
    before = len(df)
    df = df.dropna(subset=["ccpi_at_post"])
    log("Drop ads from months without a CCPI value", before, len(df))
    df["rent_const_feb2023"] = (df["rent_lkr"] * ccpi[BASE_MONTH] / df["ccpi_at_post"]).round(0)
    df["rent_est_nov2026"] = (df["rent_const_feb2023"] * ccpi[LATEST_MONTH] / ccpi[BASE_MONTH]).round(0)
    print(f"CCPI factor {BASE_MONTH} -> {LATEST_MONTH}: x{ccpi[LATEST_MONTH] / ccpi[BASE_MONTH]:.4f}")

    keep = ["posted", "posted_month", "property_type", "district", "location", "bedrooms",
            "bathrooms", "size_sqft", "land_perches", "furnishing",
            *AMENITIES.keys(), "rent_lkr", "ccpi_at_post",
            "rent_const_feb2023", "rent_est_nov2026"]
    df = df[keep].reset_index(drop=True)
    print(f"\nFinal dataset: {len(df):,} rows x {len(df.columns)} columns")
    return df


if __name__ == "__main__":
    raw = pd.read_csv(RAW, low_memory=False)
    clean = build(raw)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(OUT, index=False)
    print(f"Saved -> {OUT}")
