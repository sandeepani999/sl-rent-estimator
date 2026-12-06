"""
STEP 1 - DATA PREPARATION (Sri Lanka monthly rent)
Run:  python -m src.prepare_data
In:   data/raw/properties.csv          (Sri Lanka Property Ads dataset, Kaggle - ikman.lk ads)
      data/external/ccpi_monthly.csv   (official CCPI, DCS via CBSL)
Out:  data/processed/rentals_clean.csv   the published dataset (NO ad text: licence)
      data/processed/test_outliers.csv   test ads removed by the rent/sqft filter (sensitivity check)
      data/processed/ad_text.csv         title + description per row_id, for the text model.
                                         Local only (git-ignored): ad text belongs to the posters.
      reports/cleaning_log.csv         (rows removed at each step - used in the EDA notebook)

NO LEAKAGE: the data is split by time (train = ads before CUTOFF, test = ads from CUTOFF).
Every statistic learned FROM the data (imputation medians, outlier cut-offs, which
locations are "rare") is computed on the TRAINING months only, then applied to both
parts. Fixed rules based on domain knowledge (e.g. rent must be Rs 5,000-3,000,000)
are not learned from data, so they are applied to all rows.
"""
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import FLAGS, ad_text, furnishing

RAW = Path("data/raw/properties.csv")
CCPI = Path("data/external/ccpi_monthly.csv")   # official Colombo Consumer Price Index (DCS, via CBSL)
OUT = Path("data/processed/rentals_clean.csv")
OUTLIERS_OUT = Path("data/processed/test_outliers.csv")
TEXT_OUT = Path("data/processed/ad_text.csv")
LOG_OUT = Path("reports/cleaning_log.csv")
CUTOFF = "2023-02-01"      # train = ads before this date, test = ads on/after it
BASE_MONTH = "2023-02"     # all rents are converted to February 2023 prices
LATEST_MONTH = "2026-11"   # latest published CCPI, used to estimate today's rent
# Amenity and keyword patterns (FLAGS) live in src/features.py: the app uses the same ones.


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


LOG = []


def log(msg, before, after):
    """Print and record how many rows a cleaning step removed; returns the new row count."""
    print(f"{msg:<60} -{before - after:>6,}  -> {after:>7,} rows")
    LOG.append({"step": msg, "removed": before - after, "rows_after": after})
    return after


def build(df):
    n = len(df)
    print(f"{'All property ads':<60} {'':>7}     {n:>7,} rows")
    LOG.append({"step": "All property ads", "removed": 0, "rows_after": n})

    # 1. Keep only house and apartment RENTALS
    df = df[df["category"].isin(["House Rentals", "Apartment Rentals"])].copy()
    n = log("Keep house and apartment rentals", n, len(df))

    # 2. Target: monthly rent. Keep only prices stated per month.
    df = df[df["price"].astype(str).str.contains("/month", na=False)]
    df["rent_lkr"] = df["price"].str.extract(r"Rs\s*([\d,]+)")[0].str.replace(",", "").astype(float)
    df = df.dropna(subset=["rent_lkr"])
    n = log("Keep ads with a monthly rent in Rs", n, len(df))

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
    #    (same type, location, rooms, size, land and rent). Keep the EARLIEST post, so a
    #    unit first seen in the training months cannot reappear in the test months.
    df = df.sort_values("posted")
    df = df.drop_duplicates(subset=["title", "ad_description", "price"])
    n = log("Remove exact duplicate ads (same text)", n, len(df))
    spec = ["property_type", "location", "bedrooms", "bathrooms", "size_sqft", "land_perches", "rent_lkr"]
    df = df.drop_duplicates(subset=spec)
    n = log("Remove reposted units (same specs and rent)", n, len(df))

    # 5. Remove impossible values (fixed domain rules, so applied to all rows)
    ok = (
        df["rent_lkr"].between(5_000, 3_000_000)
        & df["bedrooms"].between(1, 10)
        & df["bathrooms"].between(1, 10)
        & (df["size_sqft"].isna() | df["size_sqft"].between(150, 20_000))
        & (df["land_perches"].isna() | df["land_perches"].between(1, 400))
    )
    df = df[ok]
    n = log("Remove impossible values (domain rules)", n, len(df))

    # ---- time-based split: from here on, statistics come from TRAINING rows only
    df["split"] = np.where(df["posted"] < pd.Timestamp(CUTOFF, tz="Asia/Colombo"), "train", "test")
    tr = df["split"] == "train"

    # 6. Rent per sqft: cut-offs learned from training ads, applied to all.
    #    Catches rents typed per year, with extra zeros, or sizes typed wrongly.
    #    Training outliers are dropped now. Test outliers are only MARKED: they go through the
    #    same steps and are saved to a separate file, so train.py can check how much this
    #    filter flatters the test score (sensitivity check). They never enter the main dataset.
    rps = df["rent_lkr"] / df["size_sqft"]
    lo, hi = rps[tr].quantile(0.005), rps[tr].quantile(0.995)
    df["rps_outlier"] = ~(rps.isna() | rps.between(lo, hi))
    n_out = int(df["rps_outlier"].sum())
    df = df[~(df["rps_outlier"] & tr)]
    n = log(f"Remove extreme rent/sqft (train cut-offs Rs {lo:.0f}-{hi:.0f})", n, n - n_out)
    tr = (df["split"] == "train") & ~df["rps_outlier"]      # statistics: clean training rows only

    # 7. Features from the ad text (own feature engineering, rules in src/features.py)
    #    text = lower-cased title + description WITHOUT numbers or price phrases (ad_text:
    #    many ads state their own rent, the leakage guard in src/features.py removes it).
    #    Also kept (locally) for the text model.
    df["row_id"] = np.arange(len(df))
    desc = pd.Series([ad_text(t, d) for t, d in zip(df["title"], df["ad_description"], strict=True)],
                     index=df.index)
    df["text"] = desc
    df["furnishing"] = desc.apply(furnishing)
    for col, pattern in FLAGS.items():
        df[col] = desc.str.contains(pattern, regex=True).astype(int)

    # 8. Missing values - medians learned from training rows only
    missing_size = int(df["size_sqft"].isna().sum())
    size_med = df[tr].groupby(["property_type", "bedrooms"])["size_sqft"].median()
    keys = pd.MultiIndex.from_frame(df[["property_type", "bedrooms"]])
    df["size_sqft"] = df["size_sqft"].fillna(pd.Series(size_med.reindex(keys).to_numpy(), index=df.index))
    df["size_sqft"] = df["size_sqft"].fillna(df.loc[tr, "size_sqft"].median())
    #    land size does not apply to apartments -> 0 is the true value, not "missing"
    df.loc[df["property_type"] == "Apartment", "land_perches"] = 0
    missing_land = int(df["land_perches"].isna().sum())
    land_med = df[tr].groupby("bedrooms")["land_perches"].median()
    df["land_perches"] = df["land_perches"].fillna(df["bedrooms"].map(land_med))
    df["land_perches"] = df["land_perches"].fillna(df.loc[tr, "land_perches"].median())
    print(f"Filled {missing_size:,} missing sizes and {missing_land:,} missing land sizes "
          f"(medians from training months)")

    # 9. Rare locations -> "<district> - other". "Rare" = fewer than 15 TRAINING ads.
    #    A location never seen in training is also grouped, so the model never meets
    #    a brand-new category at test time.
    train_counts = df.loc[tr, "location"].value_counts()
    rare = df["location"].map(train_counts).fillna(0) < 15
    df.loc[rare, "location"] = df.loc[rare, "district"] + " - other"
    print(f"Grouped {int(rare.sum()):,} ads in rare locations into '<district> - other'")

    # 10. Inflation adjustment with the official CCPI (2021=100)
    #     constant-price rent = rent x CCPI(base month) / CCPI(month the ad was posted)
    ccpi = pd.read_csv(CCPI).set_index("month")["ccpi_2021_base"]
    df["ccpi_at_post"] = df["posted_month"].map(ccpi)
    before = int((~df["rps_outlier"]).sum())
    df = df.dropna(subset=["ccpi_at_post"])
    log("Drop ads from months without a CCPI value", before, int((~df["rps_outlier"]).sum()))
    df["rent_const_feb2023"] = (df["rent_lkr"] * ccpi[BASE_MONTH] / df["ccpi_at_post"]).round(0)
    df["rent_est_nov2026"] = (df["rent_const_feb2023"] * ccpi[LATEST_MONTH] / ccpi[BASE_MONTH]).round(0)
    print(f"CCPI factor {BASE_MONTH} -> {LATEST_MONTH}: x{ccpi[LATEST_MONTH] / ccpi[BASE_MONTH]:.4f}")

    keep = ["row_id", "posted", "posted_month", "split", "property_type", "district", "location",
            "bedrooms", "bathrooms", "size_sqft", "land_perches", "furnishing",
            *FLAGS.keys(), "rent_lkr", "ccpi_at_post",
            "rent_const_feb2023", "rent_est_nov2026"]
    text = df[["row_id", "text"]].reset_index(drop=True)
    df[["bedrooms", "bathrooms"]] = df[["bedrooms", "bathrooms"]].astype(int)   # whole numbers (1-10)
    outliers = df.loc[df["rps_outlier"], keep].reset_index(drop=True)    # test months only
    df = df.loc[~df["rps_outlier"], keep].reset_index(drop=True)
    print(f"\nFinal dataset: {len(df):,} rows x {len(df.columns)} columns "
          f"(train {int((df['split'] == 'train').sum()):,} | test {int((df['split'] == 'test').sum()):,})"
          f"\nTest ads set aside by the rent/sqft filter: {len(outliers):,}")
    return df, outliers, text


if __name__ == "__main__":
    raw = pd.read_csv(RAW, low_memory=False)
    clean, outliers, text = build(raw)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(OUT, index=False)
    outliers.to_csv(OUTLIERS_OUT, index=False)
    text.to_csv(TEXT_OUT, index=False)
    LOG_OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(LOG).to_csv(LOG_OUT, index=False)
    print(f"Saved -> {OUT}, {OUTLIERS_OUT}, {TEXT_OUT} (local only) and {LOG_OUT}")
