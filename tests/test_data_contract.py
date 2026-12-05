"""The cleaned dataset must respect the data contract the model and API rely on."""
import pandas as pd
import pytest

from src.features import FLAGS, FURNISHING
from src.predictor import LIMITS

DATA = "data/processed/rentals_clean.csv"


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(DATA, parse_dates=["posted"])


def test_no_missing_values(df):
    assert not df.isna().any().any()


def test_numeric_ranges(df):
    for col in ["bedrooms", "bathrooms", "size_sqft"]:
        lo, hi = LIMITS[col]
        assert df[col].between(lo, hi).all(), col
    houses = df[df["property_type"] == "House"]
    assert houses["land_perches"].between(*LIMITS["land_perches"]).all()
    assert (df.loc[df["property_type"] == "Apartment", "land_perches"] == 0).all()


def test_rent_range(df):
    assert df["rent_lkr"].between(5_000, 3_000_000).all()
    assert (df["rent_const_feb2023"] > 0).all()


def test_time_based_split(df):
    """No leakage across time: every training ad is older than every test ad."""
    cutoff = pd.Timestamp("2023-02-01", tz="Asia/Colombo")
    assert (df.loc[df["split"] == "train", "posted"] < cutoff).all()
    assert (df.loc[df["split"] == "test", "posted"] >= cutoff).all()


def test_no_reposted_units(df):
    """The same unit at the same rent must not appear twice (e.g. once in train, once in test).
    Rows in '<district> - other' are excluded: they come from DIFFERENT rare areas that were
    grouped after de-duplication, so identical-looking rows there are not reposts."""
    spec = ["property_type", "location", "bedrooms", "bathrooms", "size_sqft",
            "land_perches", "rent_lkr"]
    named = df[~df["location"].str.endswith(" - other")]
    assert not named.duplicated(subset=spec).any()


def test_categories(df):
    assert set(df["property_type"]) == {"House", "Apartment"}
    assert set(df["furnishing"]) <= set(FURNISHING)


def test_flags_are_zero_or_one(df):
    assert df[list(FLAGS)].isin([0, 1]).all().all()


def test_published_data_has_no_ad_text(df):
    """Licence: ad text belongs to the original posters, so the published CSV must not hold it."""
    text_like = [c for c in df.columns if df[c].dtype == object and df[c].astype(str).str.len().max() > 60]
    assert not text_like and not {"text", "title", "ad_description"} & set(df.columns)


def test_row_ids_unique(df):
    assert df["row_id"].is_unique
