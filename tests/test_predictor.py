"""The shared predictor: validation (data contract) and predictions."""
import pytest

from src.predictor import InvalidInput, RentPredictor

HOUSE = {"property_type": "House", "district": "Colombo", "location": "Dehiwala",
         "furnishing": "Not stated", "bedrooms": 3, "bathrooms": 2,
         "size_sqft": 1500, "land_perches": 8}


@pytest.fixture(scope="module")
def p():
    return RentPredictor("models")


def test_prediction_is_sensible(p):
    r = p.predict_one(HOUSE)
    assert 5_000 < r["rent_feb2023"] < 3_000_000
    lo, hi = r["range_feb2023"]
    assert lo < r["rent_feb2023"] < hi
    assert r["rent_ccpi_adjusted_estimate"] > r["rent_feb2023"]      # CCPI rose since Feb 2023
    assert len(r["top_factors"]) == 6


def test_bigger_home_costs_more(p):
    small = p.predict_one({**HOUSE, "size_sqft": 800, "bedrooms": 1, "bathrooms": 1})
    big = p.predict_one({**HOUSE, "size_sqft": 4000, "bedrooms": 5, "bathrooms": 4})
    assert big["rent_feb2023"] > small["rent_feb2023"]


def test_apartment_land_forced_to_zero(p):
    row = p.validate({**HOUSE, "property_type": "Apartment", "land_perches": 50})
    assert row["land_perches"] == 0


def test_unknown_area_mapped_like_training(p):
    row = p.validate({**HOUSE, "location": "Some tiny village"})
    assert row["location"] == "Colombo - other"


@pytest.mark.parametrize("bad", [
    {"bedrooms": 0}, {"bathrooms": 11}, {"size_sqft": 50}, {"land_perches": 0},
    {"district": "Atlantis"}, {"property_type": "Castle"}, {"furnishing": "Luxury"},
    {"size_sqft": "big"},
])
def test_contract_rejects_bad_input(p, bad):
    with pytest.raises(InvalidInput):
        p.validate({**HOUSE, **bad})


def test_version_is_stable(p):
    assert p.version == RentPredictor("models").version and len(p.version) == 12
