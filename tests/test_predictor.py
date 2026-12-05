"""The shared predictor: validation (data contract) and predictions in both serving modes."""
import numpy as np
import pytest

from src.predictor import InvalidInput, RentPredictor

HOUSE = {"property_type": "House", "district": "Colombo", "location": "Dehiwala",
         "furnishing": "Not stated", "bedrooms": 3, "bathrooms": 2,
         "size_sqft": 1500, "land_perches": 8}
AD = ("Brand new luxury two storey house for rent. Fully furnished, A/C in all rooms, "
      "hot water, servant room, parking for two cars, CCTV.")


@pytest.fixture(scope="module")
def p():
    return RentPredictor("models")


def test_prediction_is_sensible(p):
    r = p.predict_one(HOUSE)
    assert 5_000 < r["rent_feb2023"] < 3_000_000
    lo50, hi50 = r["range_50_feb2023"]
    lo80, hi80 = r["range_80_feb2023"]
    assert lo80 <= lo50 < r["rent_feb2023"] < hi50 <= hi80          # 80% range is the wider one
    assert r["rent_ccpi_adjusted_estimate"] > r["rent_feb2023"]      # CCPI rose since Feb 2023
    assert r["mode"] == "form only"
    assert len(r["top_factors"]) == 6


def test_bigger_home_costs_more(p):
    small = p.predict_one({**HOUSE, "size_sqft": 800, "bedrooms": 1, "bathrooms": 1})
    big = p.predict_one({**HOUSE, "size_sqft": 4000, "bedrooms": 5, "bathrooms": 4})
    assert big["rent_feb2023"] > small["rent_feb2023"]


def test_description_mode(p):
    r = p.predict_one({**HOUSE, "description": AD})
    assert r["mode"] == "with ad description"
    found = set(r["detected_in_description"])
    assert {"'Luxury'", "Brand new", "Air conditioning", "Servant / maid room"} <= found
    assert "Furnishing: Furnished" in found
    assert r["rent_feb2023"] != p.predict_one(HOUSE)["rent_feb2023"]   # the text changes the estimate


def test_description_is_one_explanation_factor(p):
    """Text score + flags found in the text are summed into one 'Ad description text' factor."""
    names = [f["feature"] for f in p.predict_one({**HOUSE, "description": AD})["top_factors"]]
    assert "Ad description text" in names
    assert not {"'Luxury'", "Servant / maid room", "Ad description (wording)"} & set(names)
    assert "Ad description text" not in [f["feature"] for f in p.predict_one(HOUSE)["top_factors"]]


def test_breakdown_matches_prediction(p):
    """The 'How it works' diagram shows the same numbers as the prediction itself."""

    for raw in [HOUSE, {**HOUSE, "description": AD}]:
        b = p.breakdown(raw)
        blend = b["intercept"] + sum(m["weight"] * np.log1p(m["rent"]) for m in b["members"])
        assert abs(np.expm1(blend) - b["result"]["rent_feb2023"]) < 1
        assert b["result"]["rent_feb2023"] == p.predict_one(raw)["rent_feb2023"]


def test_breakdown_stops_on_bad_input(p):
    assert "land_perches" in p.breakdown({**HOUSE, "land_perches": 0})["stopped"]


def test_empty_description_uses_form_model(p):
    assert p.predict_one({**HOUSE, "description": "   "})["mode"] == "form only"


def test_batch_keeps_order_across_modes(p):
    rows = [p.validate(HOUSE), p.validate({**HOUSE, "description": AD}), p.validate(HOUSE)]
    out = p.predict(rows)
    assert [r["mode"] for r in out] == ["form only", "with ad description", "form only"]
    assert out[0]["rent_feb2023"] == out[2]["rent_feb2023"]


def test_apartment_land_forced_to_zero(p):
    row = p.validate({**HOUSE, "property_type": "Apartment", "land_perches": 50})
    assert row["land_perches"] == 0


def test_unknown_area_mapped_like_training(p):
    row = p.validate({**HOUSE, "location": "Some tiny village"})
    assert row["location"] == "Colombo - other"


@pytest.mark.parametrize("bad", [
    {"bedrooms": 0}, {"bathrooms": 11}, {"size_sqft": 50}, {"land_perches": 0},
    {"district": "Atlantis"}, {"property_type": "Castle"}, {"furnishing": "Luxury"},
    {"size_sqft": "big"}, {"description": 123}, {"description": "x" * 10_001},
])
def test_contract_rejects_bad_input(p, bad):
    with pytest.raises(InvalidInput):
        p.validate({**HOUSE, **bad})


def test_version_is_stable(p):
    assert p.version == RentPredictor("models").version and len(p.version) == 12
