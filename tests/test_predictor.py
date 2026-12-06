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


# ---------------------------------------------------------------- added for model v2.1
APARTMENT = {**HOUSE, "property_type": "Apartment", "location": "Colombo 3", "land_perches": 0}


def test_apartment_land_ignored_and_never_a_factor(p):
    a = p.predict_one({**APARTMENT, "land_perches": 50})
    b = p.predict_one(APARTMENT)
    assert a["rent_feb2023"] == b["rent_feb2023"]                  # land makes no difference
    for desc in [None, AD]:
        names = [f["feature"] for f in p.predict_one({**APARTMENT, "description": desc})["top_factors"]]
        assert "Land size" not in names


def test_house_without_land_rejected_with_clear_reason(p):
    with pytest.raises(InvalidInput, match="a house needs a land size"):
        p.validate({**HOUSE, "land_perches": 0})


@pytest.mark.parametrize("bad", [{"bedrooms": 11}, {"size_sqft": 999_999}])
def test_contract_rejects_more_out_of_range(p, bad):
    with pytest.raises(InvalidInput):
        p.validate({**HOUSE, **bad})


def test_range_and_ccpi_estimate(p):
    for raw in [HOUSE, APARTMENT, {**HOUSE, "description": AD}]:
        r = p.predict_one(raw)
        for lo, hi in [r["range_50_feb2023"], r["range_80_feb2023"]]:
            assert 0 < lo < r["rent_feb2023"] < hi
        factor = p.meta["ccpi_factor_to_latest"]
        assert abs(r["rent_ccpi_adjusted_estimate"] - r["rent_feb2023"] * factor) <= 1   # rounding only


def test_monotonic_sanity(p):
    small = p.predict_one({**HOUSE, "size_sqft": 1000})["rent_feb2023"]
    large = p.predict_one({**HOUSE, "size_sqft": 3000})["rent_feb2023"]
    assert large >= small
    colombo7 = p.predict_one({**HOUSE, "location": "Colombo 7"})["rent_feb2023"]
    kurunegala = p.predict_one({**HOUSE, "district": "Kurunegala", "location": "Kurunegala City"})
    assert colombo7 > kurunegala["rent_feb2023"]


def test_stated_price_in_description_is_ignored(p):
    """Leakage guard: two descriptions that differ ONLY in the stated price give the same estimate."""
    cheap = "Luxury two storey house, A/C, hot water. Rent Rs. 45,000/= per month. Call 0771234567"
    dear = "Luxury two storey house, A/C, hot water. Rent Rs. 450,000/= per month. Call 0779876543"
    other = "Luxury two storey house, A/C, hot water. Rent Rs. 4.5 lakhs per month. Call 0112345678"
    est = {p.predict_one({**HOUSE, "description": d})["rent_feb2023"] for d in [cheap, dear, other]}
    assert len(est) == 1


@pytest.mark.parametrize("desc, mode", [
    ("", "form only"), ("   \n\t ", "form only"),
    ("කොළඹ නිවසක් කුලියට. කාමර තුනක්.", "with ad description"),       # Sinhala only
    ("Spacious house near the main road. " * 280 + "x" * 200, "with ad description"),  # 10,000 chars
])
def test_description_edge_cases_work(p, desc, mode):
    if len(desc) > 100:
        desc = desc[:10_000]
        assert len(desc) == 10_000
    r = p.predict_one({**HOUSE, "description": desc})
    assert r["mode"] == mode and r["rent_feb2023"] > 0


def test_keyword_ticked_and_found_counts_once(p):
    """Ticking 'Luxury' AND writing it in the text = writing it only: the flag is just 1."""
    ticked = p.predict_one({**HOUSE, "kw_luxury": 1, "description": "luxury house"})
    found = p.predict_one({**HOUSE, "description": "luxury house"})
    assert "'Luxury'" not in ticked["detected_in_description"]          # already ticked: not "found"
    assert "'Luxury'" in found["detected_in_description"]
    assert ticked["rent_feb2023"] == found["rent_feb2023"]


def test_warnings_for_odd_but_possible_inputs(p):
    assert p.predict_one(HOUSE)["warnings"] == []
    tiny = p.predict_one({**HOUSE, "bedrooms": 4, "size_sqft": 500})          # 125 sqft per bedroom
    assert tiny["rent_feb2023"] > 0 and any("per bedroom" in w for w in tiny["warnings"])
    baths = p.predict_one({**HOUSE, "bedrooms": 2, "bathrooms": 5})
    assert any("bathrooms" in w for w in baths["warnings"])


def test_description_type_mismatch_keeps_form_value(p):
    r = p.predict_one({**HOUSE, "description": "Spacious apartment on the 5th floor with a lift"})
    assert any("form value was used" in w for w in r["warnings"])
    assert r["rent_feb2023"] > 0
