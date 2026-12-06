"""Text rules shared by training and serving (src/features.py)."""
import pandas as pd

from src.features import FLAGS, ad_text, furnishing, text_flags


def test_flags_found_in_text():
    f = text_flags(ad_text("Luxury apartment", "Sea view, lift, A/C and a gym. Ground floor."))
    on = {k for k, v in f.items() if v}
    assert {"kw_luxury", "kw_sea_view", "kw_lift", "has_ac", "has_gym", "kw_ground_floor"} <= on
    assert not f["kw_annex"] and not f["has_pool"]


def test_word_boundaries():
    # "pool" as a word counts; "carpool" does not
    assert text_flags("swimming pool")["has_pool"] == 1
    assert text_flags("near the carpool lane")["has_pool"] == 0


def test_furnishing_rules():
    assert furnishing("semi furnished house") == "Semi-furnished"
    assert furnishing("unfurnished") == "Unfurnished"
    assert furnishing("fully furnished") == "Furnished"
    assert furnishing("nice house") == "Not stated"


def test_serving_matches_training():
    """prepare_data uses pandas str.contains on a whole column; the app uses text_flags on one
    text. Both must give the same answer for the same text (no training/serving skew)."""
    texts = pd.Series(["luxury 2 storey house, a/c, garage", "office space with lift and cctv",
                       "annex for rent, hot water, garden", "brand new apartment, sea view"])
    for col, pattern in FLAGS.items():
        batch = texts.str.contains(pattern, regex=True).astype(int).tolist()
        single = [text_flags(t)[col] for t in texts]
        assert batch == single, col


def test_prices_and_numbers_removed():
    t = ad_text("House for rent", "Rent Rs. 75,000/= per month, 1.5 lakhs, 75k, LKR 80000 monthly")
    assert not any(ch.isdigit() for ch in t)
    for word in ["rs", "lakhs", "lkr", "per month", "monthly", "/="]:
        assert word not in t.split() and word not in t


def test_two_storey_still_found_after_numbers_are_removed():
    r"""'2 storey' is rewritten as 'two storey' BEFORE numbers are stripped, so the keyword
    still matches (and matches exactly what the old '2\s*stor' rule matched)."""
    for text in ["2 storey house", "02 storied house", "2storey house", "two storey house"]:
        assert text_flags(ad_text("", text))["kw_two_storey"] == 1, text
    assert text_flags(ad_text("", "2 floors"))["kw_two_storey"] == 0    # old rule: no match either


def test_flags_same_with_or_without_the_price():
    a = text_flags(ad_text("", "Luxury 2 storey house, A/C, garage. Rs. 150,000 per month"))
    b = text_flags(ad_text("", "Luxury 2 storey house, A/C, garage."))
    assert a == b and a["kw_two_storey"] and a["has_ac"] and a["has_parking"]
